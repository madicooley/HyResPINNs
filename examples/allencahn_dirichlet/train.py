import os
import time
import numpy as np

import jax
import jax.numpy as jnp
from jax import vmap
from jax.tree_util import tree_map

import ml_collections

from allencahn_dir_pinn import AllenCahnDir, AllenCahnDirEvaluator
import src.utils as utils
from utils import get_dataset
from src.Logger import Logger
from src.Samplers import UniformSampler
from src.utils_modhyresnet import update_config_hyres_centers


def update_config_pi_init(config):
    # Get dataset
    u_ref, t_star, x_star = get_dataset()
    u0 = u_ref[0, :]

    model  = AllenCahnDir(config, u0, t_star, x_star)
    state  = jax.device_get(tree_map(lambda x: x[0], model.state))
    params = state.params

    # Initialization data source
    if config.pi_init_type == "initial_condition":
        t = t_star[::10]
        x = x_star
        u = u0

        tt, xx = jnp.meshgrid(t, x, indexing="ij")
        inputs = jnp.hstack([tt.flatten()[:, None], xx.flatten()[:, None]])
        u = jnp.tile(u.flatten(), (t.shape[0], 1))

    # print('\n---------------------------------update_config_pi_init()')
    feat_matrix, _ = vmap(state.apply_fn, (None, 0))(params, inputs) # feat_matrix should be [Nxd]

    # print('u flattend: ', u.flatten().shape)
    coeffs, residuals, rank, s = jnp.linalg.lstsq(feat_matrix, u.flatten(), rcond=None) # uflatt : [N,]

    # print("feat_matrix: ", feat_matrix.shape, ", inputs: ", inputs.shape, 'u:', u.shape, 'coeffs: ', coeffs.shape)
    print("least square residuals: ", residuals)

    config.arch.pi_init = coeffs.reshape(-1, 1)  # Be careful, this overwrites the config file! [dx1]

    print("PI INIT Shape: ", config.arch.pi_init.shape)
    del model, state, params


def _maybe_update_hyresnet_centers(config: ml_collections.ConfigDict, xy_star: np.ndarray) -> None:
    if "HyResNet" in str(config.arch.arch_name):
        update_config_hyres_centers(config, xy_star,
            centerdirname=os.fspath(os.path.join(os.path.dirname(__file__), "data"))
        )


def train_and_evaluate(config: ml_collections.ConfigDict, workdir: str):
    # Initialize logger
    logger = Logger(workdir=workdir, name=config.wandb.name)
    logger.info("Workdir: "+workdir+", seed: "+str(config.seed))

    # Get dataset
    u_ref, t_star, x_star = get_dataset()

    u0 = u_ref[0, :]

    t0 = t_star[0]
    t1 = t_star[-1]

    x0 = x_star[0]
    x1 = x_star[-1]

    dom = jnp.array([[t0, t1], [x0, x1]]) # Define domain

    # Optional HyRes center init
    tt, xx = jnp.meshgrid(t_star[::10], x_star, indexing="ij")
    inputs = jnp.hstack([tt.flatten()[:, None], xx.flatten()[:, None]])
    _maybe_update_hyresnet_centers(config, inputs[::10,])

    if config.use_pi_init:
        logger.info("Use physics-informed initialization...")
        update_config_pi_init(config)

    model     = AllenCahnDir(config, u0, t_star, x_star)
    evaluator = AllenCahnDirEvaluator(config, model)

    utils.log_device_info(logger) # Devices info

    ### Print Model Info
    params = model.state.params
    utils.print_param_shapes(params)
    utils.print_num_params(params)

    utils.log_config(config, logger, redact_paths=[("wandb", "api_key")])

    # Define residual sampler
    res_sampler = iter(UniformSampler(dom, config.training.batch_size_per_device))

    logger.info("Waiting for JIT...")
    for step in range(config.training.max_steps):
        start_time = time.time()

        batch = next(res_sampler)

        model.state = model.step(model.state, batch)

        if config.weighting.scheme in ["grad_norm", "ntk"]:
            if step % config.weighting.update_every_steps == 0:
                model.state = model.update_weights(model.state, batch)

        # Log training metrics, only use host 0 to record results
        if jax.process_index() == 0:
            if step % config.logging.log_every_steps == 0 or (step+1) == config.training.max_steps:
                # Get the first replica of the state and batch
                state = jax.device_get(tree_map(lambda x: x[0], model.state))
                batch = jax.device_get(tree_map(lambda x: x[0], batch))
                log_dict = evaluator(state, batch, u_ref)

                end_time = time.time()
                logger.log_iter(step, start_time, end_time, log_dict)

        # Checkpointing
        utils.maybe_save(step, model.state, config, workdir, logger)

    return model
