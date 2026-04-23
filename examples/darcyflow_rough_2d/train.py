import os
import time

import jax
import jax.numpy as jnp
from jax import tree_util as jtu

from typing import Tuple
from pathlib import Path

import numpy as np
import ml_collections

import src.utils as utils
from darcyflow_rough_2d_pinn import DarcyFlowRough2D, DarcyFlowRough2DEvaluator
from utils import get_dataset, get_collocation_dataset
from src.Logger import Logger
from src.Samplers import SubsetSampler
from src.utils_modhyresnet import update_config_hyres_centers


def _batchify(*arrays: jnp.ndarray) -> Tuple[jnp.ndarray, ...]:
    """Add a leading batch dimension of 1 to each array."""
    return tuple(jnp.expand_dims(a, axis=0) for a in arrays)


def _data_dir() -> Path:
    return Path(__file__).resolve().parent / "data"


def _first_replica(tree):
    """Return the first replica safely from a potentially replicated pytree.
    Why: evaluation/logging should operate on a single host copy without mutating the batched tensors.
    """
    def _maybe_take_first(x):
        if hasattr(x, "shape") and x is not None and getattr(x, "ndim", 0) > 0:
            # If leading axis matches device or process count, treat as replicated.
            lead = x.shape[0]
            if lead in {1, jax.local_device_count(), jax.device_count(), jax.process_count()}:
                return x[0]
        return x

    return jtu.tree_map(_maybe_take_first, tree)

def _maybe_update_hyresnet_centers(config: ml_collections.ConfigDict, xy_star: np.ndarray) -> None:
    if "HyResNet" in str(config.arch.arch_name):
        update_config_hyres_centers(config, xy_star,
            centerdirname=os.fspath(_data_dir())
        )


def train_and_evaluate(config: ml_collections.ConfigDict, workdir: str):
    """Train loop with periodic evaluation and checkpointing.

    This version simplifies batching, logging, and I/O while keeping behavior unchanged.
    """
    logger = Logger(workdir=workdir, name=config.wandb.name)
    logger.info(f"Workdir: {workdir}")

    # Data
    (xy_star,
     mus_ref,
     u_ref,
     flux_ref,
     xy_bnd,
     nrmls_bnd,
     mus_bnd,
     g_neumann,
     XcolTrain,
     musCol) = get_dataset(Nval=config.training.collocation_size)

    logger.info(
        "\n".join(
            [
                f"\nxy_star:     {xy_star.shape}",
                f"mus_ref:     {mus_ref.shape}",
                f"u_ref:       {u_ref.shape}",
                f"flux_ref:    {flux_ref.shape}",
                f"xy_bnd:      {xy_bnd.shape}",
                f"nrmls_bnd:   {nrmls_bnd.shape}",
                f"mus_bnd:     {mus_bnd.shape}",
                f"g_neumann:   {g_neumann.shape}",
                f"XcolTrain:   {XcolTrain.shape}",
                f"musCol:      {musCol.shape}",
            ]
        )
    )

    # Optional HyRes center init
    _maybe_update_hyresnet_centers(config, xy_star)

    # Model & evaluator
    model     = DarcyFlowRough2D(config, xy_star)
    evaluator = DarcyFlowRough2DEvaluator(config, model)

    utils.log_device_info(logger) # Devices info

    # Model info
    params = model.state.params
    utils.print_param_shapes(params)
    utils.print_num_params(params)

    utils.log_config(config, logger, redact_paths=[("wandb", "api_key")])
    logger.info("Waiting for JIT...")

    # Prepare batched inputs for the training step once
    (batch,
     mus_batch,
     xy_bnd_batch,
     mus_bnd_batch,
     nrmls_bnd_batch,
     g_neumann_batch) = _batchify(
        XcolTrain,
        musCol,
        xy_bnd,
        mus_bnd,
        nrmls_bnd,
        g_neumann,
        )

    if config.training.batch_train:
        (XcolTrain, musCol) = get_collocation_dataset(Nval="n4")
        res_sampler = iter(SubsetSampler(XcolTrain, musCol, config.training.batch_size_per_device))

    # Training loop
    for step in range(config.training.max_steps):
        t0 = time.perf_counter()

        if config.training.batch_train:
            batch, mus_batch, _ = next(res_sampler)

        # print('batch         : ', batch.shape,
        #   '\nmus_batch     : ', mus_batch.shape,
        #   '\nxy_bnd_batch  : ', xy_bnd_batch.shape,
        #   '\nmus_bnd_batch : ', mus_bnd_batch.shape,
        #   '\nnrmls_bnd_batch: ', nrmls_bnd_batch.shape,
        #   '\ng_neumann_batch: ', g_neumann_batch.shape)

        model.state = model.step(
            model.state,
            batch,
            mus_batch,
            xy_bnd_batch,
            mus_bnd_batch,
            nrmls_bnd_batch,
            g_neumann_batch,
        )

        if config.weighting.scheme in ["grad_norm", "ntk"] and step % config.weighting.update_every_steps == 0:
            model.state = model.update_weights(
                model.state,
                batch,
                mus_batch,
                xy_bnd_batch,
                mus_bnd_batch,
                nrmls_bnd_batch,
                g_neumann_batch,
            )

        # Host logging on process 0
        if jax.process_index() == 0 and (
            step % config.logging.log_every_steps == 0 or (step + 1) == config.training.max_steps
        ):
            # Only slice the first replica for logging/eval; keep training tensors intact
            state_host     = jax.device_get(_first_replica(model.state))
            batch_host     = jax.device_get(batch[0])
            mus_host       = jax.device_get(mus_batch[0])
            xy_bnd_host    = jax.device_get(xy_bnd_batch[0])
            mus_bnd_host   = jax.device_get(mus_bnd_batch[0])
            nrmls_bnd_host = jax.device_get(nrmls_bnd_batch[0])
            g_neu_host     = jax.device_get(g_neumann_batch[0])

            log_dict = evaluator(
                state_host,
                batch_host,
                mus_host,
                xy_bnd_host,
                mus_bnd_host,
                nrmls_bnd_host,
                g_neu_host,
                u_ref,
                mus_ref,
                flux_ref,
            )

            t1 = time.perf_counter()
            logger.log_iter(step, t0, t1, log_dict)

        # Checkpointing
        utils.maybe_save(step, model.state, config, workdir, logger)

    return model

