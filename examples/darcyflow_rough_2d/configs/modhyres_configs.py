import ml_collections

import jax.numpy as jnp


def get_config():
    """Get the default hyperparameter configuration."""
    config = ml_collections.ConfigDict()

    config.mode = "train"

    # Weights & Biases
    config.wandb = wandb = ml_collections.ConfigDict()
    wandb.project = "PINN-DF_rough"
    wandb.name = "stats_modhybrid"
    wandb.tag = None

    # Physics-informed initialization
    config.use_pi_init = False
    config.init_sigmas="quant_25" # "mean"
    config.center_init_method="latent_kmeans"

    # Arch
    config.arch = arch = ml_collections.ConfigDict()
    arch.arch_name = "ModHyResNet"
    arch.num_blocks = 3
    arch.num_layers = 3
    arch.hidden_dim = 32
    arch.latent_dim = 32
    arch.out_dim = 1
    arch.activation = "tanh"
    arch.dnn_bottle_type = "mlp" #"modmlp"

    arch.output_net_type = "dense"
    arch.outnet_hidden_dim = 32
    arch.outnet_num_layers = 1

    arch.scale_kind  = 'sigma' # 'sigma'|'log_sigma'|'precision'|'full_matrix'
    arch.divide_by_D = False
    arch.init_noise  = 0.0

    arch.use_emb_for_rbf = False  # default: only DNN uses embeddings
    arch.periodicity = None
    arch.fourier_emb = None
    arch.reparam = None

    arch.reparam = ml_collections.ConfigDict(
        {"type": "weight_fact", "mean": 1.0, "stddev": 0.1}
    )

    arch.alpha_init      = 0.0   #sigmoid(0.0) = 0.5
    arch.beta_init       = -5.0  #-5.0 # sigmoid(5.0) apx 1.0
    arch.alpha_sig_temp  = 2.0
    arch.sig_temp        = 1.0
    arch.alpha_skip_mode = "temp_sigmoid"
    arch.res_skip_mode   = "temp_sigmoid"  #"sigmoid" #"free" "sigmoid"

    arch.rbf_kind = "aniso_wendc2"
    arch.sigma_inits = [0.01]*arch.num_blocks

    arch.learn_alphas  = True
    arch.learn_centers = True

    arch.Nc = 32
    arch.input_centers     = None # this gets overwritten in init and is an jnp.array. pre-embedded centers
    arch.centers_per_block = [jnp.zeros((arch.Nc, arch.latent_dim))]*arch.num_blocks
    # arch.centers_per_block[0] = jnp.zeros((arch.Nc, arch.fourier_emb.embed_dim)) # first block size will match fourier embedding
    arch.centers_per_block[0] = jnp.zeros((arch.Nc, 2))

    # Optim
    config.optim = optim = ml_collections.ConfigDict()
    optim.optimizer = "Adam"
    optim.beta1 = 0.9
    optim.beta2 = 0.999
    optim.eps = 1e-8
    optim.learning_rate = 1e-3
    optim.decay_rate = 0.9
    optim.decay_steps = 1000
    optim.staircase = False
    optim.warmup_steps = 5000
    optim.grad_accum_steps = 0
    optim.lr_schedule_type = "exponential_decay"

    # Training
    config.training = training = ml_collections.ConfigDict()
    training.batch_train=False
    training.batch_size_per_device=0
    training.collocation_size="n4"
    training.max_steps = 100000

    # Loss terms
    config.loss = loss = ml_collections.ConfigDict()
    loss.include_skip_reg = True
    loss.neumann_uniqueness="pin" # options: "pin", "zero", None

    # Weighting
    config.weighting = weighting = ml_collections.ConfigDict()
    weighting.scheme = None

    if loss.neumann_uniqueness is not None:
        weighting.init_weights = ml_collections.ConfigDict({"bnd": 100.0, "res": 1.0, "beta_rglr" : 0.001, "alpha_rglr" : 0.001, "unq": 1.0})
    else:
        weighting.init_weights = ml_collections.ConfigDict({"bnd": 100.0, "res": 1.0, "beta_rglr" : 0.001, "alpha_rglr" : 0.001})

    weighting.momentum = 0.9
    weighting.update_every_steps = 1000
    weighting.use_causal = False

    # Logging
    config.logging = logging   = ml_collections.ConfigDict()
    logging.log_every_steps    = 100
    logging.log_errors         = True
    logging.log_bnd_errors     = True
    logging.log_losses         = True
    logging.log_weights        = True
    logging.log_nonlinearities = True
    logging.log_preds          = False
    logging.log_grads          = False
    logging.log_ntk            = False

    # Saving
    config.saving = saving = ml_collections.ConfigDict()
    saving.save_every_steps = 10000
    saving.num_keep_ckpts = 1

    # Input shape for initializing Flax models
    config.input_dim = 2

    # Integer for PRNG random seed.
    config.seed = 42

    return config
