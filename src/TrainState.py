
import jax.numpy as jnp
import optax
from jax.example_libraries import optimizers
from flax.training import train_state
from typing import Dict
from flax import jax_utils
from jax.tree_util import tree_map
from jax import lax, random

from .ModHyResNet import ModHyResNet

class TrainState(train_state.TrainState):
    weights: Dict
    momentum: float

    def apply_weights(self, weights, **kwargs):
        """Updates `weights` using running average  in return value.

        Returns:
          An updated instance of `self` with new weights updated by applying `running_average`,
          and additional attributes replaced as specified by `kwargs`.
        """
        # print('apply_wigdhts: ', weights)
        # print(self.weights)

        # debug.print("\nweights. alpha_reg={}", weights["alpha_reg"])
        # debug.print("self.weights. alpha_reg={}", self.weights["alpha_reg"])

        running_average = (
            lambda old_w, new_w: old_w * self.momentum + (1 - self.momentum) * new_w
        )
        weights = tree_map(running_average, self.weights, weights)
        weights = lax.stop_gradient(weights)

        # debug.print("weights. ics={}", weights["ics"])
        # debug.print("weights. alpha_rglr={}", weights["alpha_rglr"])

        return self.replace(
            step=self.step,
            params=self.params,
            opt_state=self.opt_state,
            weights=weights,
            **kwargs,
        )

def _create_arch(config):
    if config.arch_name == "ModHyResNet":
        arch = ModHyResNet(**config)

    else:
        raise NotImplementedError(f"Arch {config.arch_name} not supported yet!")

    return arch

def _create_optimizer(config, mask=None):

    if config.lr_schedule_type=="exponential_decay":
        lr = optax.exponential_decay(
            init_value=config.learning_rate,
            transition_steps=config.decay_steps,
            decay_rate=config.decay_rate,
            staircase=config.staircase
            )
    elif config.lr_schedule_type=="inverse_time_decay":
        lr = optimizers.inverse_time_decay(
            step_size=config.learning_rate,
            decay_steps=config.decay_steps,
            decay_rate=config.decay_rate,
            staircase=config.staircase
        )
    elif config.lr_schedule_type=="cosine_decay":
        lr = optax.cosine_decay_schedule(
            init_value=config.learning_rate,    # max LR (η_max)
            decay_steps=config.decay_steps,  # total training steps
            alpha=0.0            # final fraction of init_value (η_min / η_max)
        )

    if config.warmup_steps > 0:
        warmup = optax.linear_schedule(init_value=0.0, end_value=config.learning_rate,
                                       transition_steps=config.warmup_steps)

        lr = optax.join_schedules([warmup, lr], [config.warmup_steps])

    if config.optimizer == "Adam":
        tx = optax.adam(
            learning_rate=lr, b1=config.beta1, b2=config.beta2, eps=config.eps
        )

    # Gradient accumulation
    if config.grad_accum_steps > 1:
        tx = optax.MultiSteps(tx, every_k_schedule=config.grad_accum_steps)

    if mask is not None:
        # Create optimizer: tx + masked(set_to_zero)
        tx = optax.chain(
            tx,
            optax.masked(optax.set_to_zero(), mask)
        )

    return lr, tx
    

# Helper: figure out proper init inputs for PINN model initialization ----------
def _infer_init_args(config, x_init):
    """Returns the single input tensor to pass into `arch.init(rng, x)`."""
    if x_init is not None:
        return (x_init,)

    input_dim = getattr(config, "input_dim", None)
    if input_dim is None:
        input_dim = getattr(config.arch, "input_dim", None)
    if input_dim is None:
        raise ValueError(
            "Cannot infer input_dim for PINN model. "
            "Provide config.input_dim or config.arch.input_dim, or pass x_init."
        )
    return (jnp.ones((1, int(input_dim))),)


def _create_train_state(config, x_init=None, params=None, weights=None, mask=None):
    # 1) Build the module
    arch = _create_arch(config.arch)

    # 2) Optimizer
    lr, tx = _create_optimizer(config.optim, mask=mask)
    
    # print('LR decay schedule: ')
    # for i in range(config.training.max_steps):
    #     if i%5000==0 or i==config.training.max_steps-1:
    #         print(i, lr(i))

    # 3) Initialize params if not provided
    if params is None:
        rng = random.PRNGKey(config.seed)
        init_args = _infer_init_args(config, x_init)
        print('init_args: ', init_args[0].shape)
        params = arch.init(rng, *init_args)

    # 4) Weights dict (for your multi-loss weighting)
    if weights is None:
        weights = dict(config.weighting.init_weights)

    # 5) Create TrainState
    state = TrainState.create(
        apply_fn=arch.apply,
        params=params,
        tx=tx,
        weights=weights,
        momentum=config.weighting.momentum,
    )

    # 6) Replicate for pmap setups
    return jax_utils.replicate(state)
