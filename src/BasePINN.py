import jax.numpy as jnp
from functools import partial
from jax import lax, jit, grad, pmap, jacrev
from jax.tree_util import tree_map, tree_reduce, tree_leaves
from jax import tree_util
from .TrainState import _create_train_state
from .utils import flatten_pytree

def merge_grads(trainable_grads, mask, full_params):
    """Reconstruct a full gradient tree with zeros for frozen params."""
    # This assumes mask is structured exactly like full_params, with bools
    def mask_leaf(g, m, p):
        if m is None:
            raise ValueError("Mask is missing an entry for a parameter")
        if m:
            return jnp.zeros_like(p)
        else:
            return g

    return tree_map(mask_leaf, trainable_grads, mask, full_params, is_leaf=lambda x: isinstance(x, bool) or x is None)

def merge_params(trainable, frozen):
    """Merges two PyTrees, taking values from trainable if present, else from frozen."""
    return tree_util.tree_map(
        lambda t, f: t if t is not None else f,
        trainable,
        frozen,
        is_leaf=lambda x: x is None
    )

def _split_trainable(param, keep):
    if keep:
        return None
    else:
        return param

def get_trainable(params, mask):
    return tree_util.tree_map(_split_trainable, params, mask)


def _split_untrainable(param, keep):
    if keep:
        return param
    else:
        return None

def get_untrainable(params, mask):
    return tree_util.tree_map(_split_untrainable, params, mask)

class PINN:
    def __init__(self, config, x_init=None, trainable_mask=None):
        self.trainable_mask = trainable_mask
        self.config = config
        self.state  = _create_train_state(config, x_init=x_init, mask=trainable_mask)

    def u_net(self, params, *args):
        raise NotImplementedError("Subclasses should implement this!")

    def r_net(self, params, *args):
        raise NotImplementedError("Subclasses should implement this!")

    def losses(self, params, batch, *args):
        raise NotImplementedError("Subclasses should implement this!")

    def compute_diag_ntk(self, params, batch, *args):
        raise NotImplementedError("Subclasses should implement this!")

    @partial(jit, static_argnums=(0,))
    def loss(self, trainable_params, frozen_params, weights, batch, *args):
        if self.trainable_mask is not None:
            params = merge_params(trainable_params, frozen_params)
        else:
            params = trainable_params

        # print('loss(). batch: ', batch.shape) #
        # Compute losses
        losses = self.losses(params, batch, *args)

        # Compute weighted loss
        weighted_losses = tree_map(lambda x, y: x * y, losses, weights)

        # Sum weighted losses
        loss = tree_reduce(lambda x, y: x + y, weighted_losses)

        return loss

    @partial(jit, static_argnums=(0,))
    def compute_weights(self, params, batch, *args):
        if self.config.weighting.scheme == "grad_norm":
            # Compute the gradient of each loss w.r.t. the parameters
            grads = jacrev(self.losses)(params, batch, *args)

            # Compute the grad norm of each loss
            grad_norm_dict = {}
            for key, value in grads.items():
                flattened_grad = flatten_pytree(value)
                grad_norm_dict[key] = jnp.linalg.norm(flattened_grad)

            # Compute the mean of grad norms over all losses
            mean_grad_norm = jnp.mean(jnp.stack(tree_leaves(grad_norm_dict)))
            # Grad Norm Weighting
            w = tree_map(
                lambda x: (mean_grad_norm / (x + 1e-5 * mean_grad_norm)), grad_norm_dict
            )

        elif self.config.weighting.scheme == "ntk":
            # Compute the diagonal of the NTK of each loss
            ntk = self.compute_diag_ntk(params, batch, *args)

            # Compute the mean of the diagonal NTK corresponding to each loss
            mean_ntk_dict = tree_map(lambda x: jnp.mean(x), ntk)

            # Compute the average over all ntk means
            mean_ntk = jnp.mean(jnp.stack(tree_leaves(mean_ntk_dict)))

            # NTK Weighting
            w = tree_map(lambda x: (mean_ntk / (x + 1e-5 * mean_ntk)), mean_ntk_dict)

        return w

    @partial(pmap, axis_name="batch", static_broadcasted_argnums=(0,))
    def update_weights(self, state, batch, *args):
        weights = self.compute_weights(state.params, batch, *args)
        weights = lax.pmean(weights, "batch")

        if "HyResNet" in self.config.arch.arch_name:
            if self.config.loss.include_skip_reg:
                if self.config.arch.learn_alphas:
                    weights["alpha_rglr"]=state.weights['alpha_rglr']
                weights["beta_rglr"]=state.weights['beta_rglr']

        state = state.apply_weights(weights=weights)
        return state


    @partial(pmap, axis_name="batch", static_broadcasted_argnums=(0,))
    def step(self, state, batch, *args):
        if self.trainable_mask is not None:
            trainable = get_trainable(state.params, self.trainable_mask)
            frozen    = get_untrainable(state.params, self.trainable_mask)
        else:
            trainable = state.params
            frozen = None

        # print('step(). batch: ', batch.shape) # step(). batch:  (1000, 128, 1)

        grads = grad(self.loss)(trainable, frozen, state.weights, batch, *args)
        # debug.print("Gradients: {}", grads)

        grads = lax.pmean(grads, "batch")

        if self.trainable_mask is not None: # Merge back to full gradient tree for Optax
            full_grads = merge_grads(grads, self.trainable_mask, state.params)
        else:
            full_grads = grads

        return state.apply_gradients(grads=full_grads)

