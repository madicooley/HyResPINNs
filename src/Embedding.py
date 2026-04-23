import jax
import jax.numpy as jnp
from flax import linen as nn
from typing import Union, Tuple, Dict
from flax.core.frozen_dict import freeze
from jax.nn.initializers import normal, constant

class PeriodEmbs(nn.Module):
    period: Tuple[float] # Periods for different axes
    axis: Tuple[int]     # Axes where the period embeddings are to be applied
    trainable: Tuple[
        bool
    ]  # Specifies whether the period for each axis is trainable or not

    def setup(self):
        # Initialize period parameters as trainable or constant and store them in a flax frozen dict
        period_params = {}
        for idx, is_trainable in enumerate(self.trainable):
            if is_trainable:
                period_params[f"period_{idx}"] = self.param(
                    f"period_{idx}", constant(self.period[idx]), ()
                )
            else:
                period_params[f"period_{idx}"] = self.period[idx]

        self.period_params = freeze(period_params)

    @nn.compact
    def __call__(self, x):
        """
        Apply the period embeddings to the specified axes.
        """
        y = []
        for i, xi in enumerate(x):
            if i in self.axis:
                idx    = self.axis.index(i)
                period = self.period_params[f"period_{idx}"]
                y.extend([jnp.cos(period * xi), jnp.sin(period * xi)])
            else:
                y.append(xi)

        y = jnp.hstack(y)
        return y

class FourierEmbs(nn.Module):
    embed_scale: float
    embed_dim: int
    trainable: bool = False  # toggle for learned vs static embeddings

    @nn.compact
    def __call__(self, x):
        shape = (x.shape[-1], self.embed_dim // 2)
        if self.trainable:
            # --- Learned frequencies (updated by optimizer) ---
            kernel = self.param("kernel", normal(self.embed_scale), shape)
        else:
            # --- Static frequencies (non-trainable constant) ---
            def init_const(*args, **kwargs):
                """Handles both old and new Flax call signatures."""
                # Try to get RNG if provided, else fall back to fixed key
                key = None
                if len(args) > 0 and isinstance(args[0], jax.Array):
                    key = args[0]
                elif "key" in kwargs:
                    key = kwargs["key"]
                else:
                    key = jax.random.PRNGKey(0)
                return normal(self.embed_scale)(key, shape)

            kernel = self.variable("constants", "kernel", init_const).value

        y = jnp.concatenate(
            [jnp.cos(jnp.dot(x, kernel)), jnp.sin(jnp.dot(x, kernel))],
            axis=-1
        )
        return y


class Embedding(nn.Module):
    periodicity: Union[None, Dict] = None
    fourier_emb: Union[None, Dict] = None

    @nn.compact
    def __call__(self, x):
        if self.periodicity:
            x = PeriodEmbs(**self.periodicity)(x)

        if self.fourier_emb:
            x = FourierEmbs(**self.fourier_emb)(x)

        return x
