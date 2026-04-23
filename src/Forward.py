import jax.numpy as jnp
from .BasePINN import PINN

class ForwardIVP(PINN):
    def __init__(self, config, x_init=None):
        super().__init__(config, x_init=x_init)

        if config.weighting.use_causal:
            self.tol = config.weighting.causal_tol
            self.num_chunks = config.weighting.num_chunks
            self.M = jnp.triu(jnp.ones((self.num_chunks, self.num_chunks)), k=1).T


class ForwardBVP(PINN):
    def __init__(self, config, x_init=None):
        super().__init__(config, x_init=x_init)
