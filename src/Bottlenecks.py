import jax
import jax.numpy as jnp
from flax import linen as nn
from typing import Union, Dict
from jax.nn.initializers import constant
from jax.nn import softplus
from jax import vmap
from functools import partial
from jax import jit
import jax.random as jr

from typing import Optional, Union, Dict, List, Any

from .Embedding import Embedding
from .utils import _get_activation
from .Dense import Dense
from .MLP import Mlp


def inv_softplus(y):
    # stable inverse for softplus (y > 0)
    # solve for x: softplus(x) = y -> x = log(exp(y) - 1)
    return jnp.log(jnp.expm1(y))


def identity_init(scale: float = 1.0):
    """
    Places a (scaled) identity I_k in the top-left of a (out, in) matrix,
    where k = min(out, in), and zeros elsewhere.
    """
    def init(key, shape, dtype=jnp.float32):
        out, inp = shape
        k = min(out, inp)
        # start with all zeros
        mat = jnp.zeros(shape, dtype=dtype)
        # create k×k identity
        I = scale * jnp.eye(k, dtype=dtype)
        # place it in the top-left corner
        return mat.at[:k, :k].set(I)
    return init


class PIBottleneckV2(nn.Module):
    hidden_dim: int
    output_dim: int
    activation: str
    nonlinearity: float
    reparam: Union[None, Dict]

    def setup(self):
        self.activation_fn = _get_activation(self.activation)

    @nn.compact
    def __call__(self, x):
        """
        Physics-informed bottleneck block: Add the skip connection after the activation function,
        which is different from the original ResNet, making it an identity mapping at initialization
        """
        identity = x

        x = Dense(features=self.hidden_dim, reparam=self.reparam)(x)
        x = self.activation_fn(x)

        x = Dense(features=self.hidden_dim, reparam=self.reparam)(x)
        x = self.activation_fn(x)

        x = Dense(features=self.output_dim, reparam=self.reparam)(x) # output_dim is latent dim
        x = self.activation_fn(x)

        # alpha = self.param("alpha", constant(self.nonlinearity), (1,))
        # x = alpha * x + (1 - alpha) * identity

        x = ResidualSkip(mode='free', beta_init=self.nonlinearity, latent_dim=self.output_dim)(identity, x)

        return x


class PIModifiedBottleneckV2(nn.Module):
    hidden_dim: int
    output_dim: int
    activation: str
    reparam: Union[None, Dict]
    num_layers: int = 2

    def setup(self):
        self.activation_fn = _get_activation(self.activation)

    @nn.compact
    def __call__(self, x):
        # identity = x
        u = Dense(features=self.hidden_dim, reparam=self.reparam)(x)
        u = self.activation_fn(u)

        v = Dense(features=self.hidden_dim, reparam=self.reparam)(x)
        v = self.activation_fn(v)

        for _ in range(self.num_layers):
            x = Dense(features=self.hidden_dim, reparam=self.reparam)(x)
            x = self.activation_fn(x)
            x = x * u + (1.0 - x) * v

        x = Dense(features=self.output_dim, reparam=self.reparam)(x)
        x = self.activation_fn(x)

        return x


def wendland_c2(r):
    return jnp.where(r < 1.0, (1.0 - r)**6 * (35.0*r**2 + 18.0*r + 3.0), 0.0)

def _as_batch(x):
    if x.ndim == 1:
        return x[None, :], False
    elif x.ndim == 2:
        return x, True
    else:
        raise ValueError(f"inputs must be (D,) or (B,D); got {x.shape}")

@partial(jit, static_argnames=('scale_kind','divide_by_D'))
def wendland_c2_rbf(inputs, centers, scales, *, scale_kind: str, divide_by_D: bool=False, eps=1e-12):
    """
    inputs: (D,) or (B,D)
    centers: (Nc,D)
    scales: stored params, interpretation depends on scale_kind:
      - 'sigma'       : scales = σ            (iso: (Nc,), aniso: (Nc,D))
      - 'log_sigma'   : scales = α=log σ      (iso: (Nc,), aniso: (Nc,D))
      - 'precision'   : scales = λ = 1/σ^2    (iso: (Nc,), aniso: (Nc,D))
      - 'full_matrix' : scales = M = L^{-1}   (Nc,D,D)  (r^2 = (x-c)^T (M^T M) (x-c))
    """
    xb, batched = _as_batch(inputs)        # (B,D)
    Nc, D = centers.shape

    def r2_iso(center, s, x):
        diff  = x - center                  # (B,D)
        diff2 = diff * diff                # (B,D)
        if scale_kind == 'sigma':
            inv_sigma2 = 1.0 / (s * s)
            r2 = jnp.sum(diff2, axis=-1) * inv_sigma2
        elif scale_kind == 'log_sigma':
            inv_sigma2 = jnp.exp(-2.0 * s) # s=log σ
            r2 = jnp.sum(diff2, axis=-1) * inv_sigma2
        elif scale_kind == 'precision':
            # s = λ
            r2 = jnp.sum(diff2, axis=-1) * s
        else:
            raise ValueError("full_matrix not iso")
        return r2

    def r2_aniso(center, s, x):
        diff = x - center                  # (B,D)

        if scale_kind == 'sigma':
            inv_sigma2 = 1.0 / (s * s)     # s=(D,)
            r2 = jnp.sum((diff*diff) * inv_sigma2, axis=-1)

        elif scale_kind == 'log_sigma':
            inv_sigma2 = jnp.exp(-2.0 * s) # s=log σ per-dim
            r2 = jnp.sum((diff*diff) * inv_sigma2, axis=-1)

        elif scale_kind == 'precision':
            # s = λ per-dim
            r2 = jnp.sum((diff*diff) * s, axis=-1)

        elif scale_kind == 'full_matrix':
            # s = M = L^{-1} of shape (D,D); r^2 = || M (x-c) ||^2
            y  = diff @ s.T                 # (B,D)
            r2 = jnp.sum(y*y, axis=-1)

        else:
            raise ValueError(f"bad scale_kind={scale_kind}")
        return r2

    if scales.ndim == 1:      # iso: (Nc,)
        r2_one = r2_iso
    elif scales.ndim == 2:    # aniso: (Nc,D)
        r2_one = r2_aniso
    elif scales.ndim == 3:    # full matrix: (Nc,D,D)
        r2_one = r2_aniso
    else:
        raise ValueError(f"scales has wrong shape: {scales.shape}")

    f_center = lambda c, s: vmap(lambda xi: r2_one(c, s, xi))(xb)  # (B,)
    r2_mat   = vmap(f_center, in_axes=(0, 0))(centers, scales)     # (Nc,B)
    r2       = r2_mat.T                                            # (B,Nc)

    if divide_by_D:
        r2 = r2 / D

    r   = jnp.sqrt(jnp.maximum(r2, 0.0) + eps)
    out = wendland_c2(r)
    return out if batched else out[0]


class RBFBottleneck(nn.Module):
    centers_init: jnp.ndarray   # (Nc, D)
    Nc: int
    block_id: int
    latent_dim: int
    reparam: Union[None, Dict]
    sigma_init: float = 0.7
    learn_centers: bool = False
    rbf_kind: str = 'aniso_wendc2'   # 'iso_*', 'aniso_*', 'anisofull_*'
    scale_kind: str = 'precision'    # 'sigma'|'log_sigma'|'precision'|'full_matrix'
    divide_by_D: bool = False
    init_noise: float = 1e-2
    dtype: any = jnp.float32

    @nn.compact
    def __call__(self, x):
        centers_init = jnp.asarray(self.centers_init, self.dtype)
        Nc, D = centers_init.shape

        # --- centers ---
        if self.learn_centers:
            centers = self.param("centers", lambda rng, shape: centers_init, centers_init.shape)
        else:
            centers = centers_init

        # --- choose scale tensor shape ---
        sigtype = self.rbf_kind.split('_')[0]
        if sigtype == 'iso':
            shape = (Nc,)
        elif sigtype == 'aniso':
            shape = (Nc, D)
        elif sigtype == 'anisofull':
            shape = (Nc, D, D)
        else:
            raise ValueError(f"bad rbf_kind={self.rbf_kind}")

        key = jax.random.PRNGKey(0)
        def add_noise(t, std): return t + std * jr.normal(key, t.shape, dtype=t.dtype)

        # --- scale parameterization ---
        if self.scale_kind == 'sigma':
            raw = self.param(
                "sigma_raw",
                # lambda rng, shape: jnp.full(shape, self.sigma_init, self.dtype),
                lambda rng, shape: jnp.full(shape, inv_softplus(self.sigma_init), self.dtype),
                shape)
            scales = softplus(raw) + 1e-6  # σ = softplus(raw)

        elif self.scale_kind == 'log_sigma':
            raw = self.param(
                "log_sigma_raw",
                lambda rng, shape: jnp.full(shape, jnp.log(self.sigma_init), self.dtype),
                shape)
            scales = jnp.exp(raw)  # σ = exp(raw)

        elif self.scale_kind == 'precision':
            lam_init = 1.0 / (self.sigma_init ** 2)
            raw = self.param(
                "lambda_raw",
                lambda rng, shape: jnp.full(shape, lam_init, self.dtype),
                shape)
            scales = softplus(raw) + 1e-6  # λ = softplus(raw)

        elif self.scale_kind == 'full_matrix':
            if sigtype != 'anisofull':
                raise ValueError("full_matrix requires anisofull_* kind")
            base = jnp.zeros(shape, self.dtype)
            base = base.at[..., jnp.arange(D), jnp.arange(D)].set(1.0 / self.sigma_init)
            raw = self.param("lambda_matrix_raw",
                lambda rng, shape: add_noise(base, self.init_noise),
                shape)
            scales = softplus(raw) + 1e-6

        else:
            raise ValueError(f"bad scale_kind={self.scale_kind}")

        # optional noise
        if self.init_noise > 0 and self.scale_kind in ('sigma', 'precision'):
            scales = add_noise(scales, self.init_noise)

        # --- compute RBF values ---
        if 'wendc2' in self.rbf_kind:
            rbf_vals = wendland_c2_rbf(
                x, centers, scales,
                scale_kind=self.scale_kind,
                divide_by_D=self.divide_by_D
            )
        else:
            raise ValueError(f"Unsupported RBF kind: {self.rbf_kind}")

        out = nn.Dense(features=self.latent_dim, dtype=self.dtype)(rbf_vals)
        return out

class MLPBottleneck(nn.Module):
    hidden_dim: int
    latent_dim: int
    num_layers: int
    activation: str
    reparam: Union[None, Dict] = None
    arch_name: Optional[str] = "MlpBottle"

    def setup(self):
        self.activation_fn = _get_activation(self.activation)

    @nn.compact
    def __call__(self, x):
        for _ in range(self.num_layers-1):
            x = Dense(features=self.hidden_dim, reparam=self.reparam)(x)
            x = self.activation_fn(x)
        x = Dense(features=self.latent_dim, reparam=self.reparam)(x)
        # x = self.activation_fn(x)
        return x


class ResidualSkip(nn.Module):
    """Flexible residual skip connection with projection and various beta strategies."""
    latent_dim: int
    mode: str = "sigmoid"  # 'sigmoid', 'temp_sigmoid', 'free'
    beta_init: float = 0.0
    name: str = "residual_skip"
    temperature: float = 2.0  # Add this default argument

    @nn.compact
    def __call__(self, identity, x):
        # print("beta_init: ", self.beta_init, "mode: ", self.mode)
        # print('Residual skip. identity: ', identity.shape, 'x: ', x.shape)
        # Project identity if needed
        if identity.shape[-1] == self.latent_dim:
            residual = identity
        else:
            residual = nn.Dense(
                self.latent_dim,
                kernel_init=identity_init(),     # Init close to identity
                bias_init=nn.initializers.zeros,
                name=f"{self.name}_proj"
            )(identity)

        # Determine beta strategy
        if self.mode == "sigmoid":
            raw_beta = self.param("beta", constant(self.beta_init), (1,))
            beta = jax.nn.sigmoid(raw_beta)  # in [0, 1]

        elif self.mode == "temp_sigmoid":
            raw_beta = self.param("beta", constant(self.beta_init), (1,))
            beta = jax.nn.sigmoid(raw_beta / self.temperature)  # in [0, 1]

        elif self.mode == "free":
            beta = self.param("beta", constant(self.beta_init), (1,))  # no sigmoid

        else:
            raise ValueError(f"Unknown mode: {self.mode}")

        # Blend using chosen beta
        return beta * x + (1.0 - beta) * residual  # resual is the input/skip, x is the most recent block output


