import jax
import jax.numpy as jnp
from flax import linen as nn
from typing import Optional, Union, Dict, List, Any
from jax.nn.initializers import constant

from .utils import _get_activation
from .Embedding import Embedding
from .Bottlenecks import RBFBottleneck, MLPBottleneck, PIModifiedBottleneckV2, ResidualSkip
from .Dense import Dense
from .MLP import Mlp

class ModifiedHybridBottleneck(nn.Module):
    hidden_dim: int
    latent_dim: int
    activation: str
    block_id: int
    sigma_init: float
    rbf_kind: str
    Nc: int
    num_layers: int
    centers_init: jnp.ndarray
    learn_centers: bool
    dnn_bottle_type: str = "mlp"
    output_norm: Optional[str] = None
    res_skip_mode: str = "sigmoid"
    sig_temp: float = 1.0
    alpha_sig_temp: float = 1.0
    learn_alphas: bool = True
    alpha_init: float = 0.0
    alpha_skip_mode: str = "sigmoid"
    beta_init: float = 0.0
    use_emb_for_rbf: bool = False
    scale_kind: str = "log_sigma"
    divide_by_D: bool = False
    init_noise: float = 1e-2
    periodicity: Union[None, Dict] = None
    fourier_emb: Union[None, Dict] = None
    reparam: Union[None, Dict] = None

    def setup(self):
        self.activation_fn = _get_activation(self.activation)
        self.embedding_layer = Embedding(periodicity=self.periodicity, fourier_emb=self.fourier_emb)

    @nn.compact
    def __call__(self, x):
        cntrs_init = self.centers_init
        identity   = x
        nrl_x      = x
        rbf_x      = x

        if self.block_id > 0:
            # Optional feature-wise normalization on intermediate latent states.
            if self.output_norm == "perfeature_norm":
                x = self.activation_fn(x)
                x = (x - jnp.mean(x, axis=-1, keepdims=True)) / (
                    jnp.std(x, axis=-1, keepdims=True) + 1e-6
                )
            elif self.output_norm == "batch_norm":
                x = self.activation_fn(x)
                mean = jnp.mean(x, axis=0, keepdims=True)
                std = jnp.std(x, axis=0, keepdims=True)
                x = (x - mean) / (std + 1e-6)
            identity = x
            nrl_x = x
            rbf_x = x

        if self.block_id==0:
            embs     = self.embedding_layer(x)
            nrl_x    = embs # DNN input
            identity = embs

            if self.use_emb_for_rbf:
                rbf_x = embs
                # Apply to centers using vmap
                embed_fn = lambda c: self.embedding_layer(c)
                cntrs_init = jax.vmap(embed_fn)(self.centers_init)

        rbf_out = RBFBottleneck(
                centers_init=cntrs_init,
                Nc=self.Nc,
                block_id=self.block_id,
                latent_dim=self.latent_dim,
                rbf_kind=self.rbf_kind,        # iso_wendc2 | aniso_wendc2 | anisofull_wendc2
                scale_kind=self.scale_kind,    # sigma | log_sigma | precision | full_matrix
                sigma_init=self.sigma_init,    # interpreted as σ if you switch variants
                divide_by_D=self.divide_by_D,
                init_noise=self.init_noise,
                reparam=self.reparam
            )(rbf_x)

        if self.dnn_bottle_type=="mlp":
            nrl_out = MLPBottleneck(
                hidden_dim=self.hidden_dim,
                latent_dim=self.latent_dim,
                num_layers=self.num_layers,
                activation=self.activation,
                reparam=self.reparam,
            )(nrl_x)
        elif self.dnn_bottle_type=="modmlp":
            nrl_out = PIModifiedBottleneckV2(
                hidden_dim=self.hidden_dim,
                output_dim=self.latent_dim,
                num_layers=self.num_layers,
                # nonlinearity=0.0,
                activation=self.activation,
                reparam=self.reparam,
            )(nrl_x)

        if self.learn_alphas:
            if self.alpha_skip_mode=="sigmoid":
                alpha = self.param("alpha", constant(self.alpha_init), (1,))  # sigmoid(0.0) ≈ 0.5
                sig_alpha = jax.nn.sigmoid(alpha)

            elif self.alpha_skip_mode=="temp_sigmoid":
                alpha = self.param("alpha", constant(self.alpha_init), (1,))  # sigmoid(0.0) ≈ 0.5
                sig_alpha = jax.nn.sigmoid(alpha / self.alpha_sig_temp)

            elif self.alpha_skip_mode=="free":
                alpha = self.param("alpha", constant(self.alpha_init), (1,))  # sigmoid(0.0) ≈ 0.5
                sig_alpha = alpha
        else:
            sig_alpha = self.alpha_init

        x = sig_alpha*nrl_out + (1.0 - sig_alpha)*rbf_out  # smaller sigalpha means more RBF, bigger sigalpha means more NN
        x = self.activation_fn(x)
        x = ResidualSkip(mode=self.res_skip_mode, beta_init=self.beta_init, latent_dim=self.latent_dim, temperature=self.sig_temp)(identity, x)

        return x


class ModHyResNet(nn.Module):
    arch_name: Optional[str] = "ModHyResNet"

    num_layers: int = 2   # num layers in each NN of blocks
    hidden_dim: int = 256 # hidden dim in each NN of blocks
    latent_dim: int = 64  # 'p' parameter
    activation: str = "tanh"
    output_norm: Optional[str] = None

    alpha_skip_mode: str = "sigmoid"
    res_skip_mode: str = "sigmoid"
    alpha_init: float = 0.0
    beta_init: float = 0.0
    alpha_sig_temp: float = 1.0
    sig_temp: float = 1.0
    learn_alphas: bool = True

    dnn_bottle_type: str = "mlp"
    periodicity: Union[None, Dict] = None
    fourier_emb: Union[None, Dict] = None
    reparam: Union[None, Dict] = None
    use_emb_for_rbf: bool = False

    Nc: int = 8
    centers_per_block: Union[None, Dict[int, jnp.ndarray]] = None
    learn_centers: bool = False
    sigma_inits: List[float] = None
    rbf_kind: str = "isogauss"
    scale_kind: str = 'precision'    # 'sigma'|'log_sigma'|'precision'|'full_matrix'
    divide_by_D: bool = True
    init_noise: float = 1e-2

    output_net_type: str = "dense"
    input_centers: Union[None, jnp.ndarray] = None
    out_dim:    int = 1
    num_blocks: int = 2
    no_final: bool = False
    pi_init: Union[None, jnp.ndarray] = None

    outnet_hidden_dim: int = 256
    outnet_num_layers: int = 3

    @nn.compact
    def __call__(self, x):
        for i in range(0, self.num_blocks):
            x = ModifiedHybridBottleneck(
                periodicity   = self.periodicity,
                fourier_emb   = self.fourier_emb,
                num_layers    = self.num_layers,
                hidden_dim    = self.hidden_dim,
                latent_dim    = self.latent_dim,
                activation    = self.activation,
                reparam       = self.reparam,
                sigma_init    = self.sigma_inits[i],
                rbf_kind      = self.rbf_kind,
                Nc            = self.Nc,
                centers_init  = self.centers_per_block[i],
                learn_centers = self.learn_centers,
                dnn_bottle_type = self.dnn_bottle_type,
                output_norm   = self.output_norm,
                res_skip_mode = self.res_skip_mode,
                learn_alphas  = self.learn_alphas,
                alpha_init    = self.alpha_init,
                beta_init     = self.beta_init,
                sig_temp      = self.sig_temp,
                alpha_skip_mode = self.alpha_skip_mode,
                alpha_sig_temp = self.alpha_sig_temp,
                scale_kind      = self.scale_kind,
                divide_by_D     = self.divide_by_D,
                init_noise      = self.init_noise,
                use_emb_for_rbf = self.use_emb_for_rbf,
                block_id       = i
            )(x)

        y = x

        if self.output_net_type=="dense":
            y = Dense(features=self.out_dim, reparam=self.reparam)(y)

        elif self.output_net_type=="mlp":
            y = Mlp(
                hidden_dim=self.outnet_hidden_dim,
                out_dim=self.out_dim,
                num_layers=self.outnet_num_layers,
                activation=self.activation,
                reparam=self.reparam,
            )(y)[1]

        if self.pi_init is not None:
            kernel = self.param("pi_init", constant(self.pi_init), self.pi_init.shape)
            y = jnp.dot(y, kernel)

        return x, y

