from __future__ import annotations

import os
import numpy as np
from sklearn.cluster import KMeans  # still run on CPU
import jax
import jax.numpy as jnp

from pathlib import Path
from typing import Optional
from .Embedding import Embedding
from .ModHyResNet import ModHyResNet

def init_scale_from_centers(C, q=0.25, scale_kind="sigma"):
    sigma_q = sigma_from_quantile_jax(C, q)

    return sigma_q
    # if scale_kind == "sigma":
    #     return sigma_q
    # elif scale_kind == "log_sigma":
    #     return jnp.log(sigma_q)
    # elif scale_kind == "precision":
    #     return 1.0 / (sigma_q ** 2)
    # elif scale_kind == "full_matrix":
    #     # for M = L^{-1}, use 1/σ on diag
    #     return 1.0 / sigma_q
    # else:
    #     raise ValueError(f"Unknown scale_kind: {scale_kind}")

def sigma_from_quantile_jax(C: jnp.ndarray, q: float = 0.25) -> jnp.ndarray:
    Nc = C.shape[0]
    # (Nc,Nc,d) -> (Nc,Nc) distances
    diffs = C[:, None, :] - C[None, :, :]
    sum_=jnp.sum(diffs**2, axis=-1)
    dists = jnp.sqrt(sum_)
    # flatten upper‐triangle
    iu = jnp.triu_indices(Nc, k=1)
    pairwise = dists[iu]
    return float(jnp.quantile(pairwise, q))

def _maybe_load_centers(centerdirname, nc: int) -> Optional[jnp.ndarray]:
    path = Path(os.path.expandvars(centerdirname))
    fname = path / f"centers_{nc}.npy"
    print('trying to load: ', fname)
    if not fname.exists():
        raise FileNotFoundError(f"Missing center initialization file: {fname}")
    arr = np.load(str(fname))
    print('loaded: ', fname)
    print(arr.shape)
    return jnp.asarray(arr, dtype=jnp.float32)


def update_config_hyres_centers(config, inputs, centerdirname=None, verbose=True):
    if config.center_init_method=="latent_kmeans":  # block centers are the result of kmeans on previous block's output
        compute_latent_kmeans_centers_per_block(config, inputs, centerdirname=centerdirname, verbose=verbose)


def compute_latent_kmeans_centers_per_block(config, inputs, centerdirname, verbose=True, rng_key=None):
    output_net_type = config.arch.output_net_type
    out_dim = config.arch.out_dim
    num_blocks = config.arch.num_blocks

    config.arch.output_net_type = None
    config.arch.out_dim = config.arch.latent_dim

    # Initialize lists for the first block
    config.arch.centers_per_block = []
    config.arch.sigma_inits = []

    # Initialize the first block using provided centers
    print('Nc: ', config.arch.Nc)
    config.arch.input_centers = _maybe_load_centers(centerdirname, config.arch.Nc)
    config.arch.centers_per_block.append(config.arch.input_centers)

    prngkey = jax.random.PRNGKey(int(config.seed))

    if config.arch.use_emb_for_rbf:
        embedding  = Embedding(periodicity=config.arch.periodicity, fourier_emb=config.arch.fourier_emb)
        variables  = embedding.init(prngkey, config.arch.input_centers[0])
        apply_fn   = lambda xi: embedding.apply(variables, xi)
        cntrs_init = jax.vmap(apply_fn)(config.arch.input_centers)
        del embedding, variables
    else:
        cntrs_init = config.arch.input_centers

    config.arch.sigma_inits.append(init_scale_from_centers(cntrs_init, q=0.25, scale_kind=config.arch.scale_kind)) # sigma init for block 0

    # Build progressively for all blocks
    x_init = jnp.ones((config.input_dim,))
    key_base = prngkey

    for b in range(1, config.arch.num_blocks):
        print(f"=== Building block {b} ===")
        config.arch.num_blocks=b

        # Create model for current block
        k_b = jax.random.fold_in(key_base, b)
        model_b   = ModHyResNet(**config.arch)
        variables = model_b.init(k_b, x_init)

        # Apply model to inputs to produce embeddings
        apply_fn = lambda xi: model_b.apply(variables, xi)
        Fx_i = jax.vmap(apply_fn)(inputs)[0]
        del model_b, variables

        # Perform clustering to define next set of centers
        x_host = np.asarray(Fx_i)
        if x_host.shape[0] < config.arch.Nc:
            raise ValueError(f"KMeans requires n_samples >= n_clusters; got n_samples={x_host.shape[0]} < n_clusters={config.arch.Nc}")
        km = KMeans(n_clusters=config.arch.Nc, n_init=10, random_state=0)
        km.fit(x_host)

        next_centers = jnp.asarray(km.cluster_centers_, dtype=jnp.float32)
        next_sigma = init_scale_from_centers(next_centers, q=0.25, scale_kind=config.arch.scale_kind)

        # Store next layer’s initialization
        config.arch.centers_per_block.append(next_centers)
        config.arch.sigma_inits.append(next_sigma)

    config.arch.output_net_type = output_net_type
    config.arch.out_dim = out_dim
    config.arch.num_blocks = num_blocks

    print("\nInitialization complete.")
    print(f"Generated {len(config.arch.centers_per_block)} sets of centers.")
    print(f"Sigma inits: {config.arch.sigma_inits}")
