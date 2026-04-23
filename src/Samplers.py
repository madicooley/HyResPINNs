from abc import ABC, abstractmethod
from functools import partial

import jax.numpy as jnp
from jax import random, pmap, local_device_count

class BaseSampler(ABC):
    def __init__(self, batch_size, rng_key=random.PRNGKey(1234)):
        self.batch_size = batch_size
        self.key = rng_key
        self.num_devices = local_device_count()

    def __iter__(self):
        # Returning self so that __next__ can be called repeatedly.
        return self

    def __next__(self):
        "Generate one batch of data"
        self.key, subkey = random.split(self.key)
        keys = random.split(subkey, self.num_devices)
        batch = self.data_generation(keys)
        return batch

    @abstractmethod
    def data_generation(self, key):
        "Subclasses should implement this!"
        pass


class UniformSampler(BaseSampler):
    def __init__(self, dom, batch_size, rng_key=random.PRNGKey(1234)):
        super().__init__(batch_size, rng_key)
        self.dom = dom
        self.dim = dom.shape[0]

    @partial(pmap, static_broadcasted_argnums=(0,))
    def data_generation(self, key):
        "Generates data containing batch_size samples"
        batch = random.uniform(
            key,
            shape=(self.batch_size, self.dim),
            minval=self.dom[:, 0],
            maxval=self.dom[:, 1],
        )
        return batch


class SubsetSampler(BaseSampler):
    """Uniformly subsample rows from a large (host) array X (and optional C)."""
    def __init__(self, X, C=None, batch_size=1024, replace=False, rng_key=random.PRNGKey(0)):
        super().__init__(batch_size, rng_key)
        self.X = jnp.asarray(X)                     # (N, dx)
        self.C = None if C is None else jnp.asarray(C)  # (N, ...), optional
        self.N = self.X.shape[0]
        self.replace = replace

    @partial(pmap, static_broadcasted_argnums=(0,))
    def data_generation(self, key):
        # Sample global row indices; each device samples its own subset
        idx = random.choice(key, self.N, (self.batch_size,), replace=self.replace)
        X_ss = self.X[idx]
        C_ss = None if self.C is None else self.C[idx]
        return X_ss, C_ss, idx  # idx handy for debugging


class SphereSampler(BaseSampler):
    """
    Generates uniform samples from a 3D unit sphere centered at the origin.
    Optionally, if temporal_dom is provided, it concatenates a temporal batch.
    """
    def __init__(self, temporal_dom, batch_size, rng_key=random.PRNGKey(1234)):
        super().__init__(batch_size, rng_key)
        self.temporal_dom = temporal_dom

    @partial(pmap, static_broadcasted_argnums=(0,))
    def data_generation(self, key):
        "Generates data containing batch_size samples"
        batch = random.normal(key, shape=(self.batch_size, 3))
        norm = jnp.linalg.norm(batch, axis=1, keepdims=True)
        batch = batch / norm

        if self.temporal_dom is not None:
            key, _ = random.split(key)
            t_batch = random.uniform(
                key,
                shape=(self.batch_size, 1),
                minval=self.temporal_dom[0],
                maxval=self.temporal_dom[1],
            )
            batch = jnp.concatenate([t_batch, batch], axis=1)
        return batch


class SpaceSampler(BaseSampler):
    def __init__(self, coords, batch_size, rng_key=random.PRNGKey(1234)):
        super().__init__(batch_size, rng_key)
        self.coords = coords

    @partial(pmap, static_broadcasted_argnums=(0,))
    def data_generation(self, key):
        "Generates data containing batch_size samples"
        idx = random.choice(key, self.coords.shape[0], shape=(self.batch_size,))
        batch = self.coords[idx, :]
        return batch


class TimeSpaceSampler(BaseSampler):
    def __init__(self, temporal_dom, spatial_coords, batch_size, rng_key=random.PRNGKey(1234)):
        super().__init__(batch_size, rng_key)
        self.temporal_dom = temporal_dom
        self.spatial_coords = spatial_coords

    @partial(pmap, static_broadcasted_argnums=(0,))
    def data_generation(self, key):
        "Generates data containing batch_size samples"
        key1, key2 = random.split(key)
        temporal_batch = random.uniform(
            key1,
            shape=(self.batch_size, 1),
            minval=self.temporal_dom[0],
            maxval=self.temporal_dom[1],
        )

        spatial_idx = random.choice(
            key2, self.spatial_coords.shape[0], shape=(self.batch_size,)
        )
        spatial_batch = self.spatial_coords[spatial_idx, :]
        batch = jnp.concatenate([temporal_batch, spatial_batch], axis=1)
        return batch

