import os
import json
import pickle
import subprocess
from pathlib import Path
from functools import partial
from flax import linen as nn
import jax
import jax.numpy as jnp
import pprint
import numpy as np
from jax import jit, grad, random
from jax.tree_util import tree_map
from jax.nn.initializers import normal
from jax.flatten_util import ravel_pytree
from jax.lib import xla_bridge
from flax.training import checkpoints
from typing import Any, Iterable, Mapping, MutableMapping, Sequence, Tuple
import pprint
import json
import hashlib
import ml_collections

from src.Logger import Logger

activation_fn = {
    "leaky_relu" : nn.leaky_relu,
    "relu": nn.relu,
    "gelu": nn.gelu,
    "swish": nn.swish,
    "sigmoid": nn.sigmoid,
    "tanh": jnp.tanh,
    "sin": jnp.sin,
    "linear": lambda x: x # jnp.identity
}


def _abs_path(pathlike) -> Path:
    return Path(pathlike).expanduser().resolve()


def farthest_point_sampling(X, k, typ='det', seed=None):
    """
    Greedy farthest point sampling.
    X: (N, d) array of data points
    k: number of centers
    typ: 'det' (deterministic) or 'random' (first center random)
    seed: optional random seed for reproducibility
    Returns: indices of chosen centers
    """
    N, d = X.shape
    centers = []

    if typ == 'random':
        if seed is not None:
            rng = np.random.default_rng(seed)
            idx = rng.integers(0, N)   # reproducible random choice
        else:
            idx = np.random.randint(0, N)
    elif typ == 'det':
        idx = np.argmin(np.linalg.norm(X, axis=1))

    centers.append(idx)

    # distances to nearest chosen center
    dist = np.full(N, np.inf)
    for _ in range(1, k):
        dist = np.minimum(dist, np.linalg.norm(X - X[centers[-1]], axis=1))
        idx = np.argmax(dist)
        centers.append(idx)

    return np.array(centers)


def _safe_softmax(x, axis=-1):
    # Stable softmax
    x = x - jnp.max(x, axis=axis, keepdims=True)
    return jnp.exp(x) / jnp.sum(jnp.exp(x), axis=axis, keepdims=True)

def maybe_save(step: int, state, config: ml_collections.ConfigDict, workdir: str, logger: Logger) -> None:
    if config.saving.save_every_steps is None:
        return
    if (step + 1) % config.saving.save_every_steps != 0 and (step + 1) != config.training.max_steps:
        return

    run_dir = _abs_path(workdir) / config.wandb.name
    ckpt_path = run_dir / "ckpt"
    cfg_path = run_dir / "config"
    ckpt_path.mkdir(parents=True, exist_ok=True)
    cfg_path.mkdir(parents=True, exist_ok=True)

    save_checkpoint(state, str(ckpt_path), keep=config.saving.num_keep_ckpts)
    save_config(config, str(cfg_path))
    logger.info(f"Saved checkpoint to: {ckpt_path}")

def log_device_info(logger: Logger) -> None:
    backend = xla_bridge.get_backend().platform
    logger.info(f"JAX backend platform: {backend}")
    gpus = [d for d in jax.devices() if d.platform == "gpu"]
    if gpus:
        for d in gpus:
            logger.info(f"Found GPU device → id: {d.id}, kind: {d.device_kind}")
    else:
        logger.info("No GPU devices found; running on CPU.")


def _get_activation(str):
    if str in activation_fn:
        return activation_fn[str]

    else:
        raise NotImplementedError(f"Activation {str} not supported yet!")


def _weight_fact(init_fn, mean, stddev):
    def init(key, shape):
        key1, key2 = random.split(key)
        w = init_fn(key1, shape)
        g = mean + normal(stddev)(key2, (shape[-1],))
        g = jnp.exp(g)
        v = w / g
        return g, v

    return init

def flatten_pytree(pytree):
    return ravel_pytree(pytree)[0]


@partial(jit, static_argnums=(0,))
def jacobian_fn(apply_fn, params, *args):
    # apply_fn needs to be a scalar function
    J = grad(apply_fn, argnums=0)(params, *args)
    J, _ = ravel_pytree(J)
    return J


@partial(jit, static_argnums=(0,))
def ntk_fn(apply_fn, params, *args):
    # apply_fn needs to be a scalar function
    J = jacobian_fn(apply_fn, params, *args)
    K = jnp.dot(J, J)
    return K


def save_checkpoint(state, workdir, keep=5, name=None):
    workdir = _abs_path(workdir)
    # Create the workdir if it doesn't exist.
    if not os.path.isdir(workdir):
        os.makedirs(workdir)

    # Save the checkpoint.
    if jax.process_index() == 0:
        # Get the first replica's state and save it.
        state = jax.device_get(tree_map(lambda x: x[0], state))
        step = int(state.step)
        checkpoints.save_checkpoint(str(workdir), state, step=step, keep=keep)


def restore_checkpoint(state, workdir, step=None, verbose=True):
    workdir = _abs_path(workdir)
    # check if passed state is in a sharded state
    # if so, reduce to a single device sharding
    if isinstance(
        #
        #jax.tree_map(lambda x: x.sharding, jax.tree_leaves(state.params))[0],
        jax.tree_util.tree_map(lambda x: x.sharding, jax.tree_util.tree_leaves(state.params))[0],
        jax.sharding.PmapSharding,
    ):
        state = jax.tree_util.tree_map(lambda x: x[0], state)

    # ensuring that we're in a single device setting
    assert isinstance(
        #tree_map(lambda x: x.sharding, jax.tree_leaves(state.params))[0],
        jax.tree_util.tree_map(lambda x: x.sharding, jax.tree_util.tree_leaves(state.params))[0],
        jax.sharding.SingleDeviceSharding,
    )
    
    if verbose: 
        print('Restoring checkpoint at step=', step)
    state = checkpoints.restore_checkpoint(str(workdir), state, step=step)
    return state


class CustomJSONEncoder(json.JSONEncoder):
    def default(self, obj):
        # Custom serialization for JAX numpy arrays
        if isinstance(obj, jnp.ndarray):
            return obj.tolist()  # Convert JAX numpy array to a list
        # Let the base class default method raise the TypeError
        return json.JSONEncoder.default(self, obj)


def save_config(config, workdir, name=None, kind='pkl'):
    workdir = _abs_path(workdir)
    # Create the workdir if it doesn't exist.
    if not os.path.isdir(workdir):
        os.makedirs(workdir)

    # Set default name if not provided
    if name is None:
        name = "config"

    if kind=='pkl':
        config_path = os.path.join(workdir, name + ".pkl")
    elif kind=='json':
        config_path = os.path.join(workdir, name + ".json")

    with open(config_path, "wb") as config_file:
        if kind=='pkl':
            pickle.dump(config, config_file)
        elif kind=='json':
            json.dump(config.to_dict(), config_file, cls=CustomJSONEncoder, indent=4)


def print_num_params(params, verbose=True):
    def count_params(params):
        leaves = jax.tree_util.tree_leaves(params)
        return sum(np.prod(x.shape) for x in leaves)

    total = count_params(params['params'])
    if verbose:
        print(f"Total trainable parameters: {total:,}", flush=True)
    return total


def print_param_shapes(params):
    def get_shape(x):
        return x.shape if hasattr(x, "shape") else str(type(x))

    shapes_tree = jax.tree_util.tree_map(get_shape, params['params'])
    print()
    pprint.pprint(shapes_tree)
    print()


def get_git_commit_hash() -> str:
    # Runs `git rev-parse HEAD`, strips trailing newline, decodes to str
    return subprocess.check_output(
        ['git', 'rev-parse', 'HEAD'],
        stderr=subprocess.DEVNULL
    ).strip().decode('ascii')


PathT = Tuple[str, ...]


def _is_array(x: Any) -> bool:
    return isinstance(x, (np.ndarray, jnp.ndarray))


def _summarize_array(x: Any) -> str:
    try:
        shape = tuple(x.shape)  # type: ignore[attr-defined]
        dtype = getattr(x, "dtype", None)
        lib = "jnp" if isinstance(x, jnp.ndarray) else "np"
        return f"{lib}.ndarray(shape={shape}, dtype={dtype})"
    except Exception:
        return f"array(type={type(x).__name__})"


def _summarize_callable(x: Any) -> str:
    mod = getattr(x, "__module__", "")
    name = getattr(x, "__name__", type(x).__name__)
    return f"{mod}.{name}" if mod else name


def _sanitize(
    obj: Any,
    path: PathT = (),
    *,
    redact_paths: Iterable[PathT] = (),
) -> Any:
    """Convert config values to JSON/pprint-friendly forms.

    - Redacts values at exact `redact_paths`.
    - Summarizes ndarrays.
    - Repr for callables/types.
    """
    if path in set(redact_paths):
        return "***REDACTED***"

    # ml_collections.ConfigDict behaves like a mapping
    if isinstance(obj, ml_collections.ConfigDict):
        return {k: _sanitize(v, path + (str(k),), redact_paths=redact_paths) for k, v in obj.items()}

    if isinstance(obj, Mapping):
        return {str(k): _sanitize(v, path + (str(k),), redact_paths=redact_paths) for k, v in obj.items()}

    if isinstance(obj, (list, tuple)):
        return [_sanitize(v, path + (str(i),), redact_paths=redact_paths) for i, v in enumerate(obj)]

    if _is_array(obj):
        return _summarize_array(obj)

    if callable(obj) or isinstance(obj, type):  # functions, classes
        return _summarize_callable(obj)

    # JAX scalar wrappers
    if hasattr(obj, "item") and not isinstance(obj, (str, bytes)):
        try:
            return obj.item()
        except Exception:
            pass

    return obj


def _stable_json_hash(data: Any) -> str:
    """Create a stable SHA1 hash for the sanitized config (for reproducibility logs)."""
    payload = json.dumps(data, sort_keys=True, separators=(",", ":"))
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()


def log_config(
    config: ml_collections.ConfigDict,
    logger: Any,
    *,
    title: str = "Config",
    redact_paths: Iterable[PathT] = (),
    include_hash: bool = True,
) -> None:
    """Pretty-print the config to `logger.info`.

    Parameters
    ----------
    config : ml_collections.ConfigDict
        The configuration to log.
    logger : Any
        Object exposing `info(str)`.
    title : str
        Heading for the log block.
    redact_paths : Iterable[tuple[str,...]]
        Exact key-paths to redact, e.g. `[("wandb", "api_key")]`.
    include_hash : bool
        If True, logs a stable SHA1 of the sanitized config.
    """
    sanitized = _sanitize(config, redact_paths=tuple(redact_paths))
    text = pprint.pformat(sanitized, width=100, sort_dicts=False, compact=False)

    header = title
    if include_hash:
        header = f"{title} (sha1={_stable_json_hash(sanitized)})"

    logger.info(header + "\n" + text)

