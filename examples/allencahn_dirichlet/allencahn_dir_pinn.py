from functools import partial
import numpy as np
import jax.numpy as jnp
from jax import lax, jit, grad, vmap
from flax.traverse_util import flatten_dict

from src.utils import ntk_fn
from src.Evaluator import BaseEvaluator
from src.Forward import ForwardIVP


class AllenCahnDir(ForwardIVP):
    def __init__(self, config, u0, t_star, x_star):
        super().__init__(config)

        self.u0 = u0
        self.t_star = t_star
        self.x_star = x_star

        self.t0 = t_star[0]
        self.t1 = t_star[-1]

        self.x0   = x_star[0]
        self.x1   = x_star[-1]

        # Predictions over a grid
        self.u_pred_fn = vmap(vmap(self.u_net, (None, None, 0)), (None, 0, None))
        self.r_pred_fn = vmap(vmap(self.r_net, (None, None, 0)), (None, 0, None))

    def u_net(self, params, t, x):
        z = jnp.stack([t, x])
        _, u = self.state.apply_fn(params, z)
        u = u[0]  # flatten (u is likely [1]-shaped)

        if self.config.str_bnds:
            # Hard boundary condition enforcement using multiplicative envelope
            # (1 - exp(a(x+1)))*(1 - exp(b(1-x))) vanishes at x = -1 and x = 1
            alpha_a = 45.0
            alpha_b = 45.0

            envelope = (1.0 - jnp.exp(-alpha_a * (x - self.x0))) * (1.0 - jnp.exp(-alpha_b * (self.x1 - x)))
            return u * envelope
        else: 
            return u

    def r_net(self, params, t, x):
        u = self.u_net(params, t, x)
        u_t = grad(self.u_net, argnums=1)(params, t, x)
        u_xx = grad(grad(self.u_net, argnums=2), argnums=2)(params, t, x)
        return u_t + 5 * u**3 - 5 * u - 0.001 * u_xx  # NOTE epsilon is different here

    @partial(jit, static_argnums=(0,))
    def res_and_w(self, params, batch):
        "Compute residuals and weights for causal training"
        # Sort time coordinates
        t_sorted = batch[:, 0].sort()
        r_pred = vmap(self.r_net, (None, 0, 0))(params, t_sorted, batch[:, 1])
        # Split residuals into chunks
        r_pred = r_pred.reshape(self.num_chunks, -1)
        l = jnp.mean(r_pred**2, axis=1)
        w = lax.stop_gradient(jnp.exp(-self.tol * (self.M @ l)))
        return l, w

    @partial(jit, static_argnums=(0,))
    def skip_reg(self, params):
        """
        Scale-invariant L2 regularization on parameters named 'alpha' or 'beta'.
        Normalized by total number of elements to make it N invariant.
        """
        flat = flatten_dict(params, sep='.')
        alpha_terms = []
        beta_terms = []

        for key, val in flat.items():
            name = key.split('.')[-1]
            if 'alpha' in name:
                alpha_terms.append(jnp.mean(jnp.square(val)))  # mean
            elif 'beta' in name:
                beta_terms.append(jnp.mean(jnp.square(val)))

        # Safe handling if no matches are found
        alpha_reg = jnp.mean(jnp.stack(alpha_terms)) if alpha_terms else 0.0
        beta_reg  = jnp.mean(jnp.stack(beta_terms))  if beta_terms else 0.0

        return {'alpha': alpha_reg, 'beta': beta_reg}

    @partial(jit, static_argnums=(0,))
    def losses(self, params, batch):
        # Initial condition loss
        u_pred   = vmap(self.u_net, (None, None, 0))(params, self.t0, self.x_star)
        ics_loss = jnp.mean((self.u0 - u_pred) ** 2)

        # Residual loss
        if self.config.weighting.use_causal == True:
            l, w = self.res_and_w(params, batch)
            res_loss = jnp.mean(l * w)
        else:
            r_pred = vmap(self.r_net, (None, 0, 0))(params, batch[:, 0], batch[:, 1])
            res_loss = jnp.mean((r_pred) ** 2)

        loss_dict = {"ics": ics_loss, "res": res_loss}

        if "HyResNet" in self.config.arch.arch_name:
            if self.config.loss.include_skip_reg:
                reg_losses = self.skip_reg(params)
                if 'alpha' in reg_losses.keys():
                    loss_dict["alpha_rglr"] = reg_losses['alpha']
                if 'beta' in reg_losses.keys():
                    loss_dict["beta_rglr"]  = reg_losses['beta']

        return loss_dict

    @partial(jit, static_argnums=(0,))
    def compute_diag_ntk(self, params, batch):
        ics_ntk = vmap(ntk_fn, (None, None, None, 0))(
            self.u_net, params, self.t0, self.x_star
        )

        # Consider the effect of causal weights
        if self.config.weighting.use_causal:
            # sort the time step for causal loss
            batch = jnp.array([batch[:, 0].sort(), batch[:, 1]]).T
            res_ntk = vmap(ntk_fn, (None, None, 0, 0))(
                self.r_net, params, batch[:, 0], batch[:, 1]
            )
            res_ntk = res_ntk.reshape(self.num_chunks, -1)  # shape: (num_chunks, -1)
            res_ntk = jnp.mean(
                res_ntk, axis=1
            )  # average convergence rate over each chunk
            _, casual_weights = self.res_and_w(params, batch)
            res_ntk = res_ntk * casual_weights  # multiply by causal weights
        else:
            res_ntk = vmap(ntk_fn, (None, None, 0, 0))(
                self.r_net, params, batch[:, 0], batch[:, 1]
            )

        ntk_dict = {"ics": ics_ntk, "res": res_ntk}

        return ntk_dict

    @partial(jit, static_argnums=(0,))
    def compute_l2_error(self, params, u_test):
        u_pred = self.u_pred_fn(params, self.t_star, self.x_star)
        error = jnp.linalg.norm(u_pred - u_test) / jnp.linalg.norm(u_test)
        return error

    @partial(jit, static_argnums=(0,))
    def compute_bnd_errors(self, params):
        # Predict solution at the boundaries (over time)
        u_x0_pred = vmap(self.u_net, (None, 0, None))(params, self.t_star, self.x0) # t_star:  (601,) x0:  ()
        u_x1_pred = vmap(self.u_net, (None, 0, None))(params, self.t_star, self.x1)

        # Error between true boundary data and predictions
        error_x0  = jnp.linalg.norm(u_x0_pred)
        error_x1  = jnp.linalg.norm(u_x1_pred)

        errors_dict = {
            "bnd_x0": error_x0,
            "bnd_x1": error_x1
        }
        return errors_dict



def _resolve_sigma_lambda_from_leaf(key: str, val: jnp.ndarray):
    """
    Given a param leaf name and array, try to infer how it was stored and
    return (sigma, lambda) arrays for logging. If unrecognized, return None.
    """
    # skip if not a numeric JAX/NumPy array
    if not isinstance(val, (jnp.ndarray, np.ndarray)):
        return None

    k = key.lower()
    v = jnp.asarray(val)

    if 'scales' in k:
        # Heuristic: infer from neighboring config names in key
        if 'log_sigma' in k:
            sigma = jnp.exp(v)
            lam   = jnp.exp(-2.0 * v)
            return sigma, lam

        elif 'precision' in k or 'lambda' in k:
            lam   = v
            sigma = 1.0 / jnp.sqrt(jnp.maximum(lam, 1e-12))
            return sigma, lam

        elif 'sigma' in k:
            sigma = v
            lam   = 1.0 / jnp.maximum(sigma * sigma, 1e-12)
            return sigma, lam

        else:
            # If you keep a clean naming convention for scale_kind in the key
            # you can parse it here. Otherwise return None to skip.
            return None
    elif 'sigma' in k and 'log' in k:
        sigma = jnp.exp(v)
        lam   = jnp.exp(-2.0 * v)
        return sigma, lam

    elif 'sigma' in k:
        sigma = v
        lam   = 1.0 / jnp.maximum(sigma * sigma, 1e-12)
        return sigma, lam

    elif 'lambda' in k:
        lam   = v
        sigma = 1.0 / jnp.sqrt(jnp.maximum(lam, 1e-12))
        return sigma, lam

    else:
        return None


class AllenCahnDirEvaluator(BaseEvaluator):
    def __init__(self, config, model):
        super().__init__(config, model)

    def log_errors(self, params, u_ref):
        l2_error = self.model.compute_l2_error(params, u_ref)
        self.log_dict["l2_error"] = float(l2_error)

    def log_bnd_errors(self, params):
        bnd_errors_dict = self.model.compute_bnd_errors(params)
        for key, values in bnd_errors_dict.items():
            self.log_dict[key + "_error"] = float(values)

    def log_preds(self, params):
        u_pred = self.model.u_pred_fn(params, self.model.t_star, self.model.x_star)
        self.log_dict["u_pred"] = u_pred.tolist()

    def log_sigma_stats(self, params, prev_state=None):
        flat = flatten_dict(params["params"], sep='.')
        for key, val in flat.items():
            resolved = _resolve_sigma_lambda_from_leaf(key, val)
            if resolved is None:
                continue
            sigma, lam = resolved   # both are arrays with same shape

            def push_stats(prefix, arr):
                arr = jnp.ravel(arr)
                self.log_dict[f"{prefix}.mean"] = float(jnp.mean(arr))
                self.log_dict[f"{prefix}.std"]  = float(jnp.std(arr))
                self.log_dict[f"{prefix}.cv"]   = float(jnp.std(arr) / (jnp.mean(arr)+1e-8))
                self.log_dict[f"{prefix}.min"]  = float(jnp.min(arr))
                self.log_dict[f"{prefix}.max"]  = float(jnp.max(arr))
                q25,q50,q75 = jnp.quantile(arr, jnp.array([0.25,0.5,0.75]))
                self.log_dict[f"{prefix}.q25"]  = float(q25)
                self.log_dict[f"{prefix}.median"]= float(q50)
                self.log_dict[f"{prefix}.q75"]  = float(q75)

            push_stats(f"{key}.sigma", sigma)
            push_stats(f"{key}.lambda", lam)

            # Optional: per-center anisotropy score (variance across dims)
            if sigma.ndim == 2:
                # mean variance across dims per center
                aniso = jnp.mean(jnp.var(sigma, axis=-1))
                self.log_dict[f"{key}.sigma.anisotropy_var_per_center_mean"] = float(aniso)

            # Optional delta over previous step (same path)
            if prev_state is not None:
                prev = flatten_dict(prev_state.params["params"], sep='.').get(key, None)
                if prev is not None:
                    prev_res = _resolve_sigma_lambda_from_leaf(key, prev)
                    if prev_res is not None:
                        prev_sigma, prev_lam = prev_res
                        d_sig = jnp.mean(jnp.abs(jnp.ravel(sigma) - jnp.ravel(prev_sigma)))
                        d_lam = jnp.mean(jnp.abs(jnp.ravel(lam)   - jnp.ravel(prev_lam)))
                        self.log_dict[f"{key}.sigma.delta_mean"] = float(d_sig)
                        self.log_dict[f"{key}.lambda.delta_mean"]= float(d_lam)

    def __call__(self, state, batch, u_ref):
        self.log_dict = super().__call__(state, batch)

        if self.config.weighting.use_causal:
            _, causal_weight = self.model.res_and_w(state.params, batch)
            self.log_dict["cas_weight"] = float(causal_weight.min())

        if self.config.logging.log_errors:
            self.log_errors(state.params, u_ref)

        if self.config.logging.log_bnd_errors:
            self.log_bnd_errors(state.params)

        if self.config.logging.log_preds:
            self.log_preds(state.params)

        if self.config.logging.log_nonlinearities:
            # Flatten to a dict whose keys are tuples of the path segments
            flat: dict[tuple,str, Any] = flatten_dict(state.params["params"], sep='.')

            # Collect all matching leaves
            for key, val in flat.items():
                if 'alpha' in key or 'beta' in key:
                    pval = float(val[0])
                    self.log_dict[key] = pval

        if getattr(self.config.logging, "log_sigma_stats", False):
            self.log_sigma_stats(state.params)

        return self.log_dict
