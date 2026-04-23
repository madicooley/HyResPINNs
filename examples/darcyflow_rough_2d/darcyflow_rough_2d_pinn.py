from functools import partial
import jax.numpy as jnp
from jax import jit, grad, vmap
from flax.traverse_util import flatten_dict

from src.Evaluator import BaseEvaluator
from src.Forward import ForwardIVP


class DarcyFlowRough2D(ForwardIVP):
    def __init__(self, config, xy_star):
        x_init = None # jnp.ones((8, config.input_dim))
        super().__init__(config, x_init=x_init)

        self.x_star = xy_star[:, 0]
        self.y_star = xy_star[:, 1]

    def u_net(self, params, x, y):
        z = jnp.stack([x, y])
        _, u = self.state.apply_fn(params, z)
        # return u[0]
        return jnp.squeeze(jnp.asarray(u))  # -> shape () scalar


    def r_net(self, params, x, y, mu):
        """Computes -∇⋅(μ ∇u)"""
        mu_x, mu_y = mu[0], mu[1]

        # ∂u/∂x and ∂u/∂y
        u_x = grad(self.u_net, argnums=1)(params, x, y)
        u_y = grad(self.u_net, argnums=2)(params, x, y)

        # Fluxes
        flux_x = -mu_x * u_x
        flux_y = -mu_y * u_y

        # ∂(mu ∂u/∂x)/∂x and ∂(mu ∂u/∂y)/∂y
        def flux_x_fun(x_): return -mu_x * grad(self.u_net, argnums=1)(params, x_, y)
        def flux_y_fun(y_): return -mu_y * grad(self.u_net, argnums=2)(params, x, y_)

        flux_xx = -grad(flux_x_fun)(x)
        flux_yy = -grad(flux_y_fun)(y)

        return flux_xx + flux_yy

    def flux_net(self, params, x, y, mu):
        """Returns (flux_x, flux_y) = (-μ₁ ∂u/∂x, -μ₂ ∂u/∂y)"""
        mu_x, mu_y = mu[0], mu[1]
        u_x = grad(self.u_net, argnums=1)(params, x, y)
        u_y = grad(self.u_net, argnums=2)(params, x, y)
        return jnp.stack([-mu_x * u_x,
                          -mu_y * u_y])  # [N x 2]

    @partial(jit, static_argnums=(0,))
    def skip_reg(self, params):
        """
        Compute L2 regularization on all parameters named 'alpha' or 'beta'
        anywhere in the params pytree.
        """
        def l2_norm(x):
            return jnp.sum(x**2)

        flat = flatten_dict(params, sep=".")
        alpha_reg = sum(l2_norm(val) for k, val in flat.items() if "alpha" in k)
        beta_reg  = sum(l2_norm(val) for k, val in flat.items() if "beta" in k)

        return {"alpha": alpha_reg, "beta": beta_reg}

    @partial(jit, static_argnums=(0,))
    def neumann_reg_pin(self, params):
        """ Uniqueness penalty by pinning the solution at a reference point.
        When you add:
            $L_\text{unq}^{\text{pin}} = (u(x_0) - 0)^2,$

        you are not _discovering_ that the true solution satisfies u(x0)=0u(x_0)=0.
        You are choosing a reference point to break the degeneracy.
        - If the “true” PDE solution would be $u^*(x)$, then your PINN will instead learn $u^*(x) - u^*(x_0)$.
        - This shifted solution is still perfectly valid, because adding a constant doesn’t change the Neumann PDE or the flux boundary conditions.
        So, it’s not a physical condition — it’s a gauge fixing (anchoring the solution).
        """

        # Choose a fixed reference point (e.g., origin or one of your collocation pts)
        x0  = jnp.array([1.0, 0.0])  # adjust if needed
        # mu0 = jnp.array([0.0])       # if you use mu as input

        # Forward pass
        u0 = self.u_net(params, x0[0], x0[1])

        # Penalize deviation from 0
        unq_loss = jnp.mean(u0**2)

        return {"unq": unq_loss}


    @partial(jit, static_argnums=(0,))
    def neumann_reg_zero(self, params, xy_col):
        """
        Uniqueness penalty by enforcing zero-mean condition across domain.
        """
        # Predict u at collocation points
        u_pred = vmap(self.u_net, in_axes=(None, 0, 0))(params, xy_col[:, 0], xy_col[:, 1])
        # Penalize squared mean
        mean_val = jnp.mean(u_pred)
        unq_loss = mean_val**2

        return {"unq": unq_loss}


    def losses(self, params, xy_col, mus_col, xy_bnd, mus_bnd, nrmls_bnd, g_neumann):
        # Residual loss over domain
        r_vals   = vmap(self.r_net, in_axes=(None, 0, 0, 0))(params, xy_col[:, 0], xy_col[:, 1], mus_col)
        res_loss = jnp.mean((r_vals) ** 2)

        # Flux on boundary (dot product with normal)
        flux_vals  = -vmap(self.flux_net, in_axes=(None, 0, 0, 0))(params, xy_bnd[:, 0], xy_bnd[:, 1], mus_bnd)
        flux_dot_n = jnp.sum(flux_vals * nrmls_bnd, axis=1)
        bnd_loss   = jnp.mean((flux_dot_n - g_neumann) ** 2)

        loss_dict = {"res": res_loss, "bnd": bnd_loss}

        if self.config.loss.neumann_uniqueness=="pin":
            loss_dict["unq"] = self.neumann_reg_pin(params)["unq"]
        elif self.config.loss.neumann_uniqueness=="zero":
            loss_dict["unq"] = self.neumann_reg_zero(params, xy_col)["unq"]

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
        return None

    @partial(jit, static_argnums=(0,))
    def compute_l2_error(self, params, u_test):
        u_pred = vmap(self.u_net, in_axes=(None, 0, 0))(params, self.x_star, self.y_star)
        error  = jnp.linalg.norm(u_pred - u_test) / jnp.linalg.norm(u_test)
        return error

    @partial(jit, static_argnums=(0,))
    def compute_flux_l2_error(self, params, mus_ref, flux_ref):
        flux_preds = vmap(self.flux_net, in_axes=(None, 0, 0, 0))(params, self.x_star, self.y_star, mus_ref) # [N x 2]
        flux_x_pred = flux_preds[:,0]
        flux_y_pred = flux_preds[:,1]

        flux_x_ref = flux_ref[:,0]
        flux_y_ref = flux_ref[:,1]

        error_x = jnp.linalg.norm(flux_x_pred - flux_x_ref) / jnp.linalg.norm(flux_x_ref)
        error_y = jnp.linalg.norm(flux_y_pred - flux_y_ref) # NOTE doing this since flux_y is zero
        return error_x, error_y


class DarcyFlowRough2DEvaluator(BaseEvaluator):
    def __init__(self, config, model):
        super().__init__(config, model)

    def log_flux_errors(self, params, mus_ref, flux_ref):
        l2_error_x, l2_error_y = self.model.compute_flux_l2_error(params, mus_ref, flux_ref)
        self.log_dict["flux_x_l2_error"] = float(l2_error_x)
        self.log_dict["flux_y_l2_error"] = float(l2_error_y)

    def log_errors(self, params, u_ref):
        l2_error = self.model.compute_l2_error(params, u_ref)
        self.log_dict["l2_error"] = float(l2_error)

    def log_preds(self, params):
        u_pred = self.model.u_pred_fn(params, self.model.x_star, self.model.y_star)
        self.log_dict["u_pred"] = u_pred.tolist()

    def __call__(self,
                 state, batch, mus_col,
                 xy_bnd, mus_bnd, normals_bnd, g_neumann,
                 u_ref, mus_ref, flux_ref):

        self.log_dict = super().__call__(state, batch, mus_col, xy_bnd, mus_bnd, normals_bnd, g_neumann)

        if self.config.logging.log_errors:
            self.log_errors(state.params, u_ref)
            self.log_flux_errors(state.params, mus_ref, flux_ref)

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

                if 'sigma' in key:
                    self.log_dict[key+'_min']  = float(jnp.min(val))
                    self.log_dict[key+'_max']  = float(jnp.max(val))
                    self.log_dict[key+'_mean'] = float(jnp.mean(val))
                    #print('sigmas: ', val)

                #if 'center' in key:
                    #print('centers: ', val)

        return self.log_dict
