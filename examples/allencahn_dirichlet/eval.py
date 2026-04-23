import os
from pathlib import Path
import ml_collections
import jax.numpy as jnp
import matplotlib.pyplot as plt


from allencahn_dir_pinn import AllenCahnDir
from utils import get_dataset
from src.utils import restore_checkpoint


def evaluate(config: ml_collections.ConfigDict, workdir: str):
    u_ref, t_star, x_star = get_dataset()
    u0 = u_ref[0, :]

    if config.use_pi_init:
        config.arch.pi_init = jnp.zeros((config.arch.fourier_emb.embed_dim, config.arch.out_dim))

    # Restore model
    model = AllenCahnDir(config, u0, t_star, x_star)
    ckpt_path = Path(workdir).expanduser().resolve() / config.wandb.name / "ckpt"
    print(ckpt_path)

    model.state = restore_checkpoint(model.state, str(ckpt_path))
    params = model.state.params

    # Compute L2 error
    l2_error = model.compute_l2_error(params, u_ref)
    print("L2 error: {:.3e}".format(l2_error))

    u_pred = model.u_pred_fn(params, model.t_star, model.x_star)
    TT, XX = jnp.meshgrid(t_star, x_star, indexing="ij")

    # plot
    fig = plt.figure(figsize=(18, 5))
    plt.subplot(1, 3, 1)
    plt.pcolor(TT, XX, u_ref, cmap="jet")
    plt.colorbar()
    plt.xlabel("t")
    plt.ylabel("x")
    plt.title("Reference")
    plt.tight_layout()

    plt.subplot(1, 3, 2)
    plt.pcolor(TT, XX, u_pred, cmap="jet")
    plt.colorbar()
    plt.xlabel("t")
    plt.ylabel("x")
    plt.title("Predicted")
    plt.tight_layout()

    plt.subplot(1, 3, 3)
    plt.pcolor(TT, XX, jnp.abs(u_ref - u_pred), cmap="jet")
    plt.colorbar()
    plt.xlabel("t")
    plt.ylabel("x")
    plt.title("Absolute error")
    plt.tight_layout()

    # Save the figure
    save_dir = Path(workdir).expanduser().resolve() / "figures" / config.wandb.name
    save_dir.mkdir(parents=True, exist_ok=True)

    fig_path = save_dir / "ac.pdf"
    fig.savefig(fig_path, bbox_inches="tight", dpi=300)
