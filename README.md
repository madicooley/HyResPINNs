# HyResPINNs

JAX/Flax code for the paper:

> **HyResPINNs: A Hybrid Residual Physics-Informed Neural Network Architecture Designed to Balance Expressiveness and Trainability**
> Madison Cooley, Mike Kirby, Shandian Zhe, Varun Shankar
> *Transactions on Machine Learning Research (TMLR)*, December 2025. [[OpenReview]](https://openreview.net/forum?id=et9WkjkqAw)

HyResPINNs are physics-informed neural networks built from residual blocks that combine a radial basis function network (RBFNN) with a standard deep network (DNN). 

## Installation

The code was developed with Python 3.9 and JAX 0.4.30.

```bash
git clone https://github.com/madicooley/HyResPINNs.git
cd HyResPINNs

conda create -n hyrespinns python=3.9
conda activate hyrespinns

pip install "jax[cuda12]==0.4.30"   # NVIDIA GPU; for CPU only: pip install "jax==0.4.30"
pip install flax==0.8.5 optax==0.2.4 orbax-checkpoint==0.6.4 \
    ml-collections==0.1.1 absl-py==2.2.0 numpy==1.26.4 scipy==1.13.1 \
    scikit-learn==1.6.1 matplotlib==3.9.4 tabulate==0.9.0
```

A GPU is strongly recommended for the full training runs. The device in use is printed at startup.

## Training

Run each example from its own directory. Reference solutions and initial RBF centers are included in its `data/` folder.

```bash
cd examples/allencahn_dirichlet
python main.py
```

Settings live in `configs/modhyres_configs.py` and can be overridden on the command line:

```bash
python main.py --workdir=./results \
    --config.wandb.name=my_run \
    --config.seed=0 \
    --config.training.max_steps=50000
```

| Path | Contents |
|---|---|
| `logs/` | Text logs |
| `trnstats/trnstats.jsonl` | Losses, errors, and gate values, one JSON object per logged step |
| `ckpt/` | Model checkpoints |
| `config/` | Saved configuration |



## Main configuration options

| Option | Meaning |
|---|---|
| `arch.num_blocks` | Number of hybrid residual blocks |
| `arch.num_layers`, `arch.hidden_dim` | Depth and width of the DNN in each block |
| `arch.Nc` | Number of RBF centers per block. Needs a matching `data/centers_<Nc>.npy`: 8–256 in powers of two for Allen–Cahn, 32 for Darcy |
| `arch.alpha_init`, `arch.beta_init` | Initial gate values, before the sigmoid |
| `arch.learn_alphas` | Train α, or keep it fixed |
| `weighting.scheme` | Loss weighting: `grad_norm`, `ntk`, or `None` (Darcy supports only `None` and `grad_norm`) |
| `weighting.use_causal` | Causal training for time-dependent problems |
| `training.collocation_size` | Darcy only: `n1`, `n2`, `n3`, or `n4` (72, 560, 4,252, or 30,760 collocation points) |

## Repository structure

```
src/
  ModHyResNet.py         HyResPINN architecture and hybrid residual block
  Bottlenecks.py         RBFNN and DNN branches, gated residual connection
  utils_modhyresnet.py   K-means initialization of centers and RBF widths
  Embedding.py           Periodic and Fourier feature embeddings
  BasePINN.py            Loss, training step, and loss weighting
  Forward.py             Base classes for forward problems
  TrainState.py          Model, optimizer, and train state setup
  Samplers.py            Collocation point samplers
  Evaluator.py, Logger.py, utils.py
examples/<problem>/
  main.py                Entry point
  train.py, eval.py      Training and evaluation
  *_pinn.py              PDE residual, losses, and error metrics
  configs/               Hyperparameters
  data/                  Reference solution and initial RBF centers
```

## Citation

```bibtex
@article{cooley2025hyrespinns,
  title   = {HyResPINNs: A Hybrid Residual Physics-Informed Neural Network Architecture Designed to Balance Expressiveness and Trainability},
  author  = {Cooley, Madison and Kirby, Mike and Zhe, Shandian and Shankar, Varun},
  journal = {Transactions on Machine Learning Research},
  year    = {2025},
  url     = {https://openreview.net/forum?id=et9WkjkqAw}
}
```

## License

Released under the [MIT License](LICENSE).
