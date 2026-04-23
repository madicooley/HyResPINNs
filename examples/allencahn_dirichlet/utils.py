import scipy.io
import os
from pathlib import Path


_DATA_PATH = Path(__file__).resolve().parent / "data" / "allen_cahn_dir.mat"

def get_dataset(path=None):
    if path is None:
        path = _DATA_PATH

    data   = scipy.io.loadmat(os.fspath(path))
    # u_ref  = data["usol"]
    # t_star = data["t"].flatten()
    # x_star = data["x"].flatten()

    u_ref  = data['output'][0]
    t_star = data['tspan'].flatten()
    x_star = data['x'].flatten()

    return u_ref, t_star, x_star
