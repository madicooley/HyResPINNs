import numpy as np
import os
from pathlib import Path


_DATA_DIR = Path(__file__).resolve().parent / "data"


def _default_dataset_path(Nval):
    return _DATA_DIR / f"df_neumann_{Nval}.npz"

def get_dataset(Nval='n1', path=None):
    if path is None:
        path = _default_dataset_path(Nval)

    data   = np.load(os.fspath(path))

    Xntest      = data['Xntest']
    musTest     = data['musTest']
    utest       = data['utest']
    flux_x      = data['flux_x'].reshape(-1,1)
    flux_y      = data['flux_y'].reshape(-1,1)
    XbndTrain   = data['XbndTrain']
    XbndNrmls   = data['XbndNrmls']
    musBnd      = data['musBnd']
    g_neumann   = data['g_neumann']
    XcolTrain   = data['XcolTrain']
    musCol      = data['musCol']

    flux = np.hstack([flux_x, flux_y])

    return Xntest, musTest, utest, flux, XbndTrain, XbndNrmls, musBnd, g_neumann, XcolTrain, musCol


def get_collocation_dataset(Nval='n1', path=None):
    if path is None:
        path = _default_dataset_path(Nval)

    data   = np.load(os.fspath(path))

    # Xntest      = data['Xntest']
    # musTest     = data['musTest']
    # utest       = data['utest']
    # flux_x      = data['flux_x'].reshape(-1,1)
    # flux_y      = data['flux_y'].reshape(-1,1)
    # XbndTrain   = data['XbndTrain']
    # XbndNrmls   = data['XbndNrmls']
    # musBnd      = data['musBnd']
    # g_neumann   = data['g_neumann']
    XcolTrain   = data['XcolTrain']
    musCol      = data['musCol']

    # flux = np.hstack([flux_x, flux_y])

    return XcolTrain, musCol
