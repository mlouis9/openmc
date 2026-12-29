"""Coarse cells of the linear-noise model (patch 0106): tag x energy band x radial class.

The bank's signed weight summed over these cells, with the field amplitudes, is the state
of the coarse linear model of the iteration (gates/lnm.py)."""
import numpy as np

import os

if os.environ.get('RMC_CELLS', 'coarse') == 'fine':
    # resolves the U-238 resonances at 6.67, 20.9, 36.7 and 66 eV and the fuel rim
    E_EDGES = np.array([1e-5, 0.1, 0.3, 0.625, 1.0, 4.0, 6.0, 7.5, 19.0, 23.0, 34.0, 39.0, 60.0, 72.0, 100.0,
                        1e3, 1e4, 1e5, 1e6, 2e7])
    R_EDGES = np.array([0.0, 0.2, 0.3, 0.37, 0.4096, 0.5, 0.6, 0.8, 1.1, 1.5, 10.0])
elif os.environ.get('RMC_CELLS') == 'bands':
    # round 25 (balance.py): 24 uniform lethargy bands with the coarse edges, fuel and moderator (--balance-bins 24)
    E_EDGES = np.unique(np.r_[np.geomspace(1e-5, 2e7, 25), [1e-5, 0.625, 4.0, 100.0, 1e4, 1e6, 2e7]])
    E_EDGES = E_EDGES[np.r_[True, np.diff(np.log(E_EDGES)) > 1e-6]]
    R_EDGES = np.array([0.0, 0.4096, 10.0])
else:
    E_EDGES = np.array([1e-5, 0.625, 4.0, 100.0, 1e4, 1e6, 2e7])
    R_EDGES = np.array([0.0, 0.25, 0.35, 0.4096, 0.6, 1.0, 1.5, 10.0])
NE, NR = len(E_EDGES) - 1, len(R_EDGES) - 1
NC = 2 * NE * NR


def index(r, E, tag):
    """Cell of each site: ((tag * NE) + energy band) * NR + radial class."""
    r = np.asarray(r)
    import row as rowmod
    x = r[:, 0] - rowmod.pins(r) * rowmod.P if rowmod.on() else r[:, 0]   # the row: local x
    rad = np.hypot(x, r[:, 1])
    ir = np.clip(np.searchsorted(R_EDGES, rad, side='right') - 1, 0, NR - 1)
    ie = np.clip(np.searchsorted(E_EDGES, np.asarray(E), side='right') - 1, 0, NE - 1)
    t = (np.asarray(tag) == 1).astype(np.int64)
    return (t * NE + ie) * NR + ir


def sums(pop):
    """Signed weight, absolute weight and count per cell of a population dict."""
    if pop is None or len(pop.get('w', ())) == 0:
        return np.zeros((3, NC))
    c = index(pop['r'], pop['E'], pop['tag'])
    w = np.asarray(pop['w'], float)
    return np.stack([np.bincount(c, w, NC), np.bincount(c, np.abs(w), NC),
                     np.bincount(c, minlength=NC).astype(float)])


def label(c):
    t, rem = divmod(int(c), NE * NR)
    e, rr = divmod(rem, NR)
    return f"{'sf'[t]} E{e} R{rr}"
