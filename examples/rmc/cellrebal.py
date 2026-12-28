"""Coarse rebalance of the bank's signed weight to a fixed target, in the single pin cell (round 24).

Before the comb, every coarse cell's signed weight S_c is moved to a target t_c by scaling the cell's
positive weights by 1 + alpha_c and its negative ones by 1 - alpha_c, alpha_c = (t_c - S_c) / A_c with A_c the
cell's absolute weight (clipped to |alpha| <= 0.9, so no weight changes sign); this is row.rebalance with the
cells of cells.py instead of the pins and an external target instead of the pins' mean.

The target is the mean of the 'scaled' cell sums (the population at this point of the generation) over the
active generations of independent replicas of the same configuration (gates/cell_table.py). The rebalance then
removes the noise that reaches the response through the bank's coarse content, the iteration's slow scattering
modes; the target's own error is a bias of the order of its standard error times the coarse content's effect on
the response, which the round's analysis reports.

    RMC_CELL_REBAL=TABLE.npz     the table (keys target84, target12, ...)
    RMC_CELL_REBAL_MODE=cells    cells (the 84 cells of cells.py) or tagE (tag x energy band, 12 cells)
    RMC_CELL_REBAL_START=0       first generation rebalanced
"""
import os

import numpy as np

import cells

PATH = os.environ.get('RMC_CELL_REBAL', '')
MODE = os.environ.get('RMC_CELL_REBAL_MODE', 'cells')
START = int(os.environ.get('RMC_CELL_REBAL_START', '0'))
_T = None


def on():
    return bool(PATH)


def _target():
    global _T
    if _T is None:
        z = np.load(PATH)
        if int(z['NC']) != cells.NC or not np.allclose(z['E_EDGES'], cells.E_EDGES) \
                or not np.allclose(z['R_EDGES'], cells.R_EDGES):
            raise ValueError(f'cell table {PATH} does not match cells.py (RMC_CELLS)')
        if MODE == 'cells':
            _T = np.asarray(z['target84'], float)
        elif MODE == 'tagE':
            _T = np.asarray(z['target12'], float)
        else:
            raise ValueError(f'RMC_CELL_REBAL_MODE {MODE}: cells or tagE')
    return _T


def group(c):
    """Rebalance group of each cell index: the cell itself, or its (tag, energy band)."""
    return np.asarray(c) if MODE == 'cells' else np.asarray(c) // cells.NR


def apply(pop, n):
    """Rebalance the population's per-group signed weight to the target. Returns (population, diagnostics)."""
    if not on() or n < START or len(pop.get('w', ())) == 0:
        return pop, None
    t = _target()
    G = len(t)
    g = group(cells.index(pop['r'], pop['E'], pop['tag']))
    w = np.asarray(pop['w'], float)
    S = np.bincount(g, w, G)
    A = np.bincount(g, np.abs(w), G)
    shift = t - S
    alpha = np.where(A > 0, shift / np.where(A > 0, A, 1.0), 0.0)
    clipped = int(((np.abs(alpha) > 0.9) & (A > 0)).sum())
    empty = int(((A == 0) & (np.abs(t) > 0)).sum())
    alpha = np.clip(alpha, -0.9, 0.9)
    a = alpha[g]
    out = dict(pop)
    out['w'] = w * np.where(w >= 0, 1.0 + a, 1.0 - a)
    S2 = np.bincount(g, out['w'], G)
    return out, dict(rel_shift=float(np.abs(shift).sum() / max(A.sum(), 1e-300)),
                     alpha_max=float(np.abs(alpha).max()),
                     resid=float(np.abs(S2 - t).sum() / max(A.sum(), 1e-300)),
                     clipped=clipped, empty=empty)
