"""Slow-mode diagnostics from the cell log (RMC_CELL_LOG) of capture runs.

    python gates/slow_mode.py RUN.json [RUN.json ...] [--active 120]

For each run, the bank's signed weight entering every active generation per
(tag, energy band, fuel/moderator) cell is the state x_n. The script reports

- the leading principal direction of x_n over the active generations, its share
  of the total state variance, its lag-1 autocorrelation and integrated
  autocorrelation time tau = 1 + 2 sum_k rho_k (initial positive sequence);
- the five cells with the largest weight in that direction;
- the correlation of the capture generation score y_n = B_n + L_n + D_n with the
  mode amplitude, and the share of var(y) a regression on the mode explains;
- the run-mean variance inflation of y, tau_y, over independent generations.

Single runs give these as descriptive numbers only; the run-level variance needs
replicas (gates/capture_replicas.py)."""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cells  # noqa: E402
from vr_analyze import load  # noqa: E402


def tau_int(x):
    x = np.asarray(x, float) - np.mean(x)
    n = len(x)
    v = x @ x / n
    t = 1.0
    for k in range(1, n // 3):
        r = (x[:-k] @ x[k:]) / n / v
        if r <= 0:
            break
        t += 2 * r
    return t, (x[:-1] @ x[1:]) / n / v


ap = argparse.ArgumentParser()
ap.add_argument('runs', nargs='+')
ap.add_argument('--active', type=int, default=120)
a = ap.parse_args()
fuel = cells.R_EDGES[1:] <= 0.4096 + 1e-12
names = [f'{t} E{e} [{cells.E_EDGES[e]:.3g},{cells.E_EDGES[e + 1]:.3g}) {z}' for t in 'sf'
         for e in range(cells.NE) for z in ('fuel', 'mod')]


def red(x):
    x = x.reshape(2, cells.NE, cells.NR)
    return np.concatenate([x[:, :, fuel].sum(-1), x[:, :, ~fuel].sum(-1)], axis=-1).reshape(-1)


for p in a.runs:
    r = load(p)
    q = r['ray_qoi']
    cl = np.load(p.replace('.json', '.cells.npz'))
    N = a.active
    X = np.array([red(b[0]) for b in cl['bank']])[-N:]
    F = np.array(q['F_gen'])[-N:]
    y = (np.array(q['B_gen']).sum(1) + np.array(q['Ll_gen']).sum(1) + np.array(q['Dl_gen']).sum(1))[-N:] \
        if len(q['Ll_gen']) == len(q['B_gen']) else None
    if y is None:
        Nq = len(q['F_gen'])
        y = (np.array(q['B_gen']).sum(1) + np.array(q['Ll_gen']).sum(1)[-Nq:] + np.array(q['Dl_gen']).sum(1)[-Nq:])[-N:]
    Xc = X - X.mean(0)
    w, V = np.linalg.eigh(Xc.T @ Xc / N)
    v = V[:, -1]
    m = Xc @ v
    share = w[-1] / w.sum()
    tm, r1 = tau_int(m)
    ty, ry = tau_int(y)
    c = np.corrcoef(m, y)[0, 1]
    top = np.argsort(-np.abs(v))[:5]
    print(f'{os.path.basename(p)}: mode share {share:.2f}, lag-1 {r1:.2f}, tau {tm:.1f}; '
          f'corr(y, mode) {c:+.2f} (explains {c * c:.2f} of var y); y lag-1 {ry:+.2f}, tau_y {ty:.2f}; '
          f'net s-weight sd {X[:, :2 * cells.NE].sum(1).std():.3f}')
    print('   mode cells: ' + '; '.join(f'{names[i]} {v[i]:+.2f}' for i in top))
