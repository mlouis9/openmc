"""Variance of the lane low part per block of lane-only rays, by ray design.

    python gates/ql_block_var.py NAME=FILE.npz [NAME=FILE.npz ...] [--cost NAME=SECONDS ...]

Each file is written by stage8 --ql-frozen (per-block SI_gen [B, 2, R] and
len_gen [B, R]). The per-block estimate is the region-summed ratio at unit
amplitude, L_b = sum_{R in QOI} 4 pi V_R SI_b,R / len_b,R (both tags), and the
report gives its mean, relative variance per block with a 95% chi-square
interval, and the variance ratio to the first file."""
import sys

import numpy as np
from scipy import stats

files, cost = [], {}
args = sys.argv[1:]
i = 0
while i < len(args):
    if args[i] == '--cost':
        nm, c = args[i + 1].split('=')
        cost[nm] = float(c)
        i += 2
        continue
    nm, f = args[i].split('=')
    files.append((nm, f))
    i += 1
base = None
for nm, f in files:
    d = np.load(f)
    SI, Lg, V, reg = d['SI_gen'], d['len_gen'], d['V'], np.asarray(d['regions']).reshape(-1)
    Lg = np.where(Lg > 0, Lg, np.inf)
    Lb = (4.0 * np.pi * V[None, None, :] * SI / Lg[:, None, :])[:, :, reg].sum(axis=(1, 2))
    n = len(Lb)
    rv = Lb.var(ddof=1) / Lb.mean() ** 2
    lo, hi = rv * (n - 1) / stats.chi2.ppf(0.975, n - 1), rv * (n - 1) / stats.chi2.ppf(0.025, n - 1)
    if base is None:
        base = rv
    line = (f'{nm:8s} blocks {n:4d} mean {Lb.mean():.6f} +- {Lb.std(ddof=1) / np.sqrt(n):.2g} '
            f'relvar/block {rv:.3g} [{lo:.3g}, {hi:.3g}] ratio {rv / base:.3f}')
    if nm in cost:
        line += f'  relvar*s {rv * cost[nm]:.3g}'
    print(line)
