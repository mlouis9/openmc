"""Lattice scaling study, analog half (round 21): campaign/hpc/analog_lattice.py replicas of rows of n pins.

    python gates/lattice_analyze.py DIR      (DIR holds lat_n<N>_s<seed>.json)

Per row length n:
  DR        dominance ratio: ratio of the lag-2 to the lag-1 autocovariance of the first spatial mode's amplitude
            a_b = sum_i F_b,i cos(pi (i + 1/2) / n) / sum_i F_b,i over the active batches
            (median over replicas; the mode's batch series is AR(1) with coefficient DR plus white noise)
  v_rep     per-pin relative variance of U-238 capture per neutron produced, per active batch, from
            the spread of independent replicas (median over pins; the true variance)
  v_naive   the same from the batch series of each replica as if batches were independent
  inflation v_rep / v_naive: what inter-batch correlation does to analog's pin-wise rates
  FOM/pin   1 / (v_rep t_pin), t_pin = active time per batch per pin: analog's efficiency per pin at
            constant work per pin. Its decline with n is the baseline residual Monte Carlo competes with.
"""
import glob
import json
import os
import re
import sys
from collections import defaultdict

import numpy as np

d = sys.argv[1]
by_n = defaultdict(list)
for p in glob.glob(os.path.join(d, 'lat_n*_s*.json')):
    m = re.search(r'lat_n(\d+)_s', os.path.basename(p))
    try:
        by_n[int(m.group(1))].append(json.load(open(p)))
    except Exception as e:
        print(f'skip {p}: {e!r}')
print(f"{'n':>5s} {'reps':>5s} {'k':>9s} {'DR':>7s} {'v_rep':>10s} {'v_naive':>10s} {'inflation':>9s} "
      f"{'t/batch/pin':>11s} {'FOM/pin':>9s}")
rows = {}
for n in sorted(by_n):
    rs = by_n[n]
    F = [np.array(r['F_batch']) for r in rs]
    C = [np.array(r['C_batch']) for r in rs]
    T = min(f.shape[0] for f in F)
    dr = []
    cosw = np.cos(np.pi * (np.arange(n) + 0.5) / n)
    vn = []
    for f, c in zip(F, C):
        f, c = f[:T], c[:T]
        P = f.sum(1)
        if n > 1:
            a = (f * cosw).sum(1) / P
            a = a - a.mean()
            # lag-2 over lag-1 autocovariance: the AR(1) coefficient, insensitive to white noise
            c1, c2 = (a[1:] * a[:-1]).mean(), (a[2:] * a[:-2]).mean()
            dr.append(float(c2 / c1) if c1 > 0 else np.nan)
        x = c / P[:, None]                                  # per-batch capture per neutron produced, per pin
        vn.append(x.var(0, ddof=1) / x.mean(0) ** 2)        # naive per-batch relative variance
    R = np.array([c[:T].sum(0) / f[:T].sum() for f, c in zip(F, C)])     # replica means per pin
    v_rep = R.var(0, ddof=1) / R.mean(0) ** 2 * T
    v_naive = np.mean(vn, 0)
    tp = float(np.mean([r['time_active'] for r in rs])) / T / n
    rows[n] = dict(DR=float(np.nanmedian(dr)) if dr else 0.0, v_rep=float(np.median(v_rep)),
                   v_naive=float(np.median(v_naive)), infl=float(np.median(v_rep / v_naive)), tp=tp)
    q = rows[n]
    print(f"{n:5d} {len(rs):5d} {np.mean([r['k'] for r in rs]):9.5f} {q['DR']:7.4f} {q['v_rep']:10.3e} "
          f"{q['v_naive']:10.3e} {q['infl']:9.2f} {tp:11.3f} {1 / (q['v_rep'] * tp):9.3f}")
if 1 in rows:
    print('FOM per pin relative to the single pin: ' +
          ', '.join(f"n={n}: {(rows[1]['v_rep'] * rows[1]['tp']) / (q['v_rep'] * q['tp']):.3f}" for n, q in rows.items()))
