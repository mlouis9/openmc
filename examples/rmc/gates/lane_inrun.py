"""In-run lane error and non-lane remainder of capture replicas with raw lane logging.

    python gates/lane_inrun.py RUN.json ... [--frozen-L-unit 0.355581]

For each replica: R, the delta-method relative sd of the accumulated lane ratio
from lane_I_gen/lane_length_gen (influence of the ratio of sums, generations as
independent blocks), and the non-lane value R - L_part (1 - L_frozen/L_acc) with
the frozen 600-block lane flux of cf-0109 (unit amplitude 0.355581, file
ql_g30.npz). Summary: mean in-run lane variance per generation and the replica
variance of the non-lane values (both relative, x120 active generations)."""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vr_analyze import load  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('runs', nargs='+')
ap.add_argument('--frozen-L-unit', type=float, default=0.355581)
a = ap.parse_args()
rows = []
for p in a.runs:
    q = load(p)['ray_qoi']
    if 'lane_I_gen' not in q:
        print(f'{p}: no lane logs'); continue
    F = np.array(q['F_gen']); N = len(F)
    B = np.array(q['B_gen']).sum(1) * F; D = np.array(q['Dl_gen']).sum(1)[-N:] * F
    L = np.array(q['Ll_gen']).sum(1)[-N:] * F
    R = (L + D + B).sum() / F.sum(); Lp = L.sum() / F.sum()
    I = np.array(q['lane_I_gen']).sum(1); ln = np.array(q['lane_length_gen']); V = np.array(q['lane_V'])
    Ls = ln.sum(0); rho = I.sum(0) / Ls; c = 4 * np.pi * V / Ls
    lu = (c * I.sum(0)).sum(); z = ((I - rho * ln) * c).sum(1)
    sd = np.sqrt((z ** 2).sum()) / lu
    nl = R - Lp * (1 - a.frozen_L_unit / lu)
    rows.append((os.path.basename(p), R, lu, sd, nl))
    print(f'{rows[-1][0]:16s} R {R:.6f}  lane unit {lu:.6f}  in-run lane rel sd {sd:.2e}  non-lane {nl:.6f}')
if len(rows) > 1:
    R = np.array([r[1] for r in rows]); nl = np.array([r[4] for r in rows]); sd = np.array([r[3] for r in rows])
    f = lambda x: x.var(ddof=1) / x.mean() ** 2 * 120
    print(f'replicas {len(rows)}: total var/gen {f(R):.3g}, non-lane var/gen {f(nl):.3g}, '
          f'in-run lane var/gen {np.mean(sd ** 2) * 120:.3g}')
