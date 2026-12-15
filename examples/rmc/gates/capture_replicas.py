"""Capture-response replicas of two configurations (unpaired), with the run-level
lane term split out from the raw lane ingredients when they are logged.

    python gates/capture_replicas.py --a NAME RUN.json ... --b NAME RUN.json ... [--key Ll_acc_gen]

Per replica R = sum_n F_n (L_n + D_n + B_n) / sum_n F_n with the normalized
per-generation arrays of the writers (raw = normalized x F once). For each
configuration: mean, relative variance per active generation with a 95%
chi-square interval, FOM against the analog constants, t_gen, and the variance
ratio b/a with an F interval. For a run with lane_I_gen/lane_length_gen the
script also checks that the logged ingredients reproduce the lane low part
(the operation-log identity of the predictive theory)."""
import os
import argparse
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vr_analyze import load  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--a', nargs='+', required=True)
ap.add_argument('--b', nargs='+', required=True)
ap.add_argument('--key-a', default='Ll_gen', help='lane array of configuration a (Ll_acc_gen for --ql-frozen runs)')
ap.add_argument('--key-b', default='Ll_gen')
ap.add_argument('--analog-R', type=float, default=0.351184)
ap.add_argument('--analog-R-se', type=float, default=6.9e-5)
ap.add_argument('--analog-relvar', type=float, default=6.13e-7)
ap.add_argument('--analog-t', type=float, default=160.0)
a = ap.parse_args()


def one(path, key):
    r = load(path)
    q = r['ray_qoi']
    F = np.array(q['F_gen'])
    N = len(F)
    B = np.array(q['B_gen']).sum(1) * F
    D = np.array(q['Dl_gen']).sum(1)[-N:] * F
    L = np.array(q[key]).sum(1)[-N:] * F
    t = np.array([x['time'] for x in r['rows'][-N:]])
    out = dict(R=float((L + D + B).sum() / F.sum()), N=N, t=float(t.mean()))
    if 'lane_I_gen' in q:
        I = np.array(q['lane_I_gen'])
        ln = np.array(q['lane_length_gen'])
        V = np.array(q['lane_V'])
        Phi = 4.0 * np.pi * V[None, :] * I.sum(0) / np.where(ln.sum(0) > 0, ln.sum(0), np.inf)[None, :]
        out['lane_unit_from_log'] = float(Phi.sum())
    return out


rows = {}
for tag, args_, key in (('a', a.a, a.key_a), ('b', a.b, a.key_b)):
    name, paths = args_[0], args_[1:]
    rs = [one(p, key) for p in paths]
    R = np.array([x['R'] for x in rs])
    n, N, tg = len(R), np.mean([x['N'] for x in rs]), np.mean([x['t'] for x in rs])
    v = R.var(ddof=1) / R.mean() ** 2 * N
    lo, hi = v * (n - 1) / stats.chi2.ppf(0.975, n - 1), v * (n - 1) / stats.chi2.ppf(0.025, n - 1)
    k = a.analog_relvar * a.analog_t / tg
    dev = (R.mean() - a.analog_R) / np.hypot(R.std(ddof=1) / np.sqrt(n), a.analog_R_se)
    rows[tag] = dict(name=name, n=n, v=v, t=tg)
    print(f'{name:10s} n {n} mean {R.mean():.6f} +- {R.std(ddof=1) / np.sqrt(n):.1e} ({dev:+.2f} sigma) '
          f'var/gen {v:.3g} [{lo:.3g}, {hi:.3g}] t_gen {tg:.1f} s FOM {k / v:.3f} [{k / hi:.3f}, {k / lo:.3f}]')
    lu = [x['lane_unit_from_log'] for x in rs if 'lane_unit_from_log' in x]
    if lu:
        print(f'{"":10s} lane low part per unit amplitude from the logged ingredients: '
              f'{np.mean(lu):.6f} (sd over replicas {np.std(lu, ddof=1) if len(lu) > 1 else 0:.2g})')
ra, rb = rows['a'], rows['b']
f = rb['v'] / ra['v']
lo = f / stats.f.ppf(0.975, rb['n'] - 1, ra['n'] - 1)
hi = f / stats.f.ppf(0.025, rb['n'] - 1, ra['n'] - 1)
print(f'variance ratio {rb["name"]}/{ra["name"]} {f:.3f} [{lo:.3f}, {hi:.3f}]; '
      f'FOM ratio {ra["v"] * ra["t"] / (rb["v"] * rb["t"]):.2f}')
