"""Eigenvalue audit of residual Monte Carlo runs against analog OpenMC.

Analog reference from independent runs (statepoints), each estimator apart:

    python gates/k_audit.py analog SP1.h5 SP2.h5 ...

Offsets of RMC runs (stage8.py json) from a reference eigenvalue, with the
field's constants either fixed (--const FILE, as written by --const-fixed) or
the run's own running means, the bank's share of the correction, and
batch-means errors of the per-generation balance:

    python gates/k_audit.py rmc --kref 1.66178 [--const FILE] RUN.json ...

The per-generation balance d_n = P_n - k A_n + a_n . (X - k L) (+ cone) is
linear in the run's sums, so its mean over the active generations divided by
the mean net loss is the run's offset from kref, and batch means over B
generations give its error without a model of the autocorrelation. Analog
replicas must use hashed seeds: replicas with consecutive OpenMC seeds gave a
spread half their own standard deviations on the fast lattice.
"""
import argparse
import json
import sys

import numpy as np


def analog(paths):
    import openmc
    rows = []
    for p in paths:
        with openmc.StatePoint(p) as s:
            g = {r[0].decode(): float(r[3]) for r in s.global_tallies}
            rows.append((s.keff.n, s.keff.s, g['k-collision'], g['k-absorption'], g['k-tracklength']))
            print(f'{p}: combined {s.keff.n:.5f} +- {s.keff.s:.5f}  collision {g["k-collision"]:.5f}  '
                  f'absorption {g["k-absorption"]:.5f}  track-length {g["k-tracklength"]:.5f}')
    r = np.array(rows)
    n = len(r)
    for j, name in ((0, 'combined'), (2, 'collision'), (3, 'absorption'), (4, 'track-length')):
        v = r[:, j]
        se = v.std(ddof=1) / np.sqrt(n) if n > 1 else float('nan')
        print(f'{name:13s} {v.mean():.5f} +- {se:.5f} (spread of {n} runs)')
    w = 1.0 / r[:, 1] ** 2
    print(f'combined, inverse-variance weighted: {np.sum(w * r[:, 0]) / w.sum():.5f} +- {w.sum() ** -0.5:.5f}')


def balance(run, kref, const=None):
    """Per-generation offsets (pcm) and the run's field-only eigenvalue."""
    r = run['replicas'][0]
    cb = r['const_balance']
    c = r.get('cone') or dict(X=0.0, L=0.0)
    if const is not None:
        X, L = np.array(const['X']), np.array(const['L'])
    else:
        X, L = np.mean(cb['X'], 0), np.mean(cb['L'], 0)
    act = cb['act']
    a = np.array([x[0] for x in act])
    P = np.array([x[1] for x in act])
    A = np.array([x[2] for x in act])
    d = P - kref * A + a @ (X - kref * L) + a[:, 0] * (c['X'] - kref * c['L'])
    den = (a @ L + A + a[:, 0] * c['L']).mean()
    S = a.sum(0)
    k_field = (S @ X + S[0] * c['X']) / (S @ L + S[0] * c['L'])
    k_run = (S @ X + S[0] * c['X'] + P.sum()) / (S @ L + S[0] * c['L'] + A.sum())
    return 1e5 * d / den, k_field, k_run


def batch_se(z, B):
    m = len(z) // B
    if m < 2:
        return float('nan')
    bm = z[:m * B].reshape(m, B).mean(1)
    return float(bm.std(ddof=1) / np.sqrt(m))


def rmc(args):
    const = json.load(open(args.const)) if args.const else None
    for f in args.runs:
        run = json.load(open(f))
        z, kf, kr = balance(run, args.kref, const)
        rec = (kr - kf) / (args.kref - kf) if args.kref != kf else float('nan')
        errs = ' '.join(f'B{B}:{batch_se(z, B):.0f}' for B in args.batches)
        print(f'{f}: n {len(z)}  offset {z.mean():+.0f} pcm  ({errs})  field {1e5 * (kf - args.kref):+.0f}  '
              f'k {kr:.5f}  bank share of the correction {rec:.3f}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    a = sub.add_parser('analog')
    a.add_argument('statepoints', nargs='+')
    r = sub.add_parser('rmc')
    r.add_argument('--kref', type=float, required=True)
    r.add_argument('--const', default=None)
    r.add_argument('--batches', type=int, nargs='+', default=[10, 25])
    r.add_argument('runs', nargs='+')
    args = ap.parse_args()
    if args.mode == 'analog':
        analog(args.statepoints)
    else:
        rmc(args)


if __name__ == '__main__':
    sys.exit(main())
