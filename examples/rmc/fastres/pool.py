"""Pooled replicas of run.py against analog: means, their differences, and figures of merit from the variance between replicas.

    python3 pool.py 'DIR/fr_NAME_s*.npz' [...] [--analog 'DIR/an_n1mr26_s*.json'] [--precompute SECONDS] [--ref NAME]

FOM = analog relative variance x time / the same of the replicas, per active generation (first number) and with the inactive
generations' time included (second). U238:c is absorption less fission. The 90 % interval of a FOM is that of the F distribution.
With --precompute the statepoint gain at a few target accuracies counts the field's preparation once."""
import argparse
import glob
import json
import re

import numpy as np
from scipy.stats import f as fdist


def rates(z):
    n = int(z['inactive'])
    f = z['f'][n:].sum()
    out = {k: z[k][n:].sum(0) / f for k in z.files if z[k].ndim == 2 and k != 'nf'}
    out['nf'] = z['nf'][n:].sum(0) / f
    for a in [k for k in out if k.endswith(':a') and k[:-1] + 'f' in out]:
        out[a[:-1] + 'c'] = out[a] - out[a[:-1] + 'f']
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('sets', nargs='+')
    ap.add_argument('--analog')
    ap.add_argument('--precompute', type=float, default=0.0)
    a = ap.parse_args()
    A = {}
    if a.analog:
        rows = [r for r in (json.load(open(p)) for p in sorted(glob.glob(a.analog))) if 'resp_mesh' in r]
        Ta = rows[0]['batches'] - rows[0]['inactive']
        ta = np.mean([r['time_active'] for r in rows]) / Ta
        for k in rows[0]['resp_mesh']:
            A[k] = np.array([r['resp_mesh'][k] for r in rows])
        for x in [k for k in A if k.endswith(':a') and k[:-1] + 'f' in A]:
            A[x[:-1] + 'c'] = A[x] - A[x[:-1] + 'f']
        kk = np.array([r['k'] for r in rows])
        print(f'analog: {len(rows)} replicas of {Ta} active batches, {ta:.2f} s each; k {kk.mean():.6f} +- {kk.std(ddof=1) / len(kk) ** 0.5:.6f}')
    for g in a.sets:
        P = sorted(glob.glob(g))
        if not P:
            print(f'{g}: no files')
            continue
        Z = [np.load(p) for p in P]
        n = len(Z)
        T = len(Z[0]['f']) - int(Z[0]['inactive'])
        I = int(Z[0]['inactive'])
        t = np.mean([float(z['time']) for z in Z])
        R = [rates(z) for z in Z]
        k = np.array([float(z['k']) for z in Z]) if 'k' in Z[0].files else np.full(n, np.nan)
        print(f'\n{re.sub(".*/", "", g)}: {n} replicas of {I} + {T} generations, {t:.2f} s each; k {k.mean():.6f} +- {k.std(ddof=1) / n ** 0.5:.6f}' if n > 1 else g)
        print(f'  {"":9s}{"pin total":>13s} {"rel. se":>8s} {"V t pin":>9s} {"V t region":>10s}   {"- analog, %":>18s}   {"FOM pin [90 %]":>22s} {"with inactive":>13s} {"FOM median region":>18s}')
        for x in R[0]:
            Y = np.array([r[x] for r in R])
            W = Y.sum(1)
            if n < 2 or x == 'nf':
                continue
            v = W.var(ddof=1) / W.mean() ** 2 * T
            vr = Y.var(0, ddof=1) / Y.mean(0) ** 2 * T
            line = f'  {x:9s}{W.mean():13.6g} {(v / T / n) ** 0.5:8.1e} {v * t:9.2e} {np.median(vr) * t:10.2e}'
            if x in A:
                B = A[x]
                B = B[:, B.mean(0) > 1e-3 * B.mean(0).max()]
                C = B.sum(1)
                va = C.var(ddof=1) / C.mean() ** 2 * Ta
                vb = np.median(B.var(0, ddof=1) / B.mean(0) ** 2 * Ta)
                d, s = W.mean() / C.mean() - 1, ((v / T / n) + va / Ta / len(C)) ** 0.5
                q = va * ta / (v * t)
                lo, hi = q / fdist.ppf(0.95, len(C) - 1, n - 1), q / fdist.ppf(0.05, len(C) - 1, n - 1)
                line += f'   {100 * d:+.4f} +- {100 * s:.4f}   {q:6.1f} [{lo:5.1f}, {hi:5.1f}] {q * T / (T + I):13.1f} {vb * ta / (np.median(vr) * t):18.1f}'
                if a.precompute:
                    line += '   ' + ' '.join(f'{e:g}: {va * ta / e ** 2 / (v * t / e ** 2 + I * t + a.precompute):.1f}' for e in (1e-3, 3e-4, 1e-4))
            print(line)


if __name__ == '__main__':
    main()
