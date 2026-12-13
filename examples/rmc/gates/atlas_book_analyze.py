"""Increment variances of the atlas booking (patch 0102).

    python gates/atlas_book_analyze.py BOOK.npz [--skip 0]

Per response: the variance of each increment from the products of its two independent
realizations (covariance of I1 and I2 over the generations), the sum, the same-generation
cross terms, and the lag-1 to lag-4 cross-generation covariances of the total increment
(zero if the importance is exact), against the asymptotic variance of the bank's own atlas
tally series B (batch means)."""
import argparse

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('book')
ap.add_argument('--skip', type=int, default=0)
a = ap.parse_args()
d = np.load(a.book)
names = [str(x) for x in d['names']]
keys = [k for k in ['inj', 'flight', 'cancel', 'scale', 'comb', 'flight_an', 'rw'] if k in d.files]
I = {k: d[k][a.skip:] for k in keys}        # [gen, 2, J]
B = d['B'][a.skip:]
n = len(B)
groups = {'shape': [i for i, x in enumerate(names) if x.startswith('shape_')]}
for i, x in enumerate(names):
    if not x.startswith('shape_'):
        groups[x] = [i]


def cov(x1, x2):
    return (x1 * x2).mean(0) - x1.mean(0) * x2.mean(0)


def bm(x, nb=10):
    nb = max(2, min(nb, len(x) // 2))
    k = len(x) // nb
    m = x[:k * nb].reshape(nb, k, -1).mean(1)
    return m.var(0, ddof=1) * k


print(f'{n} generations booked; mean booking time {d["t"].mean():.0f} s per generation')
print(f'{"response":16s} ' + ' '.join(f'{k:>9s}' for k in keys) + f' {"sum":>9s} {"total":>9s} {"lags1-4":>9s} {"B bm":>9s}')
for g, ix in groups.items():
    v = {k: cov(I[k][:, 0, ix], I[k][:, 1, ix]).mean() for k in keys}
    tk = ['inj', 'flight', 'cancel', 'scale', 'comb']
    T1 = sum(I[k][:, 0, ix] for k in tk)
    T2 = sum(I[k][:, 1, ix] for k in tk)
    tot = cov(T1, T2).mean()
    lags = sum(2 * ((T1[L:] - T1.mean(0)) * (T2[:-L] - T2.mean(0))).mean(0).mean() for L in range(1, 5))
    mean = {k: I[k][:, :, ix].mean() for k in keys}
    print(f'{g:16s} ' + ' '.join(f'{v[k]:9.2e}' for k in keys) + f' {sum(v[k] for k in tk):9.2e} {tot:9.2e} {lags:9.2e} '
          f'{bm(B[:, ix]).mean():9.2e}')
