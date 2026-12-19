"""In-run regional error bars with the accumulated lane flux's own error (Volume III, test V2).

Production's regional lane term multiplies every generation by one lane flux accumulated over the run's rays,
ql_flux = 4 pi V sum_n I_n / sum_n len_n (long_ray.py), so its error is shared by all generations and batch means
cannot see it. Each run's own per-generation integrals (lane_I_gen, lane_length_gen in the HPC pack) estimate it:
the delta-method variance of the ratio, var_n(I_n - rho len_n) / (T (rho mean len)^2). Per pack and region, this
prints the batch-means variance of the regional estimate alone and with that term, each over the replica variance.
    python gates/lane_error.py PACK.npz [--batches 20]
"""
import sys

import numpy as np

path = sys.argv[1]
nb = int(sys.argv[sys.argv.index('--batches') + 1]) if '--batches' in sys.argv else 20
d = np.load(path)
F = d['F_gen']
den = F.sum(1)[:, None]
L = (d['Ll_gen'] * F[:, :, None]).sum(1) / den
R = L + (d['B_gen'] * F[:, :, None]).sum(1) / den + (d['Dl_gen'] * F[:, :, None]).sum(1) / den
k = R.mean(0) > 1e-3 * R.mean(0).max()
x, y = d['lane_I_gen'][:, :, 0, :][:, :, k], d['lane_length_gen'][:, :, k]
rho = x.sum(1) / y.sum(1)
acc = ((x - rho[:, None, :] * y).var(1, ddof=1) / x.shape[1]) / (rho * y.mean(1)) ** 2
print(f'accumulated flux: in-run predicted relvar / replica relvar, median {np.median(acc.mean(0) / (rho.var(0, ddof=1) / rho.mean(0) ** 2)):.2f}')
lane = acc * (L.mean(0) / R.mean(0))[k] ** 2
rep = R.var(0, ddof=1)[k] / R.mean(0)[k] ** 2
G = (d['Ll_gen'] + d['B_gen'] + d['Dl_gen'])[:, :, k] * F[:, :, None]
Fb = F.reshape(F.shape[0], nb, -1).sum(2)
bm = (G.reshape(G.shape[0], nb, -1, G.shape[2]).sum(2) / Fb[:, :, None]).var(1, ddof=1) / nb / R.mean(0)[k] ** 2
r0, r1 = bm.mean(0) / rep, (bm + lane).mean(0) / rep
print(f'{nb} batches, over the replica variance (median [10%, 90%] over regions): batch means alone {np.median(r0):.2f}; '
      f'with the accumulated-flux term {np.median(r1):.2f} [{np.quantile(r1, 0.1):.2f}, {np.quantile(r1, 0.9):.2f}]')
