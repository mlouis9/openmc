"""Round 13 / Volume III test L1: replicas with a frozen lane flux file, two independent files A and B.

For each pair of packs (runs on file A, runs on file B; campaign/hpc/summarize.py packs with Ll_acc_gen), per
fuel region and for the whole fuel:
  - within-file replica variance of R with the frozen lane flux (what a FOM with the file counted free uses);
  - the same runs' estimate with their own accumulated lane flux (paired; Ll_acc_gen), whose variance over the
    within-file one is the gain from freezing at equal particles;
  - the file term: from E[(m_A - m_B)^2] = 2 var_file + s_w^2 (1/n_A + 1/n_B), the variance a single file adds,
    as a ratio to the per-replica within-file variance (median over regions; noisy, two files);
  - the mean difference A - B in units of its within-file standard error.
    python gates/frozen_file.py PACK_A.npz PACK_B.npz
"""
import sys

import numpy as np


def R_of(d, lane):
    F = d['F_gen']; den = F.sum(1)[:, None]
    return sum((d[k] * F[:, :, None]).sum(1) / den for k in (lane, 'B_gen', 'Dl_gen'))


pa, pb = np.load(sys.argv[1]), np.load(sys.argv[2])
T = pa['F_gen'].shape[1]
Rf = [R_of(d, 'Ll_gen') for d in (pa, pb)]
Ra = [R_of(d, 'Ll_acc_gen') for d in (pa, pb)]
mu = np.concatenate(Rf).mean(0)
k = mu > 1e-3 * mu.max()
W = lambda R: R[:, k].sum(1, keepdims=True)
nA, nB = len(Rf[0]), len(Rf[1])
for label, sel in (('whole fuel', None), ('regions', k)):
    f = [W(R) if sel is None else R[:, sel] for R in Rf]
    a = [W(R) if sel is None else R[:, sel] for R in Ra]
    m = np.concatenate(f).mean(0)
    sw = (f[0].var(0, ddof=1) * (nA - 1) + f[1].var(0, ddof=1) * (nB - 1)) / (nA + nB - 2)
    sa = np.concatenate(a).var(0, ddof=1)
    vfile = ((f[0].mean(0) - f[1].mean(0)) ** 2 - sw * (1 / nA + 1 / nB)) / 2
    q = lambda x: f'{np.median(x):.3g}' if np.size(x) > 1 else f'{float(np.squeeze(x)):.3g}'
    print(f'{label:10s} n {nA}+{nB}  within-file relvar/gen {q(sw * T / m ** 2)}  accumulated/frozen variance {q(sa / sw)}'
          f'  file term / within-file per-replica variance {q(vfile / sw)}  mean A-B {q((f[0].mean(0) - f[1].mean(0)) / np.sqrt(sw * (1 / nA + 1 / nB)))} sd')
