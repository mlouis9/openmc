"""Per-region capture variance split into its three estimator parts (round 11).

Production's per-region capture is R_j = sum_n F_n (B + L + D)_{n,j} / sum_n F_n with B the bank's collision
term, L the lane term (the field's lane flux from the long rays, which carries the rate itself) and D the
add-back difference term. For each HPC pack: seconds per generation, and the median over regions of the
relative variance per generation of the total and of each part (the parts' covariances are small).
    python gates/region_parts.py PACK.npz [PACK.npz ...]
"""
import os
import sys

import numpy as np

print(f"{'pack':22s} {'t/gen':>7s} {'total':>10s} {'B':>10s} {'L':>10s} {'D':>10s}   (median per-region relvar/gen)")
for p in sys.argv[1:]:
    d = np.load(p)
    F = d['F_gen']
    T = F.shape[1]
    den = F.sum(1)[:, None]
    parts = [(d[k] * F[:, :, None]).sum(1) / den for k in ('B_gen', 'Ll_gen', 'Dl_gen')]
    tot = sum(parts)
    keep = tot.mean(0) > 1e-3 * tot.mean(0).max()
    rel = lambda x: np.median(x[:, keep].var(0, ddof=1) / tot[:, keep].mean(0) ** 2 * T)
    t = float(np.nanmean(d['t_gen'][:, -T:]))
    print(f'{os.path.basename(p)[4:-4]:22s} {t:7.1f} ' + ' '.join(f'{rel(x):10.3e}' for x in [tot] + parts))
