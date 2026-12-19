"""Round 14: the 2^4 factorial on the injection sampler with the lane frozen (Volume III A1).

Packs hpc_facR<R>s<s>K<K>Z<Z>.npz (d12P1L + file A; R long rays, s collision sites per energy, K incident
energies per ray, Z thousand add-back states). The frozen lane leaves B + D. Per cell: seconds per generation,
median per-region and whole-fuel relvar per generation. Then the nested-sampling model (Cochran's two-stage
sampling, one stage per level of the injection)
    V = v0 + a/R + b/(R K) + c/(R K s) + z/N_Z ,     T = t0 + tr R + te R K + ts R K s + tz N_Z
fitted by non-negative least squares (V on the median region, and separately on the whole fuel), and the
allocation minimizing V T over R, K, s, N_Z within 2x of the tested ranges, with its predicted FOM against the
analog reference of round 10 (per region 1.597e-3 at 2.33 s, whole fuel 1.747e-4).
    python gates/factorial.py DIR
"""
import glob
import itertools
import os
import re
import sys

import numpy as np
from scipy.optimize import nnls

rows = []
for p in sorted(glob.glob(os.path.join(sys.argv[1], 'hpc_facR*.npz'))):
    m = re.search(r'facR(\d+)s(\d+)K(\d+)Z(\d+)', p)
    R, s, K, Z = (int(x) for x in m.groups()); Z *= 1000
    d = np.load(p); F = d['F_gen']; T = F.shape[1]
    tot = sum((d[k] * F[:, :, None]).sum(1) / F.sum(1)[:, None] for k in ('B_gen', 'Ll_gen', 'Dl_gen'))
    keep = tot.mean(0) > 1e-3 * tot.mean(0).max()
    vr = np.median(tot[:, keep].var(0, ddof=1) / tot[:, keep].mean(0) ** 2 * T)
    W = tot[:, keep].sum(1); vw = W.var(ddof=1) / W.mean() ** 2 * T
    t = float(np.nanmean(d['t_gen'][:, -T:]))
    rows.append((R, s, K, Z, len(F), t, vr, vw))
    print(f'R {R:4d} s {s:3d} K {K:3d} Z {Z:6d}  n {len(F):3d}  t/gen {t:6.2f} s  region relvar/gen {vr:.3e}  whole {vw:.3e}'
          f'  FOM vs analog: region {1.597e-3 * 2.33 / (vr * t):.2f} whole {1.747e-4 * 2.33 / (vw * t):.2f}')
if len(rows) < 6:
    sys.exit('too few cells for the model')
A = np.array(rows, float)
R, s, K, Z, n, t, vr, vw = A.T
X = np.c_[np.ones_like(R), 1 / R, 1 / (R * K), 1 / (R * K * s), 1 / Z]
C = np.c_[np.ones_like(R), R, R * K, R * K * s, Z]
ct, _ = nnls(C, t)
print('time model  t0 {:.2f}  per ray {:.4f}  per ray-energy {:.5f}  per site {:.6f}  per add-back state {:.2e}'.format(*ct))
for lab, v, ref in (('region', vr, 1.597e-3), ('whole', vw, 1.747e-4)):
    # weighted by 1/v: relative errors are what chi-square sampling gives
    cv, _ = nnls(X / v[:, None], np.ones_like(v))
    pred = X @ cv
    print(f'{lab}: v0 {cv[0]:.2e}  ray {cv[1]:.2e}  ray-energy {cv[2]:.2e}  site {cv[3]:.2e}  add-back {cv[4]:.2e}'
          f'   fit rms rel. error {np.sqrt(np.mean((pred / v - 1) ** 2)):.2f}')
    best = None
    for Rg, sg, Kg, Zg in itertools.product(np.geomspace(60, 500, 12), np.geomspace(4, 64, 9), np.geomspace(2, 32, 9),
                                             np.geomspace(3000, 48000, 9)):
        x = np.array([1, 1 / Rg, 1 / (Rg * Kg), 1 / (Rg * Kg * sg), 1 / Zg])
        c = np.array([1, Rg, Rg * Kg, Rg * Kg * sg, Zg])
        f = ref * 2.33 / ((x @ cv) * (c @ ct))
        if best is None or f > best[0]:
            best = (f, Rg, sg, Kg, Zg, x @ cv, c @ ct)
    print(f'  best allocation: R {best[1]:.0f} s {best[2]:.0f} K {best[3]:.0f} Z {best[4]:.0f}  ->  relvar {best[5]:.2e} '
          f't/gen {best[6]:.1f} s  FOM vs analog {best[0]:.2f} (a model extrapolation; confirm before quoting)')
