"""Gate P1 (round 21, RMC_Product_Structure_Report Section 9): the region-resolved importance
control on today's field.

    python gates/p1_control.py PACK.npz [PACK2.npz ...]

PACK is a summarize.py pack (or its geometry-file controlled copy, *GF.npz) whose replicas were
run with --p1-table: rows p1_inj [n, G, J] = sum_s w_s u_j(s) over each generation's injection,
u_j the generalized RESOLVE adjoint of region j's capture per unit production
(vr_resolve.py --regions-block, gates/p1_tables.py). Per replica and region,

    R_j = sum_n F_n (L + D + B)_n,j / sum_n F_n,      Z_j = sum_n p1_inj_n,j / sum_n F_n

over the active generations (Z also over the window shifted back by LAG generations, the
lineage length). The control R_j - beta_j (Z_j - mu_j) takes mu_j (and the fitted beta_j)
from the other half of the replicas (2-fold cross-fit, both halves, averaged over SPLITS random
splits), so it is exact. Reported per region (median over regions) and for the whole fuel:
corr(R_j, Z_j), the controlled / uncontrolled replica variance with beta = 1 and with beta
fitted, and the mean shift. Prediction (stated before the run): median region 0.35-0.6, whole
fuel 0.3-0.5; above 0.85 the analog-type adjoint does not see production's importance (region
size or routing).
"""
import os
import sys

import numpy as np

LAG = int(os.environ.get('P1_LAG', '0'))
SPLITS = int(os.environ.get('P1_SPLITS', '200'))


def crossfit(R, Z, beta_fixed=None, splits=SPLITS, seed=1):
    """Controlled replica variance / own and the mean shift, by 2-fold cross-fitting."""
    n = len(R)
    rng = np.random.default_rng(seed)
    vr, sh = [], []
    for _ in range(splits):
        p = rng.permutation(n)
        A, B = p[:n // 2], p[n // 2:]
        Rc = R.copy()
        for X, Y in ((A, B), (B, A)):
            mu = Z[Y].mean(0)
            if beta_fixed is None:
                zc = Z[Y] - mu
                b = ((R[Y] - R[Y].mean(0)) * zc).sum(0) / np.maximum((zc ** 2).sum(0), 1e-300)
            else:
                b = beta_fixed
            Rc[X] = R[X] - b * (Z[X] - mu)
        vr.append(Rc.var(0, ddof=1) / R.var(0, ddof=1))
        sh.append((Rc.mean(0) - R.mean(0)) / np.sqrt(R.var(0, ddof=1) / n))
    return np.mean(vr, 0), np.mean(sh, 0)


for path in sys.argv[1:]:
    d = np.load(path, allow_pickle=True)
    if 'p1_inj' not in d:
        print(f'{os.path.basename(path)}: no p1_inj (run with --p1-table)')
        continue
    F = d['F_gen'].astype(float)
    n, T = F.shape
    P = d['p1_inj'].astype(float)                     # [n, G, J]
    G, J = P.shape[1], P.shape[2]
    if G - T - LAG < 0:
        print(f'{os.path.basename(path)}: window lag {LAG} reaches before the first logged generation '
              f'({G - T} inactive generations logged); skipped')
        continue
    lo, hi = G - T - LAG, G - LAG
    num = sum(d[k].astype(float) for k in ('Ll_gen', 'B_gen', 'Dl_gen'))
    R = (num * F[:, :, None]).sum(1) / F.sum(1)[:, None]          # [n, J]
    Z = P[:, lo:hi].sum(1) / F.sum(1)[:, None]                     # [n, J]
    keep = R.mean(0) > 1e-3 * R.mean(0).max()
    R, Z = R[:, keep], Z[:, keep]
    c = np.array([np.corrcoef(R[:, j], Z[:, j])[0, 1] for j in range(R.shape[1])])
    v1, s1 = crossfit(R, Z, beta_fixed=1.0)
    vb, sb = crossfit(R, Z)
    W, WZ = R.sum(1, keepdims=True), Z.sum(1, keepdims=True)
    cw = float(np.corrcoef(W[:, 0], WZ[:, 0])[0, 1])
    w1, ws1 = crossfit(W, WZ, beta_fixed=1.0)
    wb, wsb = crossfit(W, WZ)
    q = lambda x: f'{np.median(x):.3f} [{np.quantile(x, 0.1):.3f}, {np.quantile(x, 0.9):.3f}]'
    print(f'{os.path.basename(path)}: {n} replicas, {R.shape[1]} regions, window lag {LAG}')
    print(f'  per region: corr(R, Z) {q(c)}')
    print(f'  per region: variance controlled / own, beta = 1: {q(v1)}; beta cross-fitted: {q(vb)}; '
          f'mean shift {np.median(s1):+.2f} / {np.median(sb):+.2f} sd')
    print(f'  whole fuel: corr {cw:+.3f}; variance controlled / own, beta = 1: {w1[0]:.3f}; '
          f'beta cross-fitted: {wb[0]:.3f}; mean shift {ws1[0]:+.2f} / {wsb[0]:+.2f} sd')
    print(f'  prediction: median region 0.35-0.6, whole fuel 0.3-0.5; above 0.85 the adjoint does not see '
          f'production\'s importance')
