"""Reduced-basis (POD) representation laboratory for the production residual (gates/pod_defect_g30.py).

For each material class (fuel / moderator) and field group, the snapshots are split 2-fold. A basis
is built from the training half by an SVD of the weighted snapshot matrix (snapshot weight = the
state's proposal factor f, point weight = importance), and every test snapshot is represented in it
with coefficients fitted on half of its design points (evaluation R1). The representation error is
the weighted mean |R2 - fit| on the other half of the points (R2 is an independent line evaluation,
so line noise is neither fitted nor hidden). Baselines on the same points:
    floor   : |R2| (the current field: its residual is left as is)
    const   : one coefficient per snapshot (region and group)
    pointE  : one coefficient per design energy (unlimited energy resolution, isotropic and flat)
    pod m   : m basis modes
    noise   : |R1 - R2| / sqrt 2 (line noise of one evaluation)
Weights: 'flat' (every point equal) and 'capture' (the coarse capture injection importance |g| of the
empirical linear model at each point's cell, when an iid HPC pack is given).

    python gates/pod_defect_analyze.py SNAP.npz=HYB_DUMP_001.npz [...] [--iid HPC_IID_PACK.npz]

Several snapshot files (independent runs with the same POD_DESIGN_SEED) are pooled.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cells  # noqa: E402

args = sys.argv[1:]
iid = None
if '--iid' in args:
    i_ = args.index('--iid')
    iid = args[i_ + 1]
    args = args[:i_] + args[i_ + 2:]
parts = []
for a_ in args:
    sp_, dp_ = a_.split('=') if '=' in a_ else (a_, '-')
    z = dict(np.load(sp_))
    z['f'] = 1.0 / np.load(dp_)['dens'][z['sel']] if dp_ != '-' else np.ones(len(z['sel']))
    parts.append(z)
d = {k: np.concatenate([z[k] for z in parts]) for k in ('R1', 'R2', 'Xd', 'Ed', 'x', 'grp', 'f')}
d['shape'] = parts[0]['shape']
f = d['f']
R1, R2, Xd, Ed = d['R1'], d['R2'], d['Xd'], d['Ed']
n, P = R1.shape
rad = np.hypot(d['x'][:, 0], d['x'][:, 1])
mat = (rad >= 0.4096).astype(int)
NX, ND, NE = d['shape']
eidx = np.tile(np.arange(NE), NX * ND)
weights = {'flat': np.ones((n, P))}
if iid:
    import hpc_control as hc
    import impulse_control as ic
    import openloop_model as om
    M = om.fit(hc.runs_of(iid)[0])
    g = np.abs(ic.impulse(M, T=120).mean(0))
    cid = cells.index(Xd.reshape(-1, 3), Ed.ravel(), np.zeros(n * P, int)).reshape(n, P)
    weights['capture'] = g[cid] / g[cid].mean()
MODES = [1, 2, 4, 8, 16, 32, 64]
rng = np.random.default_rng(3)
half = np.zeros(P, bool)
half[rng.choice(P, P // 2, replace=False)] = True       # fit points; the rest are test points


def wfit(B, y, w):
    """Weighted least-squares coefficients of y on the columns of B."""
    sw = np.sqrt(w)
    c, *_ = np.linalg.lstsq(B * sw[:, None], y * sw, rcond=None)
    return B @ c


for wname, W in weights.items():
    tot = {k: 0.0 for k in ['floor', 'const', 'pointE', 'noise'] + [f'pod{m}' for m in MODES]}
    part = {}
    for mc in (0, 1):
        for g in np.unique(d['grp']):
            idx = np.flatnonzero((mat == mc) & (d['grp'] == g))
            if len(idx) < 6:
                continue
            folds = [idx[::2], idx[1::2]]
            acc = {k: 0.0 for k in tot}
            for k_ in (0, 1):
                tr, te = folds[k_], folds[1 - k_]
                S = 0.5 * (R1[tr] + R2[tr])
                A = S * np.sqrt(f[tr])[:, None] * np.sqrt(W[tr])
                _, _, Vt = np.linalg.svd(A, full_matrices=False)
                for i in te:
                    w = W[i]
                    t, fp = ~half, half
                    sc = f[i] / t.sum()
                    acc['floor'] += sc * (w[t] * np.abs(R2[i, t])).sum()
                    acc['noise'] += sc * (w[t] * np.abs(R1[i, t] - R2[i, t])).sum() / np.sqrt(2)
                    acc['const'] += sc * (w[t] * np.abs(R2[i, t] - np.average(R1[i, fp], weights=w[fp]))).sum()
                    pe = np.zeros(P)
                    for e in range(NE):
                        m_ = (eidx == e)
                        pe[m_] = np.average(R1[i, m_ & fp], weights=w[m_ & fp]) if (m_ & fp).any() else 0.0
                    acc['pointE'] += sc * (w[t] * np.abs(R2[i, t] - pe[t])).sum()
                    for m in MODES:
                        mm = min(m, Vt.shape[0], fp.sum() - 1)
                        B = Vt[:mm].T / np.sqrt(w)[:, None]          # basis in unweighted point values
                        pred = np.zeros(P)
                        sw = np.sqrt(w[fp])
                        c, *_ = np.linalg.lstsq(B[fp] * sw[:, None], R1[i, fp] * sw, rcond=None)
                        pred = B @ c
                        acc[f'pod{m}'] += sc * (w[t] * np.abs(R2[i, t] - pred[t])).sum()
            for k in tot:
                tot[k] += acc[k]
            part[(mc, g)] = (len(idx), acc)
    print(f'\n== weight: {wname} ==  (totals relative to the floor; noise = line noise of one evaluation)')
    fl = tot['floor']
    print('  all       ' + '  '.join(f'{k} {tot[k] / fl:.3f}' for k in tot))
    for (mc, g), (nn, acc) in sorted(part.items()):
        print(f"  {'fuel' if mc == 0 else 'mod '} g{g} n{nn:3d} share {acc['floor'] / fl:.3f}  " +
              '  '.join(f'{k} {acc[k] / max(acc["floor"], 1e-300):.2f}' for k in acc if k != 'floor'))
