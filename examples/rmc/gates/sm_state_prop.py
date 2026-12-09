"""Add-back state proposal from the second-moment importance (patch 0096).

    python gates/sm_state_prop.py SM_TABLE.npz SHI_TABLE.npz OUT.npz [--smooth W] [--floor F]

The production proposal (shape_importance.py) weights the residual by the root mean square,
over the fuel regions, of a state's one-generation pin-shape sensitivity, on cells of
(radial class, energy bin). The second-moment table g = [(I - F/k_F + Pi)^{-1} - Pi] V of
sm_importance.py is the all-generation shape importance on (field region, energy bin). This
writes, in the format of the production table plus a 'region_table' [R, nE], the mean square
of the relative pin-shape importance (P g)_j / S_j over the pins, estimated without the
tables' noise as the mean of the product of the two independent half-tables, smoothed over
2W+1 energy bins and floored at F times the median of its root. The proposal stays exact for
any table; only the efficiency changes."""
import argparse

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('sm')
ap.add_argument('shi')
ap.add_argument('out')
ap.add_argument('--smooth', type=int, default=1)
ap.add_argument('--floor', type=float, default=0.2)
a = ap.parse_args()
d = np.load(a.sm)
S, Yb = d['S'], float(d['Ybar'])
Q = len(S)
P = (np.eye(Q) - np.outer(S, np.ones(Q))) / Yb
ma = np.einsum('jq,req->rej', P, d['gv_a']) / S
mb = np.einsum('jq,req->rej', P, d['gv_b']) / S
m2 = np.maximum((ma * mb).mean(2), 0.0)
R, nE = m2.shape
sm2 = np.zeros_like(m2)
for j in range(nE):
    sm2[:, j] = m2[:, max(0, j - a.smooth):j + a.smooth + 1].mean(1)
m = np.sqrt(sm2)
fl = a.floor * np.median(m[m > 0])
m = np.maximum(m, fl)
s = dict(np.load(a.shi))
assert np.allclose(s['e_edges'], d['e_edges']), 'energy grids differ'
s['region_table'] = m ** 2
np.savez(a.out, **s)
print(f'region_table [{R}, {nE}], floor {fl:.3e}, max/median {m.max() / np.median(m):.1f}, '
      f'fraction at floor {(m <= fl * 1.0001).mean():.3f}')
