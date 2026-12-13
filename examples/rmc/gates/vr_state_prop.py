"""Add-back state proposal from the variational trial importance (patch 0097).

    python gates/vr_state_prop.py U.npz SHI_TABLE.npz OUT.npz [--floor F]

Writes the production proposal table's format with a 'region_table' [R, nE] holding the
second moment of the low-order importance over directions, E_Omega u^2 = H^2 + |u1|^2 / 3,
on the field group that contains each proposal energy bin, floored at F times the median
of its root. The proposal |r| sqrt(E_Omega u^2) replaces the shape importance."""
import argparse

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('U')
ap.add_argument('shi')
ap.add_argument('out')
ap.add_argument('--floor', type=float, default=0.1)
a = ap.parse_args()
d = np.load(a.U)
U, ge = d['U'], d['edges']
s = dict(np.load(a.shi))
e = s['e_edges']
mid = np.sqrt(np.maximum(e[:-1], 1e-6) * e[1:])
g = np.clip(np.searchsorted(ge, mid, side='right') - 1, 0, U.shape[1] - 1)
m2 = U[:, g, 0] ** 2 + (U[:, g, 1:] ** 2).sum(2) / 3.0
m = np.sqrt(m2)
fl = a.floor * np.median(m[m > 0])
m = np.maximum(m, fl)
s['region_table'] = m ** 2
np.savez(a.out, **s)
print(f'region_table {m.shape}, floor {fl:.3e}, max/median {m.max() / np.median(m):.1f}, '
      f'at floor {(m <= fl * 1.0001).mean():.3f}')
