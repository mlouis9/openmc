"""Within-region gradient share of the residual (Volume III, test G1) on POD snapshots.

Per material class x group, each field region's snapshots (the snapshot's `reg`, a 28x28 mesh cell) are centred
on the region's mean residual and mean position; the radial offset d = (x - x_k).x_k/|x_k| is the gradient's
coordinate. With a gradient vector a over the design states shared within each of B radial bands, the noise-free
explained power is (sum d R1).(sum d R2) / sum d^2 per band, divided by the noise-free within-region power
sum R1.R2 (R1, R2 are independent evaluations, so their products carry no evaluator noise). A gradient
that explained nothing would still score about B / (within-region degrees of freedom), printed as chance.
Also printed: the within-region share of the class's noise-free residual power (the rest is region-mean shape).
    python gates/region_gradient.py DIR [DIR ...]
"""
import glob
import sys

import numpy as np

CLASSES = [('mod thermal 0-0.058 eV', True, 0), ('mod 4 eV-5.5 keV', True, 5), ('mod 5.5 keV-0.8 MeV', True, 6),
           ('fuel 4 eV-5.5 keV', False, 5)]
for D in sys.argv[1:]:
    Z = [np.load(p) for p in sorted(glob.glob(f'{D}/pod_*.npz'))]
    R1, R2, x, g, reg = [np.concatenate([z[k] for z in Z]) for k in ('R1', 'R2', 'x', 'grp', 'reg')]
    mod = np.hypot(x[:, 0], x[:, 1]) >= 0.4096
    print(f'{D}: {len(g)} snapshots')
    for name, c, gg in CLASSES:
        s = np.where((mod == c) & (g == gg))[0]
        Y1, Y2, dr, rr, Pall, dof = [], [], [], [], 0.0, 0
        for k in np.unique(reg[s]):
            i = s[reg[s] == k]
            Pall += (R1[i] * R2[i]).sum()
            if len(i) < 2:
                continue
            xc = x[i, :2].mean(0)
            Y1.append(R1[i] - R1[i].mean(0)); Y2.append(R2[i] - R2[i].mean(0))
            dr.append((x[i, :2] - xc) @ (xc / np.linalg.norm(xc))); rr.append(np.full(len(i), np.linalg.norm(xc)))
            dof += len(i) - 1
        Y1, Y2, dr, rr = map(np.concatenate, (Y1, Y2, dr, rr))
        W = (Y1 * Y2).sum()
        out = []
        for nb in (1, 3):
            e = np.quantile(rr, np.linspace(0, 1, nb + 1)); e[-1] += 1
            ex = 0.0
            for b in range(nb):
                m = (rr >= e[b]) & (rr < e[b + 1]); d = dr[m]
                ex += (d @ Y1[m]) @ (d @ Y2[m]) / (d @ d)
            out.append(f'{nb} band(s) {ex / W:+.3f} (chance {nb / dof:.3f})')
        print(f'  {name:24s} n {len(s):4d} dof {dof:4d}  within-region share {W / Pall:.2f}; gradient share of it: '
              + ', '.join(out))
