"""Compare POD snapshot sets class by class (round 7: field variants and lattice-control directions).

For each DIR (pod_K.npz from campaign/hpc/pod_snapshots.sh, evaluated twice, R1 and R2), per material
class and CASMO-8 group of the snapshot states:
    mass  : sum |(R1 + R2) / 2| per snapshot, relative to the first DIR's (the residual's absolute mass,
            slightly inflated by noise)
    sig   : the noise-free L2 power sum R1 R2 per snapshot, relative to the first DIR's
    noise : sum |R1 - R2| / sqrt 2 over the class's own sum |(R1 + R2) / 2|
Every set must use the same design seed; the states may differ between sets (the comparison is by class).
    python gates/snapshot_compare.py DIR1 DIR2 ...
"""
import glob
import os
import sys

import numpy as np


def load(D):
    R1, R2, X, G = [], [], [], []
    for p in sorted(glob.glob(os.path.join(D, 'pod_*.npz'))):
        z = np.load(p)
        R1.append(z['R1']); R2.append(z['R2']); X.append(z['x']); G.append(z['grp'])
    if not R1:
        return None
    x = np.concatenate(X)
    return dict(R1=np.concatenate(R1), R2=np.concatenate(R2), mod=np.hypot(x[:, 0], x[:, 1]) >= 0.4096,
                g=np.concatenate(G))


sets = [(os.path.basename(os.path.normpath(D)), load(D)) for D in sys.argv[1:]]
sets = [(n, s) for n, s in sets if s is not None]
print('sets: ' + ', '.join(f'{n} ({len(s["g"])} snapshots)' for n, s in sets))
ref = sets[0][1]


def stat(s, sel):
    a, b = s['R1'][sel], s['R2'][sel]
    m = np.abs(0.5 * (a + b)).sum(1)
    return m.mean(), (a * b).sum(1).mean(), np.abs(a - b).sum() / np.sqrt(2) / max(m.sum(), 1e-300), sel.sum()


tot_ref = np.abs(0.5 * (ref['R1'] + ref['R2'])).sum(1).mean()
print(f"{'class':9s} " + ' '.join(f'{n[:18]:>26s}' for n, _ in sets))
print(f"{'':9s} " + ' '.join(f'{"mass  sig  noise   n":>26s}' for _ in sets))
for c in (True, False):
    for g in range(8):
        cells = []
        r0 = None
        for n, s in sets:
            sel = (s['mod'] == c) & (s['g'] == g)
            if sel.sum() < 5:
                cells.append(f'{"-":>26s}')
                continue
            m, p, nz, k = stat(s, sel)
            if r0 is None:
                r0 = (m, p)
            cells.append(f'{m / r0[0]:6.3f} {p / r0[1]:5.2f} {nz:5.2f} {k:5d}   ')
        if r0 is not None:
            print(f'{("mod" if c else "fuel") + f" g{g}":9s} ' + ' '.join(cells))
print('mass per snapshot, all classes, relative to the first set: ' +
      ', '.join(f'{n} {np.abs(0.5 * (s["R1"] + s["R2"])).sum(1).mean() / tot_ref:.3f}' for n, s in sets))
