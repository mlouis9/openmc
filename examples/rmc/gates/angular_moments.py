"""Angular-moment decomposition of production residual snapshots (Vol. II, Ch. 1).

Each round-4 snapshot (gates/pod_defect_g30.py) holds the residual at NX positions x ND local-frame
directions x NE energies within one CASMO-8 group, evaluated twice (R1, R2). At each (position,
energy) the ND = 12 values over directions are split into nested real-harmonic subspaces
(l = 0; l = 1: radial, tangential, axial; l = 2: five quadratics; the 3-dimensional remainder).
Signal power per subspace is estimated without noise bias as sum (P R1).(P R2); noise power from
(R1 - R2)^2 / 2. Also reported: the pairable-mass shares within one direction and within one energy
(gate B2), and the L1 mass left after removing l <= L from the mean of the two evaluations.

    python3 angular_moments.py DIR [DIR ...]
"""
import glob
import os
import sys

import numpy as np


def fib_local(n):
    k = np.arange(n) + 0.5
    c = 1 - 2 * k / n
    ph = np.pi * (1 + 5 ** 0.5) * k
    s = np.sqrt(1 - c ** 2)
    return np.column_stack([s * np.cos(ph), s * np.sin(ph), c])


rows = []
for D in sys.argv[1:]:
    for p in sorted(glob.glob(os.path.join(D, 'pod_*.npz'))):
        k = os.path.basename(p)[4:-4]
        h = os.path.join(D, f'hd_{k}_001.npz')
        z = np.load(p)
        f = 1.0 / np.load(h)['dens'][z['sel']] if os.path.exists(h) else np.ones(len(z['sel']))
        NX, ND, NE = z['shape']
        R1 = z['R1'].reshape(len(f), NX, ND, NE)
        R2 = z['R2'].reshape(len(f), NX, ND, NE)
        mat = (np.hypot(z['x'][:, 0], z['x'][:, 1]) >= 0.4096).astype(int)
        rows.append((R1, R2, f, mat, z['grp'], z['GE']))
R1 = np.concatenate([r[0] for r in rows]); R2 = np.concatenate([r[1] for r in rows])
f = np.concatenate([r[2] for r in rows]); mat = np.concatenate([r[3] for r in rows])
grp = np.concatenate([r[4] for r in rows]); GE = rows[0][5]
n, NX, ND, NE = R1.shape
d = fib_local(ND)
a, b, c = d[:, 0], d[:, 1], d[:, 2]
X = np.column_stack([np.ones(ND), a, b, c, a * b, b * c, a * c, a * a - b * b, 3 * c * c - 1])
Qf, _ = np.linalg.qr(np.column_stack([X, np.eye(ND)]))           # nested orthonormal basis of R^12
Qf = Qf[:, :ND]
blocks = {"l=0": slice(0, 1), "l=1": slice(1, 4), "l=2": slice(4, 9), "rest": slice(9, ND)}
C1 = np.einsum('dk,nxde->nxke', Qf, R1)                          # coefficients (n, x, 12, e)
C2 = np.einsum('dk,nxde->nxke', Qf, R2)
Rm = 0.5 * (R1 + R2)
Cm = 0.5 * (C1 + C2)
print(f"{n} snapshots, {NX} positions, {ND} directions x {NE} energies\n")
hdr = f"{'class':5s} {'group (eV)':>20s} {'mass':>6s} | {'signal power by angular order':^34s} | {'noise/signal':>12s} | {'pairable share':^17s} | {'L1 left after removing l<=':^24s}"
print(hdr)
print(f"{'':5s} {'':>20s} {'':>6s} | {'l=0':>7s} {'l=1':>7s} {'l=2':>7s} {'rest':>8s} | {'(power)':>12s} | {'same dir':>8s} {'same E':>8s} | {'0':>7s} {'1':>7s} {'2':>7s}")
tot = (f[:, None, None, None] * np.abs(Rm)).sum()
out = {}
for cl, cn in ((0, 'fuel'), (1, 'mod')):
    for g in np.unique(grp):
        s = (mat == cl) & (grp == g)
        if s.sum() < 5:
            continue
        w = f[s][:, None, None]
        c1, c2, cm = C1[s], C2[s], Cm[s]
        pw = {k: float((w * (c1[:, :, sl, :] * c2[:, :, sl, :]).sum(2)).sum()) for k, sl in blocks.items()}
        sig = sum(pw.values())
        noise = float((w * (((R1[s] - R2[s]) ** 2).sum(2) / 2)).sum())     # per-evaluation noise power
        r = Rm[s]
        rp, rn = np.clip(r, 0, None), np.clip(-r, 0, None)
        wx = f[s][:, None]
        pair_all = (wx * np.minimum(rp.sum((2, 3)), rn.sum((2, 3)))).sum()
        same_dir = (wx * np.minimum(rp.sum(3), rn.sum(3)).sum(2)).sum()
        same_E = (wx * np.minimum(rp.sum(2), rn.sum(2)).sum(2)).sum()
        mass = (f[s][:, None, None, None] * np.abs(r)).sum()
        left = []
        for L in (1, 4, 9):
            proj = np.einsum('dk,nxke->nxde', Qf[:, :L], cm[:, :, :L, :])
            left.append(float((f[s][:, None, None, None] * np.abs(r - proj)).sum() / mass))
        lo, hi = GE[g], GE[g + 1]
        key = f"{cn} {lo:g}-{hi:g}"
        out[key] = dict(mass=mass / tot, power={k: v / sig for k, v in pw.items()}, noise_over_signal=noise / sig,
                        same_dir=same_dir / pair_all, same_E=same_E / pair_all, l1_left=left, n=int(s.sum()))
        print(f"{cn:5s} {lo:9.3g}-{hi:<10.3g} {mass / tot:6.3f} | {pw['l=0'] / sig:7.3f} {pw['l=1'] / sig:7.3f} "
              f"{pw['l=2'] / sig:7.3f} {pw['rest'] / sig:8.3f} | {noise / sig:12.3f} | {same_dir / pair_all:8.2f} "
              f"{same_E / pair_all:8.2f} | {left[0]:7.3f} {left[1]:7.3f} {left[2]:7.3f}")
# radial vs tangential vs axial split of l=1 power in the epithermal moderator
for cl, cn in ((1, 'mod'), (0, 'fuel')):
    for g in np.unique(grp):
        s = (mat == cl) & (grp == g)
        if s.sum() < 5 or not (4.0 <= GE[g] < 5.6e3 or GE[g] == 4.0):
            continue
        w = f[s][:, None, None]
        comp = [float((w * C1[s][:, :, k, :] * C2[s][:, :, k, :]).sum()) for k in (1, 2, 3)]
        print(f"\n{cn} {GE[g]:g}-{GE[g+1]:g} eV, l=1 power by axis (radial, tangential, axial):",
              ", ".join(f"{v / sum(comp):.3f}" for v in comp))
import json
json.dump(out, open(os.environ.get('OUT', 'angular_moments.json'), 'w'), indent=1)
