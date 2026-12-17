"""Same-point pairing ceiling of the production residual (book Ch. 8, Track C1) from POD snapshots.

Each POD snapshot (gates/pod_defect_g30.py) evaluates the residual at NX positions x NE energies x ND
local-frame directions within one field group, twice (R1, R2: independent line evaluations). A
same-point paired injection draws (+,-) pairs at one position from the residual over the outgoing
(E, Omega) there and injects only the unmatched excess alone, so with an importance that is flat across
one position's points its injected absolute mass falls from sum|r| to |sum r| per position.

Reported per material class and field group, weighted by the state's proposal factor f:
    L1 gain (one evaluation)  : sum_x sum_i |R1| / sum_x |sum_i R1|   (what a paired add-back built on one
                                noisy evaluation would realize; evaluator noise is part of the weight)
    L1 gain (mean of two)     : the same with (R1+R2)/2 (less noise, closer to the true residual)
    DC share (unbiased)       : sum_x (sum_i R1)(sum_i R2) / (P sum_x sum_i R1 R2), the fraction of the
                                residual's power at a position that is one-signed (1 = no pairing gain)
The injection-variance gain of pairing is at most the square of the L1 gain; importance variation across a
position's points lowers it further, so these are ceilings. Pairing is restricted to one field group here
(the design's energies), so cross-group cancellation at a position is not counted.

    python gates/samepoint_pairing.py DIR [DIR ...]      (DIR holds pod_K.npz and hd_K_001.npz)
"""
import glob
import os
import sys

import numpy as np

rows = []
for D in sys.argv[1:]:
    for p in sorted(glob.glob(os.path.join(D, 'pod_*.npz'))):
        k = os.path.basename(p)[4:-4]
        h = os.path.join(D, f'hd_{k}_001.npz')
        z = np.load(p)
        f = 1.0 / np.load(h)['dens'][z['sel']] if os.path.exists(h) else np.ones(len(z['sel']))
        NX, ND, NE = z['shape']
        R1 = z['R1'].reshape(len(f), NX, ND * NE)
        R2 = z['R2'].reshape(len(f), NX, ND * NE)
        mat = (np.hypot(z['x'][:, 0], z['x'][:, 1]) >= 0.4096).astype(int)
        rows.append((R1, R2, f, mat, z['grp'], z['GE']))
R1 = np.concatenate([r[0] for r in rows]); R2 = np.concatenate([r[1] for r in rows])
f = np.concatenate([r[2] for r in rows]); mat = np.concatenate([r[3] for r in rows])
grp = np.concatenate([r[4] for r in rows]); GE = rows[0][5]
P = R1.shape[2]


def stats(sel):
    w = f[sel][:, None]
    a, b = R1[sel], R2[sel]
    m = 0.5 * (a + b)
    g1 = (w * np.abs(a).sum(2)).sum() / (w * np.abs(a.sum(2))).sum()
    gm = (w * np.abs(m).sum(2)).sum() / (w * np.abs(m.sum(2))).sum()
    dc = (w * a.sum(2) * b.sum(2)).sum() / (P * (w * (a * b).sum(2)).sum())
    mass = (w * np.abs(a).sum(2)).sum()
    return g1, gm, dc, mass


tot = stats(np.ones(len(f), bool))[3]
print(f'{len(f)} snapshots, {P} points per position\n')
print(f"{'class':5s} {'group (eV)':>22s} {'n':>5s} {'mass share':>10s} {'L1 gain R1':>10s} "
      f"{'L1 gain mean':>12s} {'DC share':>9s}")
for c, cn in ((0, 'fuel'), (1, 'mod')):
    for g in np.unique(grp):
        s = (mat == c) & (grp == g)
        if s.sum() < 5:
            continue
        g1, gm, dc, ms = stats(s)
        lo, hi = GE[g], GE[g + 1] if g + 1 < len(GE) else np.nan
        print(f'{cn:5s} {lo:10.3g}-{hi:<11.3g} {s.sum():5d} {ms / tot:10.3f} {g1:10.2f} {gm:12.2f} {dc:9.3f}')
g1, gm, dc, _ = stats(np.ones(len(f), bool))
print(f"{'all':5s} {'':22s} {len(f):5d} {1:10.3f} {g1:10.2f} {gm:12.2f} {dc:9.3f}")


# ---- importance-weighted injection second moment (needs an iid HPC pack for the capture importance) ----
if os.environ.get('PAIR_IID'):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    import cells
    import hpc_control as hc
    import impulse_control as ic
    import openloop_model as om
    Xd = np.concatenate([np.load(p)['Xd'] for D in sys.argv[1:] for p in sorted(glob.glob(os.path.join(D, 'pod_*.npz')))])
    Ed = np.concatenate([np.load(p)['Ed'] for D in sys.argv[1:] for p in sorted(glob.glob(os.path.join(D, 'pod_*.npz')))])
    M = om.fit(hc.runs_of(os.environ['PAIR_IID'])[0])
    gimp = ic.impulse(M, T=120).mean(0)                       # signed capture injection importance per cell
    n_ = len(f)
    cid = cells.index(Xd.reshape(-1, 3), Ed.ravel(), np.zeros(Xd.shape[0] * Xd.shape[1], int))
    G = gimp[cid].reshape(R1.shape)
    E3 = Ed.reshape(R1.shape)

    def paired_second_moment(r, g, key):
        """Injection second moment per unit of the position's absolute mass A=sum|r|, for
        unpaired (A * sum |r| g^2) and monotone-coupled pairs (sorted by key) plus the excess."""
        A = np.abs(r).sum()
        un = A * (np.abs(r) * g ** 2).sum()
        pos, neg = r > 0, r < 0
        mp, mn = r[pos].sum(), -r[neg].sum()
        m = min(mp, mn)
        if m <= 0:
            return un, un
        # quantile coupling of the matched mass m (each side scaled to m) in the order of key
        def q(mask, mass):
            o = np.argsort(key[mask]); w = np.abs(r[mask])[o] * (m / mass); return np.cumsum(w), g[mask][o]
        cp, gp = q(pos, mp); cn, gn = q(neg, mn)
        br = np.union1d(cp, cn); br = br[br <= m * (1 + 1e-12)]
        lo = np.concatenate([[0.0], br[:-1]]); seg = br - lo; mid = 0.5 * (br + lo)
        dg = gp[np.minimum(np.searchsorted(cp, mid), len(gp) - 1)] - gn[np.minimum(np.searchsorted(cn, mid), len(gn) - 1)]
        # excess: the larger side's unmatched mass, injected alone, scaled from its whole side
        ex_side = pos if mp > mn else neg; exm = abs(mp - mn); s = max(mp, mn)
        ex = (np.abs(r[ex_side]) * (exm / s) * g[ex_side] ** 2).sum()
        # total mass injected per position: m (pair count weight) + excess; second moment ~ (m+exm)(m*E dg^2 + ex)
        pa = (m + exm) * ((seg * dg ** 2).sum() + ex)
        return un, pa

    print('\ncapture-importance-weighted injection second moment, unpaired / paired (ratio = gain ceiling)')
    print(f"{'class':5s} {'group (eV)':>22s} {'share of unpaired':>17s} {'gain, lethargy pairs':>21s} {'gain, importance pairs':>23s}")
    res = {}
    for c, cn in ((0, 'fuel'), (1, 'mod')):
        for g_ in np.unique(grp):
            s = np.where((mat == c) & (grp == g_))[0]
            if len(s) < 5:
                continue
            U = PL = PI = 0.0
            for i in s:
                for x in range(R1.shape[1]):
                    r = 0.5 * (R1[i, x] + R2[i, x]) * f[i]
                    u1, p1 = paired_second_moment(r, G[i, x], -np.log(E3[i, x]))
                    _, p2 = paired_second_moment(r, G[i, x], G[i, x])
                    U += u1; PL += p1; PI += p2
            res[(cn, g_)] = (U, PL, PI)
    UT = sum(v[0] for v in res.values())
    for (cn, g_), (U, PL, PI) in res.items():
        lo, hi = GE[g_], GE[g_ + 1] if g_ + 1 < len(GE) else np.nan
        print(f'{cn:5s} {lo:10.3g}-{hi:<11.3g} {U / UT:17.3f} {U / PL:21.2f} {U / PI:23.2f}')
    print(f"{'all':5s} {'':22s} {1:17.3f} {UT / sum(v[1] for v in res.values()):21.2f} "
          f"{UT / sum(v[2] for v in res.values()):23.2f}")
