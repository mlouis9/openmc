"""Offline lab of an injection control A for the add-back: from dumped states
(r, u, E, D, density), fit A(x, E, u) = (1/E) sum_k c_k(cell) b_k(u') on cells of
(radial bin, azimuth class, lethargy bin), u' the direction in the local
cylindrical frame (e_rho, e_phi, e_z), basis b real harmonics up to order L.
Cross-validated by generation parity: fit on even, score on odd (and swap).
Reports the injection L1 sum |D - A| / dens against sum |D| / dens and the
weighted second moment, by band and material, and the mass of A (int |A|)."""
import glob, sys
import numpy as np

pref = sys.argv[1]
L = int(sys.argv[2]) if len(sys.argv) > 2 else 2
npd = float(sys.argv[3]) if len(sys.argv) > 3 else 10.0     # lethargy bins per decade
nrad = int(sys.argv[4]) if len(sys.argv) > 4 else 12
skip = 3
RF, PITCH = 0.4096, float(sys.argv[5]) if len(sys.argv) > 5 else 1.26
files = sorted(glob.glob(pref + '_*.npz'))[skip:]
G = [dict(np.load(f)) for f in files]
print(f'{len(G)} generations, {sum(len(g["D"]) for g in G)} states')


def frame(r, u):
    rho = np.hypot(r[:, 0], r[:, 1]) + 1e-12
    er = np.column_stack([r[:, 0] / rho, r[:, 1] / rho])
    ur = u[:, 0] * er[:, 0] + u[:, 1] * er[:, 1]
    up = -u[:, 0] * er[:, 1] + u[:, 1] * er[:, 0]
    return rho, ur, up, u[:, 2]


def basis(x, y, z, L):
    c = [np.ones_like(x)]
    if L >= 1:
        c += [x, y, z]
    if L >= 2:
        c += [x * y, y * z, z * x, x * x - y * y, 3 * z * z - 1]
    if L >= 3:
        c += [x * (x * x - 3 * y * y), y * (3 * x * x - y * y), z * (x * x - y * y), x * y * z,
              x * (5 * z * z - 1), y * (5 * z * z - 1), z * (5 * z * z - 3)]
    return np.column_stack(c)


redges = np.concatenate([np.linspace(0, RF, nrad // 3 + 1)[:-1], np.linspace(RF, PITCH / np.sqrt(2) + 1e-6, nrad - nrad // 3 + 1)])
ne = int(round(npd * np.log10(2e7 / 1e-5)))
eedges = np.logspace(-5, np.log10(2e7), ne + 1)


def cells(g):
    rho, ur, up, uz = frame(g['r'], g['u'])
    ph = np.mod(np.arctan2(g['r'][:, 1], g['r'][:, 0]), np.pi / 2)
    ph = np.minimum(ph, np.pi / 2 - ph)                # 0..pi/4: side .. corner
    az = (ph > np.pi / 8).astype(int)
    ir = np.clip(np.searchsorted(redges, rho, side='right') - 1, 0, len(redges) - 2)
    ie = np.clip(np.searchsorted(eedges, g['E'], side='right') - 1, 0, ne - 1)
    cid = (ir * 2 + az) * ne + ie
    return cid, basis(ur, up, uz, L)


def prep(gs):
    C, B, y, wt, E, D, dn, fu = [], [], [], [], [], [], [], []
    for g in gs:
        ok = np.isfinite(g['dens']) & (g['dens'] > 0)
        g = {k: v[ok] for k, v in g.items()}
        cid, b = cells(g)
        C.append(cid); B.append(b); D.append(g['D']); dn.append(g['dens']); E.append(g['E'])
        fu.append(np.hypot(g['r'][:, 0], g['r'][:, 1]) < RF)
    return [np.concatenate(v) for v in (C, B, D, dn, E, fu)]


def fit(C, B, D, dn, E, lam=1e-3):
    # weighted LS per cell of E*D on the basis, weights 1/dens^2 (injection variance)
    K = B.shape[1]
    w = 1.0 / dn ** 2
    y = E * D
    coef = {}
    order = np.argsort(C)
    Cs = C[order]
    bounds = np.flatnonzero(np.diff(Cs)) + 1
    for idx in np.split(order, bounds):
        if len(idx) < 3 * K:
            continue
        Bw = B[idx] * w[idx, None]
        M = B[idx].T @ Bw
        rhs = Bw.T @ y[idx]
        reg = lam * np.trace(M) / K
        coef[C[idx[0]]] = np.linalg.solve(M + reg * np.eye(K), rhs)
    return coef


def apply(coef, C, B, E):
    A = np.zeros(len(C))
    for c, v in coef.items():
        m = C == c
        A[m] = (B[m] @ v) / E[m]
    return A


half = [G[0::2], G[1::2]]
tot = dict(b=0, a=0, b2=0, a2=0)
bands = [(1e-5, 1), (1, 1e3), (1e3, 1e5), (1e5, 2e7)]
byb = np.zeros((2, 4, 2))
for h in (0, 1):
    Cf, Bf, Df, dnf, Ef, fuf = prep(half[h])
    coef = fit(Cf, Bf, Df, dnf, Ef)
    Ce, Be, De, dne, Ee, fue = prep(half[1 - h])
    A = apply(coef, Ce, Be, Ee)
    tot['b'] += np.abs(De / dne).sum(); tot['a'] += np.abs((De - A) / dne).sum()
    tot['b2'] += ((De / dne) ** 2).sum(); tot['a2'] += (((De - A) / dne) ** 2).sum()
    for bi, (lo, hi) in enumerate(bands):
        for mi, msk in enumerate((fue, ~fue)):
            s = (Ee >= lo) & (Ee < hi) & msk
            byb[mi, bi, 0] += np.abs(De[s] / dne[s]).sum(); byb[mi, bi, 1] += np.abs((De[s] - A[s]) / dne[s]).sum()
print(f'L={L} bins/decade {npd} radial {nrad}: injection L1 ratio {tot["a"]/tot["b"]:.3f}, second moment ratio {tot["a2"]/tot["b2"]:.3f}')
for mi, mn in enumerate(('fuel', 'mod')):
    print('  %-4s ' % mn + '  '.join('%s: %.3f->%.3f' % (lo, byb[mi, bi, 0] / (tot['b']), byb[mi, bi, 1] / tot['b'])
                                       for bi, (lo, hi) in enumerate(bands)))
