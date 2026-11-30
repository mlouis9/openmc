"""Angular orders of the field's defect (offline, from gates/defect_split.py).

For each state the K samples of the J set (positions uniform in the region,
directions isotropic, the state's energy) and of the B set (as J, energies
within the state's fine bin) are fitted by a polynomial in the outgoing
direction of degree L = 0..3, which on the sphere spans the spherical
harmonics of order l <= L (1, 4, 9, 16 functions). The defect left after
the fit is evaluated on J, leave-one-out for fits on J, so that line noise
is not fitted away, and the L1 norms are weighted by the proposal factor.

Usage: python gates/defect_pn.py SPLIT.npz [N_STATES_TOTAL]
"""
import sys

import numpy as np


def basis(u, L):
    x, y, z = u[:, 0], u[:, 1], u[:, 2]
    cols = [np.ones_like(x)]
    if L >= 1:
        cols += [x, y, z]
    if L >= 2:
        cols += [x * y, y * z, z * x, x * x - y * y, 3 * z * z - 1]
    if L >= 3:
        cols += [x * (x * x - 3 * y * y), y * (3 * x * x - y * y), z * (x * x - y * y), x * y * z,
                 x * (5 * z * z - 1), y * (5 * z * z - 1), z * (5 * z * z - 3)]
    return np.column_stack(cols)


def basis_ls(u, xi, L):
    B = basis(u, L)
    return np.column_stack([B, B * xi[:, :1], B * xi[:, 1:2]])


def loo_X(X, a):
    c, *_ = np.linalg.lstsq(X, a, rcond=None)
    H = X @ np.linalg.pinv(X.T @ X) @ X.T
    return (a - X @ c) / np.clip(1.0 - np.diag(H), 1e-6, None)


def fit(u, a, L):
    c, *_ = np.linalg.lstsq(basis(u, L), a, rcond=None)
    return c


def loo(u, a, L):
    X = basis(u, L)
    # leave-one-out residuals of least squares: e_i / (1 - h_ii)
    c, *_ = np.linalg.lstsq(X, a, rcond=None)
    H = X @ np.linalg.pinv(X.T @ X) @ X.T
    e = a - X @ c
    return e / np.clip(1.0 - np.diag(H), 1e-6, None)


def main(path, ntot=2000):
    d = np.load(path)
    aJ, uJ, aB, uB, f = d['rawJ'], d['rawuJ'], d['rawB'], d['rawuB'], d['fac']
    E, rad = d['E'], d['rad']
    n = len(E)
    sc = float(ntot) / n
    rows = {}
    rows['floor'] = np.array([np.abs(aJ[j]).mean() * f[j] for j in range(n)])
    for L in range(4):
        rows['point P%d' % L] = np.array([np.abs(loo(uJ[j], aJ[j], L)).mean() * f[j] for j in range(n)])
        rows['bin P%d' % L] = np.array([np.abs(aJ[j] - basis(uJ[j], L) @ fit(uB[j], aB[j], L)).mean() * f[j]
                                        for j in range(n)])
    keys_x = []
    if 'rawxJ' in d:
        xJ = d['rawxJ']
        for L in range(3):
            k = 'pt LSxP%d' % L
            keys_x.append(k)
            rows[k] = np.array([np.abs(loo_X(basis_ls(uJ[j], xJ[j][:, :2] - xJ[j][:, :2].mean(0), L), aJ[j])).mean() * f[j]
                                for j in range(n)])
    if 'rawG' in d:
        aG, uG, xG, QG, QJ = d['rawG'], d['rawuG'], d['rawxG'], d['rawQG'], d['rawQJ']
        for L in range(3):
            for ls in (False, True):
                k = 'grp %sP%d' % ('LSx' if ls else '', L)
                keys_x.append(k)
                vals = []
                for j in range(n):
                    cg = xG[j][:, :2].mean(0)
                    XG = (basis_ls(uG[j], xG[j][:, :2] - cg, L) if ls else basis(uG[j], L)) * QG[j][:, None]
                    XJ = (basis_ls(uJ[j], xJ[j][:, :2] - cg, L) if ls else basis(uJ[j], L)) * QJ[j][:, None]
                    c, *_ = np.linalg.lstsq(XG, aG[j], rcond=None)
                    vals.append(np.abs(aJ[j] - XJ @ c).mean() * f[j])
                rows[k] = np.array(vals)
    noise = np.abs(d['rawA'][:, 0] - d['rawA'][:, 1]) / np.sqrt(2.0) * f
    rows['line noise'] = noise
    groups = [('all', np.ones(n, bool))]
    for nm, z in (('fuel', rad < 0.4096), ('mod', rad >= 0.4096)):
        for lo, hi in ((0, 1), (1, 1e3), (1e3, 1e5), (1e5, 2e7)):
            groups.append(('%s %g-%g eV' % (nm, lo, hi), z & (E >= lo) & (E < hi)))
    keys = ['floor', 'bin P0', 'bin P1', 'bin P2', 'bin P3', 'point P0', 'point P1', 'point P2', 'point P3'] + keys_x + ['line noise']
    print('%-12s' % 'quantity' + ''.join('%11s' % g[0][:11] for g in groups if g[1].sum()))
    for k in keys:
        print('%-12s' % k + ''.join('%11.3f' % (rows[k][s].sum() * sc) for _, s in groups if s.sum()))
    print('%-12s' % 'share' + ''.join('%11.3f' % (rows['floor'][s].sum() / rows['floor'].sum()) for _, s in groups if s.sum()))
    print('%-12s' % 'n states' + ''.join('%11d' % s.sum() for _, s in groups if s.sum()))


if __name__ == '__main__':
    main(sys.argv[1], *(int(a) for a in sys.argv[2:]))
