"""The field's first angular moment from its own transport (offline gate).

The add-back defect at an outgoing state z = (x, u, E) is
    D(z) = K psi~[Q_F](z) - Q_F(z),
with psi~ the RESOLVE lane transport of the field's source. Its first angular
moment per region is the first-moment elastic kernel applied to the current of
psi~. This gate computes that current with one lane sweep of the loaded field's
emission (resolve_current_on), decodes it onto the long rays' bands, applies a
first-moment elastic table (the band field's elastic table with each outgoing
fine bin weighted by the lab cosine of the stationary-target kinematics), and
evaluates
    A(x, u, E) = 3 / (4 pi) u . Q_1(region(x), E) / (V dE)
on the states of a defect laboratory file (gates/defect_split.py), reporting
the L1 of D - s A (s = 1 and the least-squares s) against D and against the
leave-one-out P1 fit of D on the same points.

    RMC_MODERATOR=water RMC_DT_NSUB=1 python gates/p1_field_lab.py WORK RESOLVE_DIR FIELD_DIR LAB.npz [--rays N]
"""
import argparse
import os
import pickle
import sys
from pathlib import Path

import h5py
import numpy as np
import scipy.sparse as sp

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import band_field as bfm  # noqa: E402
import resolve_lo as rlo  # noqa: E402
from mg import FINE  # noqa: E402


def mu_lab(A, mu_cm):
    return (1.0 + A * mu_cm) / np.sqrt(1.0 + A * A + 2.0 * A * mu_cm)


def elastic_bins_p1(cdf, A, E, fine, chunk=4000, order=1):
    """As band_field.elastic_bins, with each outgoing bin's probability
    weighted by the lab cosine at the bin's centre-of-mass midpoint (order 1)
    or by its second Legendre polynomial (order 2)."""
    alpha = ((A - 1.0) / (A + 1.0)) ** 2
    nF = fine.size - 1
    R, C, P = [], [], []
    for c0 in range(0, E.size, chunk):
        Ec = E[c0:c0 + chunk]
        lo = alpha * Ec
        jl = np.searchsorted(fine, lo, side='right')
        jh = np.searchsorted(fine, Ec, side='left')
        n_in = np.maximum(jh - jl, 0)
        npts = n_in + 2
        start = np.concatenate([[0], np.cumsum(npts)[:-1]])
        tot = int(npts.sum())
        owner = np.repeat(np.arange(Ec.size), npts)
        pos = np.arange(tot) - start[owner]
        Ep = np.where(pos == 0, lo[owner],
                      np.where(pos == npts[owner] - 1, Ec[owner],
                               fine[np.minimum(jl[owner] + pos - 1, nF)]))
        mu = np.clip((2.0 * Ep / Ec[owner] - 1.0 - alpha) / (1.0 - alpha), -1.0, 1.0)
        ia, r = cdf.index(Ec)
        F = cdf(ia[owner], r[owner], mu)
        dF = np.diff(F)
        mid = 0.5 * (mu[1:] + mu[:-1])
        keep = np.diff(owner) == 0
        own = owner[:-1][keep]
        bin_ = (jl[own] - 1 + pos[:-1][keep])
        ml = mu_lab(A, mid[keep])
        prob = dF[keep] * (ml if order == 1 else 0.5 * (3.0 * ml * ml - 1.0))
        ok = (bin_ >= 0) & (bin_ < nF) & (prob != 0)
        R.append(own[ok] + c0)
        C.append(bin_[ok])
        P.append(prob[ok])
    return np.concatenate(R), np.concatenate(C), np.concatenate(P)


def k1_tables(rmc, T, mats, grids, info, fine, order=1):
    """First-moment (order 1) or second-moment (order 2) elastic tables
    [L, nF] per (material index, group)."""
    import openmc.data
    import openmc.lib
    lib = openmc.data.DataLibrary.from_xml(os.environ['OPENMC_CROSS_SECTIONS'])
    data, cdfs, K1 = {}, {}, {}
    for mi, mid in mats.items():
        mat = openmc.lib.materials[mid]
        for g, e in grids.items():
            Em = np.sqrt(e[:-1] * e[1:])
            du = np.diff(np.log(e))
            band, mass = info[(mi, g)]['band'], info[(mi, g)]['mass']
            L = mass.size
            K = sp.csr_matrix((L, fine.size - 1))
            for nuc, N in zip(mat.nuclides, mat.densities):
                if nuc not in data:
                    entry = lib.get_by_material(nuc)
                    data[nuc] = openmc.data.IncidentNeutron.from_hdf5(entry['path'])
                    cdfs[nuc] = bfm._AngularCDF(data[nuc])
                d = data[nuc]
                sel = N * bfm._xs_on(d, 2, Em)
                bnd = np.asarray(band, np.int64)
                nF = fine.size - 1
                if d.atomic_weight_ratio < 2.0:
                    # light target: dense accumulation chunk by chunk
                    Kd = np.zeros(L * nF)
                    for c0 in range(0, Em.size, 100):
                        sl = slice(c0, c0 + 100)
                        rows, cols, prob = elastic_bins_p1(cdfs[nuc], d.atomic_weight_ratio, Em[sl], fine,
                                                           chunk=100, order=order)
                        rows = rows + c0
                        Kd += np.bincount(bnd[rows] * nF + cols, weights=sel[rows] * du[rows] * prob,
                                          minlength=L * nF)
                    K = K + sp.csr_matrix(Kd.reshape(L, nF))
                    del Kd
                else:
                    rows, cols, prob = elastic_bins_p1(cdfs[nuc], d.atomic_weight_ratio, Em, fine, order=order)
                    v = sel[rows] * du[rows] * prob
                    K = K + sp.csr_matrix((v, (bnd[rows], cols)), shape=(L, nF))
            K1[(mi, g)] = sp.csr_matrix(K.multiply(1.0 / mass[:, None]))
    return K1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('work')
    ap.add_argument('resolve')
    ap.add_argument('field')
    ap.add_argument('lab')
    ap.add_argument('--rays', type=int, default=4000)
    a = ap.parse_args()
    import openmc.lib.rmc as rmc
    import fine_lifts as fl
    import pipeline
    out = Path(a.lab).with_suffix('.p1.npz')
    w, base, _ = fl.fine_lift_files(a.work, FINE)
    fd = Path(a.field)
    files = dict(base, field=fd / 'rmc_field.h5', lifts=fd / 'rmc_lifts.h5', volumes=fd / 'rmc_volumes.h5')
    with pipeline.ce_session(w.model, w.mesh, Path(a.lab).parent / 'p1_session'):
        rmc.field_load(files['field'], files['lifts'], files['volumes'])
        ctx = bfm.setup(rmc, base, 128, 16)
        bwork = bfm.band_work(base, 128, 16)
        T = bfm.load_tables(rmc, base, ctx, 128, 16, cache=bwork / 'tables.pkl', verbose=False)
        off = bfm.offsets(T)
        with h5py.File(files['volumes']) as f:
            V = f['V_A'][()]
        with open(Path(a.resolve) / 'lo.pkl', 'rb') as fh:
            lo = pickle.load(fh)
        lo.load(rmc, slot=2)
        rmc.resolve_current_on(True)
        ctl, Phi = rlo.control(rmc, lo, files, V, off, n_rays=a.rays)
        J = rmc.resolve_current()
        rmc.resolve_current_on(False)
        R = ctl.shape[0]
        Jb = np.stack([lo.band_flux(J[c].reshape(R, -1), off) for c in range(3)])  # [3, R, NB]
        K1 = k1_tables(rmc, T, T.mats, T.grids, T.info, T.fine)
        rm = ctx['region_mat']
        nF = T.nF
        Q1 = np.zeros((3, R, nF))
        for r in range(R):
            mi = rm[r]
            if mi < 0:
                continue
            for g in range(T.G):
                Kg = K1.get((mi, g))
                if Kg is None:
                    continue
                Lg = Kg.shape[0]
                Q1[:, r, :] += (Kg.T @ Jb[:, r, off[g]:off[g] + Lg].T).T
        fine = T.fine
        np.savez(out, Q1=Q1, fine=fine, V=V, ctl_sum=ctl.sum())
        rmc.field_free()
    # evaluate on the laboratory states
    d = np.load(a.lab)
    D, U, fac, reg, E = d['rawJ'], d['rawuJ'], d['fac'], d['reg'], d['E']
    j = np.clip(np.searchsorted(fine, E, side='right') - 1, 0, fine.size - 2)
    dE = np.diff(fine)[j]
    q1 = Q1[:, reg, j].T / (V[reg] * dE)[:, None]            # [n, 3] per volume, energy
    Aj = 3.0 / (4.0 * np.pi) * np.einsum('nkc,nc->nk', U, q1)  # [n, K]
    # fitted P1 per state (leave-one-out) for comparison
    def loo(X, y):
        c, *_ = np.linalg.lstsq(X, y, rcond=None)
        H = X @ np.linalg.pinv(X.T @ X) @ X.T
        return (y - X @ c) / np.clip(1 - np.diag(H), 1e-6, None)
    tot = sum(fac[i] * np.abs(D[i]).mean() for i in range(len(D)))
    fit = sum(fac[i] * np.abs(loo(U[i], D[i])).mean() for i in range(len(D)))
    s_ls = float((fac[:, None] * D * Aj).sum() / max((fac[:, None] * Aj * Aj).sum(), 1e-300))
    res = {}
    for s in (1.0, s_ls, -1.0):
        res[s] = sum(fac[i] * np.abs(D[i] - s * Aj[i]).mean() for i in range(len(D))) / tot
    # agreement of directions: fitted P1 vector against q1, per state
    b = np.array([np.linalg.lstsq(np.column_stack([np.ones(len(D[i])), U[i]]), D[i], rcond=None)[0][1:]
                  for i in range(len(D))])
    a_ = 3.0 / (4.0 * np.pi) * q1
    cosang = (b * a_).sum(1) / np.maximum(np.linalg.norm(b, axis=1) * np.linalg.norm(a_, axis=1), 1e-300)
    ratio = np.linalg.norm(b, axis=1) / np.maximum(np.linalg.norm(a_, axis=1), 1e-300)
    wgt = fac * np.abs(D).mean(1)
    print('states', len(D))
    print('L1 left: fitted P1 (oracle) %.3f | field current s=1 %.3f, s=-1 %.3f, least-squares s=%.3f %.3f'
          % (fit / tot, res[1.0], res[-1.0], s_ls, res[s_ls]))
    print('weighted mean cosine(fitted P1, field P1) %.3f, weighted median |fit|/|field| %.3f'
          % ((wgt * cosang).sum() / wgt.sum(), float(np.median(ratio[wgt > np.median(wgt)]))))


if __name__ == '__main__':
    main()
