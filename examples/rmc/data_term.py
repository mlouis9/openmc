"""The data term of the four-term split of the band field's residual,

    T3 = (K - K_low) phi / 4 pi,   Delta K_k(E') = int_k g_k(E) kappa_0(E -> E') dE - K_low_k(E'),

tabulated deterministically per (material, group) on sub-bins of the fine
lift bins (n_sub bins uniform in energy per fine bin). K_low is the band
field's own table (BandTables: incident energy by the midpoint of each
union-grid interval, outgoing energy exactly into the fine bins, the field's
lift flat in energy within each fine bin; fission spectrum at the lethargy
window's mid energy). The exact side:

* elastic (stationary target): incident energy by n_gauss-point Gauss
  quadrature in lethargy within every union-grid interval, outgoing energy
  integrated exactly over OpenMC's angular distribution into the sub-bins.
  To keep the cost down the incident quadrature correction is formed at the
  fine-bin level (Gauss minus midpoint, spread flat into the sub-bins) and
  the within-bin outgoing shape at the sub-bin level with the midpoint rule;
  the two corrections are additive to first order and each is exact at its
  own resolution;
* fission: the spectrum at the incident energy, by n_win sub-windows of each
  lethargy window (chi at each sub-window's mid energy, weighted by the
  band's nu Sigma_f mass inside it), integrated by 2-point Gauss over every
  sub-bin.

Rows are per unit band flux (as BandTables.K_el), columns global sub-bins.
"""
import math
import time

import numpy as np
import scipy.sparse as sp

import band_field as bfm

CH = 8000   # incident energies per elastic_bins call (memory)


def sub_edges(fine, n_sub):
    """Fine edges with every bin split in n_sub bins uniform in energy."""
    a, b = fine[:-1], fine[1:]
    t = np.arange(n_sub) / n_sub
    e = (a[:, None] + (b - a)[:, None] * t[None, :]).ravel()
    return np.concatenate([e, [fine[-1]]])


def spread(K_fine, n_sub):
    """A table on fine bins spread flat in energy into its n_sub sub-bins
    (uniform sub-bins: each gets 1/n_sub)."""
    K = sp.csr_matrix(K_fine)
    rows, cols = K.nonzero()
    vals = np.asarray(K[rows, cols]).ravel() / n_sub
    R = np.repeat(rows, n_sub)
    C = (cols[:, None] * n_sub + np.arange(n_sub)[None, :]).ravel()
    V = np.repeat(vals, n_sub)
    return sp.csr_matrix((V, (R, C)), shape=(K.shape[0], K.shape[1] * n_sub))


def build(rmc, ctx, tables, n_sub=4, n_gauss=2, n_nodes=8, verbose=True):
    """Delta K per (material index, group): dict el, fp (sparse [L, nF n_sub]),
    with timings and norms."""
    import openmc.data
    import openmc.lib
    import os
    lib = openmc.data.DataLibrary.from_xml(os.environ['OPENMC_CROSS_SECTIONS'])
    fine = tables.fine
    nF = fine.size - 1
    sub = sub_edges(fine, n_sub)
    nS = sub.size - 1
    xg, wg = np.polynomial.legendre.leggauss(n_gauss)
    x2, w2 = np.polynomial.legendre.leggauss(2)
    data, cdfs, paths = {}, {}, {}
    out, info = {}, {}
    for mi, mid in tables.mats.items():
        mat = openmc.lib.materials[mid]
        for g, e in tables.grids.items():
            t0 = time.time()
            Em = np.sqrt(e[:-1] * e[1:])
            u0, u1 = np.log(e[:-1]), np.log(e[1:])
            du = u1 - u0
            band, mass = tables.info[(mi, g)]['band'], tables.info[(mi, g)]['mass']
            L = mass.size
            # Gauss points in lethargy within every union-grid interval
            uq = (0.5 * (u0 + u1))[:, None] + 0.5 * du[:, None] * xg[None, :]
            Eq = np.exp(uq).ravel()
            wq = (0.5 * du[:, None] * wg[None, :]).ravel()
            iq = np.repeat(np.arange(Em.size), n_gauss)
            D_sub = sp.csr_matrix((L, nS))
            D_inc = sp.csr_matrix((L, nF))
            for nuc, N in zip(mat.nuclides, mat.densities):
                if nuc not in data:
                    entry = lib.get_by_material(nuc)
                    data[nuc] = openmc.data.IncidentNeutron.from_hdf5(entry['path'])
                    paths[nuc] = entry['path']
                    cdfs[nuc] = bfm._AngularCDF(data[nuc])
                d = data[nuc]
                A = d.atomic_weight_ratio
                sel_m = N * bfm._xs_on(d, 2, Em)
                if A < 2.0:
                    # light target (hydrogen): dense chunked accumulation
                    D_sub = D_sub + sp.csr_matrix(bfm.elastic_dense(cdfs[nuc], A, Em, sub, sel_m * du,
                                                                   np.asarray(band, np.int64), L))
                    sel_q = N * bfm._xs_on(d, 2, Eq)
                    D_inc = D_inc + sp.csr_matrix(bfm.elastic_dense(cdfs[nuc], A, Eq, fine, sel_q * wq,
                                                                   np.asarray(band, np.int64)[iq], L))
                    continue
                # within-bin outgoing shape: midpoint incident, sub-bins out
                for c0 in range(0, Em.size, CH):
                    sl = slice(c0, c0 + CH)
                    r, c, p = bfm.elastic_bins(cdfs[nuc], A, Em[sl], sub)
                    r = r + c0
                    v = sel_m[r] * du[r] * p
                    D_sub = D_sub + sp.csr_matrix((v, (band[r], c)), shape=(L, nS))
                # incident quadrature correction at the fine-bin level
                sel_q = N * bfm._xs_on(d, 2, Eq)
                for c0 in range(0, Eq.size, CH):
                    sl = slice(c0, c0 + CH)
                    r, c, p = bfm.elastic_bins(cdfs[nuc], A, Eq[sl], fine)
                    r = r + c0
                    v = sel_q[r] * wq[r] * p
                    D_inc = D_inc + sp.csr_matrix((v, (band[iq[r]], c)), shape=(L, nF))
            K_low = tables.K_el[(mi, g)]                     # per unit band flux, fine bins
            inv = sp.diags(1.0 / mass)
            el = inv @ D_sub - spread(K_low, n_sub) + spread(inv @ D_inc - K_low, n_sub)
            el = sp.csr_matrix(el)
            el.eliminate_zeros()
            # fission: chi at the incident energy, linear in E between n_nodes
            # incident nodes per group (uniform in lethargy), against the
            # table's chi at the window's mid energy over the fine bins.
            # Stored factored (band weights x spectra) to stay small.
            fp = dict(ex=[], low=[])
            nf = tables.nf.get((mi, g), {})
            if nf:
                bwin = tables.win[(mi, g)]
                a_s, b_s = sub[:-1], sub[1:]
                pts = (0.5 * (a_s + b_s)[:, None] + 0.5 * (b_s - a_s)[:, None] * x2[None, :]).ravel()
                wts = 0.5 * (b_s - a_s)[:, None] * w2[None, :]
                En = np.geomspace(e[0], e[-1], n_nodes + 1)
                for nuc, v in nf.items():
                    d = data[nuc]
                    nfs = N_of(mat, nuc) * bfm._nu_fission_on(d, paths[nuc], Eq)
                    # hat functions in E at the incident Gauss points
                    j = np.clip(np.searchsorted(En, Eq, side='right') - 1, 0, n_nodes - 1)
                    t = (Eq - En[j]) / (En[j + 1] - En[j])
                    M = np.zeros((L, n_nodes + 1))
                    np.add.at(M, (band[iq], j), wq * nfs * (1.0 - t))
                    np.add.at(M, (band[iq], j + 1), wq * nfs * t)
                    M /= mass[:, None]
                    X = np.array([(rmc.fission_chi(tables.mats[mi], nuc, float(En_), pts).reshape(nS, 2)
                                   * wts).sum(axis=1) for En_ in En])
                    fp['ex'].append((M, X))
                    # low side: per band v (nu Sigma_f mass), chi of its window
                    V = sp.csr_matrix((v, (np.arange(L), bwin)), shape=(L, tables.chi[(mi, g)][nuc].shape[0]))
                    fp['low'].append((V, tables.chi[(mi, g)][nuc]))
            out[(mi, g)] = dict(el=el, fp=fp)
            info[(mi, g)] = dict(time=time.time() - t0, el_abs_rows=float(abs(el).sum(axis=1).mean()),
                                 el_net_rows=float(np.abs(el.sum(axis=1)).mean()), nnz=int(el.nnz))
            if verbose:
                print(f'  data term material {mi} group {g}: {info[(mi, g)]}', flush=True)
    return out, info, sub


def N_of(mat, nuc):
    for n, N in zip(mat.nuclides, mat.densities):
        if n == nuc:
            return N
    return 0.0


def emission(dk, Phi, offset, region_mat, n_sub, nF):
    """Region-integrated T3 by sub-bin for region-integrated band fluxes Phi
    [R, lanes]: dict el, fp of [R, nF n_sub] (fp: nu Sigma_f chi, without 1/k)."""
    R = Phi.shape[0]
    out = dict(el=np.zeros((R, nF * n_sub)), fp=np.zeros((R, nF * n_sub)))
    for (mi, g), d in dk.items():
        rs = np.flatnonzero(region_mat == mi)
        if rs.size == 0:
            continue
        L = d['el'].shape[0]
        P = Phi[rs, offset[g]:offset[g] + L]
        if d['el'].nnz:
            out['el'][rs] += (sp.csr_matrix(P) @ d['el']).toarray()
        for M, X in d['fp']['ex']:
            out['fp'][rs] += (P @ M) @ X
        for V, ch in d['fp']['low']:
            low = (sp.csr_matrix(P) @ V).toarray() @ ch
            out['fp'][rs] -= np.repeat(low / n_sub, n_sub, axis=1)
    return out


def main():
    """Build the data term of a band field and save it next to it:
    python data_term.py WORK B M [N_SUB] [N_GAUSS] [N_NODES]"""
    import sys, pickle, json, h5py
    from pathlib import Path
    import fine_lifts as fl
    import pipeline
    import openmc.lib.rmc as rmc
    work, b, m = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    import os
    n_sub = int(sys.argv[4]) if len(sys.argv) > 4 else int(os.environ.get('RMC_DT_NSUB', '4'))
    n_gauss = int(sys.argv[5]) if len(sys.argv) > 5 else 2
    n_nodes = int(sys.argv[6]) if len(sys.argv) > 6 else 8
    w, files0, _ = fl.fine_lift_files(work, bfm.FINE)
    files = bfm.band_files(files0, b, m)
    d = bfm.band_work(files0, b, m)
    with pipeline.ce_session(w.model, w.mesh, d / 'session_data_term'):
        rmc.field_load(files['field'], files['lifts'], files['volumes'])
        ctx = bfm.setup(rmc, files, b, m)
        tables = bfm.load_tables(rmc, files0, ctx, b, m, cache=d / 'tables.pkl', verbose=False)
        t0 = time.time()
        dk, info, sub = build(rmc, ctx, tables, n_sub, n_gauss, n_nodes)
        T = time.time() - t0
        off = bfm.offsets(tables)
        Phi = np.load(d / 'Phi.npy')
        em = emission(dk, Phi, off, ctx['region_mat'], n_sub, tables.fine.size - 1)
        with h5py.File(files['field']) as f:
            k = float(f.attrs['k_mg'])
        res = dict(time=T, n_sub=n_sub, n_gauss=n_gauss, n_nodes=n_nodes,
                   T3_el_abs=float(np.abs(em['el']).sum()), T3_el_net=float(em['el'].sum()),
                   T3_fp_abs=float(np.abs(em['fp']).sum()) / k, T3_fp_net=float(em['fp'].sum()) / k)
        print(json.dumps(res), flush=True)
        tag = f'{n_sub}_{n_gauss}_{n_nodes}'
        with open(d / f'data_term_{tag}.pkl', 'wb') as fh:
            pickle.dump(dict(dk=dk, info={str(kk): v for kk, v in info.items()}, sub=sub, res=res), fh)
        (d / f'data_term_{tag}.json').write_text(json.dumps(dict(res=res, info={str(kk): v for kk, v in info.items()}), indent=1))


if __name__ == '__main__':
    import data_term
    data_term.main()
