"""RESOLVE as the low order of the long-ray iteration: a lane library with a
common basis per group, a lane-space eigenvalue solve with CE emission tables,
the field written in the frozen-field layout, and the control of the rays.

Library (per group g, on the union grid of the band library, lethargy widths
w_i, midpoint energies E_i). A starting block of flux-per-lethargy columns
(the constant, the narrow-resonance fluxes 1/(Sigma_t + Sigma_b) and
elastic emissions Sigma_el/(Sigma_t + Sigma_b) of every material, the field's
emission and flux lifts, and those lifts attenuated by exp(-l Sigma_t) of each
material and by fuel-then-other paths) is compressed to width b in the
w-weighted inner product (constant column first), and a block Krylov
recursion of depth m against the total cross sections of all materials
(Z = [Sigma_1 B, Sigma_2 B, ...], fully reorthogonalized, compressed back to
width b by SVD) gives one orthonormal basis Q of L columns shared by all
materials. Per material m, J_m = Q^T Sigma_m Q = S_m D_m S_m^T: the lanes of
m are Uhat_m = Q S_m, each attenuating as exp(-D_m,k l), and the crossing
matrix from material a to c is S_c^T S_a, an exact orthogonal map (both
materials hold the same space), unlike separate per-material bases.

Decoding. A coefficient vector z in the lanes of m is the flux per lethargy
phi_u(E_i) = sum_k U_m[i, k] z_k with U_m = Uhat_m / sqrt(w); a spectrum s
per lethargy has coefficients z_k = sum_i w_i U_m[i, k] s(E_i).

Tables (per material and group, dense [L, nF] into the 6000 fine lift bins):
elastic K_el[k, j] = sum_i w_i U[i, k] N sigma_el(E_i) Pr{E' in j | E_i}
(exact stationary-target transfer of band_field.elastic_bins), fission
K_fp[k, j] = sum_nuc sum_w (sum_{i in window} w_i U[i, k] N nu sigma_f(E_i))
chi_nuc(j | window mid), and the projections of fine-bin emission onto the
lanes (P[j, k]), of the lanes onto the fine bins (B[k, j] = sum_{i in j} w_i
U[i, k], the flux integral) and onto the bands of the long rays (C[k, l]).

Low-order iteration: as band_field.low_order, with rmc.resolve_sweep in
place of the band sweep (one collision generation per sweep, group
rebalance, flux averaged over the last iterations).
"""
import argparse
import json
import math
import os
import time
from pathlib import Path

import h5py
import numpy as np
import scipy.sparse as sp

import band_field as bfm


# ---------------------------------------------------------------------------
# Library
# ---------------------------------------------------------------------------

def _compress(Y, b, n_keep=1, tol=1e-10):
    """Orthonormal basis of width <= b of the columns Y (Euclidean): the span
    of the first n_keep columns is kept exactly (the constant and the field's
    lift shapes, so that the field's emission is represented without error),
    the rest is compressed to the leading singular directions."""
    q0, _ = np.linalg.qr(Y[:, :n_keep])
    rest = Y[:, n_keep:] - q0 @ (q0.T @ Y[:, n_keep:])
    nrm = np.linalg.norm(rest, axis=0)
    rest = rest[:, nrm > 0] / nrm[nrm > 0]
    lam, V = np.linalg.eigh(rest.T @ rest)
    order = np.argsort(lam)[::-1]
    lam, V = lam[order], V[:, order]
    keep = min(max(b - q0.shape[1], 0), int((lam > tol ** 2 * lam[0]).sum()))
    u = rest @ (V[:, :keep] / np.sqrt(lam[:keep]))
    u = u - q0 @ (q0.T @ u)
    u, _ = np.linalg.qr(u)
    return np.hstack([q0, u])


def common_lanes(cols, sigmas, w, b, m, tol=1e-9, n_keep=1):
    """cols [n, c] flux-per-lethargy columns (column 0 the constant), sigmas
    {material: Sigma_t [n]}. Returns Q [n, L] (orthonormal in the weighted
    coordinates sqrt(w) f) and per material (S, D)."""
    sw = np.sqrt(w)
    B = _compress(cols * sw[:, None], b, n_keep=n_keep)
    blocks = [B]
    smax = max(float(np.abs(s).max()) for s in sigmas.values())
    for _ in range(1, m):
        Z = np.hstack([s[:, None] * blocks[-1] for s in sigmas.values()])
        for _r in range(2):
            for Qb in blocks:
                Z = Z - Qb @ (Qb.T @ Z)
        uz, sz, _ = np.linalg.svd(Z, full_matrices=False)
        k = min(b, int((sz > tol * smax).sum()))
        if k == 0:
            break
        Zb = uz[:, :k]
        for Qb in blocks:
            Zb = Zb - Qb @ (Qb.T @ Zb)
        Zb, _ = np.linalg.qr(Zb)
        blocks.append(Zb)
    Q = np.hstack(blocks)
    eig = {}
    for mi, s in sigmas.items():
        J = Q.T @ (s[:, None] * Q)
        D, S = np.linalg.eigh(0.5 * (J + J.T))
        eig[mi] = (S, D)
    return Q, eig


def start_columns(rmc, mats, region_mat, Em, sig, sel, Sb, ells, pair, n_spec=8):
    """Starting block of one group (flux per lethargy)."""
    R = len(region_mat)
    regs = np.flatnonzero(region_mat >= 0)

    def lift_rows():
        for r in regs:
            for which in ('s', 'f', 'phi'):
                h = rmc.field_shape(np.full(Em.size, r), Em, which) * Em
                if h.sum() > 0:
                    yield h / h.max()

    if 3 * regs.size * Em.size * 8 > 2 ** 30:
        # many regions on a fine union grid (the rows would not fit in
        # memory): the leading shapes by a two-pass randomized SVD of the
        # rows, recomputed per pass, instead of the exact SVD below
        kk = n_spec + 12
        rng_ = np.random.default_rng(12345)
        Om = rng_.standard_normal((3 * regs.size, kk))
        Y = np.zeros((Em.size, kk))
        n_rows = 0
        for i, h in enumerate(lift_rows()):
            Y += np.outer(h, Om[i])
            n_rows += 1
        Qy, _ = np.linalg.qr(Y)
        Bm = np.array([h @ Qy for h in lift_rows()])
        _, sv, Vt = np.linalg.svd(Bm, full_matrices=False)
        n_sig = int(min(n_spec, (sv > 1e-7 * sv[0]).sum()))
        spec = (Vt[:n_sig] @ Qy.T) * sv[:n_sig, None]
        spec = spec * np.sign(spec.sum(axis=1, keepdims=True) + 1e-300)
    else:
        spec = list(lift_rows())
        spec = np.unique(np.round(np.array(spec), 10), axis=0) if spec else np.zeros((0, Em.size))
    if spec.shape[0] > n_spec and spec.shape[0] != n_spec:
        # many region lifts: keep their leading shapes (rows of V^T, scaled)
        _, sv, Vt = np.linalg.svd(spec, full_matrices=False)
        n_sig = int(min(n_spec, (sv > 1e-7 * sv[0]).sum()))
        spec = Vt[:n_sig] * sv[:n_sig, None]
        spec = spec * np.sign(spec.sum(axis=1, keepdims=True) + 1e-300)
    fuel = [mi for mi in mats if sig[mi].max() > 10 * sig[mi].min()]
    cols = [np.ones_like(Em)] + list(spec)
    n_keep = len(cols)
    for mi in mats:
        cols += [1.0 / (sig[mi] + s) for s in Sb]
        cols += [sel[mi] / (sig[mi] + s) for s in Sb[::2]]
    for mj in mats:
        for l in ells:
            cols += list(spec * np.exp(-l * sig[mj])[None, :])
    for f in fuel:
        for o in mats:
            for l1 in pair:
                for l2 in pair:
                    cols += list(spec * np.exp(-l1 * sig[f] - l2 * sig[o])[None, :])
    C = np.array(cols, dtype=np.float64).T
    return C / np.maximum(np.abs(C).max(axis=0), 1e-300)[None, :], n_keep


class ResolveLO:
    """The lane library, its emission tables and projections."""

    def __init__(self, rmc, ctx, fine, b, m, Sb=np.logspace(-2, 2, 9), ells=(0.01, 0.05, 0.2, 0.8, 3.0),
                 pair=(0.05, 0.5), n_windows=32, n_spec=8, verbose=True):
        import openmc.data
        import openmc.lib
        lib = openmc.data.DataLibrary.from_xml(os.environ['OPENMC_CROSS_SECTIONS'])
        self.mats, self.region_mat = ctx['mats'], ctx['region_mat']
        self.grids = ctx['grids']
        self.G = len(self.grids)
        self.fine = np.asarray(fine, float)
        nF = self.fine.size - 1
        self.nF = nF
        bb = dict(b) if isinstance(b, dict) else {g: int(b) for g in range(self.G)}
        mm = dict(m) if isinstance(m, dict) else {g: int(m) for g in range(self.G)}
        self.U, self.D, self.cross = {}, {}, {}
        self.K_el, self.K_fp, self.K_ne, self.tot = {}, {}, {}, {}
        self.P, self.Bf, self.Cb = {}, {}, {}
        self.L = {}
        data, cdfs, paths = {}, {}, {}
        mid_q, w_q = np.polynomial.legendre.leggauss(4)
        rng = np.random.default_rng(5)
        dEf = np.diff(self.fine)
        for g, e in self.grids.items():
            t0 = time.time()
            Em = np.sqrt(e[:-1] * e[1:])
            w = np.diff(np.log(e))
            sig = {mi: rmc.xs_total(mid, Em) for mi, mid in self.mats.items()}
            sel = {mi: rmc.xs(mid, Em)[1] for mi, mid in self.mats.items()}
            C, n_keep = start_columns(rmc, self.mats, self.region_mat, Em, sig, sel, Sb, ells, pair,
                                      n_spec=n_spec)
            Q, eig = common_lanes(C, sig, w, bb[g], mm[g], n_keep=n_keep)
            del C
            L = Q.shape[1]
            self.L[g] = L
            sw = np.sqrt(w)
            # fine bin of each union point (by midpoint), and band of the long rays
            jf = np.clip(np.searchsorted(self.fine, Em, side='right') - 1, 0, nF - 1)
            band = ctx['info'][(next(iter(self.mats)), g)]['band']
            nbands = ctx['info'][(next(iter(self.mats)), g)]['mass'].size
            u = np.log(Em)
            win = np.minimum((n_windows * (u - u[0]) / max(u[-1] - u[0], 1e-30)).astype(int), n_windows - 1)
            for mi, mid in self.mats.items():
                S, D = eig[mi]
                # (zero-width union intervals carry no weight: their values are 0)
                U = np.where(sw[:, None] > 0, (Q @ S) / np.where(sw > 0, sw, 1.0)[:, None], 0.0)
                self.U[(mi, g)], self.D[(mi, g)] = U, D
                wU = w[:, None] * U
                # projections
                Pm = sp.csr_matrix((Em, (jf, np.arange(Em.size))), shape=(nF, Em.size)) @ wU
                self.P[(mi, g)] = Pm / dEf[:, None]              # [nF, L]: e_j / dE_j * E_i
                self.Bf[(mi, g)] = (sp.csr_matrix((np.ones(Em.size), (jf, np.arange(Em.size))),
                                                  shape=(nF, Em.size)) @ wU).T      # [L, nF]
                self.Cb[(mi, g)] = (sp.csr_matrix((np.ones(Em.size), (band, np.arange(Em.size))),
                                                  shape=(nbands, Em.size)) @ wU).T  # [L, nbands]
                self.tot[(mi, g)] = wU.T @ sig[mi]
                # elastic and fission tables
                mat = openmc.lib.materials[mid]
                Kel = np.zeros((L, nF))
                Kfp = np.zeros((L, nF))
                for nuc, N in zip(mat.nuclides, mat.densities):
                    if nuc not in data:
                        entry = lib.get_by_material(nuc)
                        data[nuc] = openmc.data.IncidentNeutron.from_hdf5(entry['path'])
                        paths[nuc] = entry['path']
                        cdfs[nuc] = bfm._AngularCDF(data[nuc])
                    d = data[nuc]
                    s_el = N * bfm._xs_on(d, 2, Em)
                    if d.atomic_weight_ratio < 2.0:
                        # light target: chunks of incident points, dense rows
                        wUc = sp.csr_matrix(wU)
                        for c0 in range(0, Em.size, 500):
                            c1 = min(c0 + 500, Em.size)
                            rows, cols_, prob = bfm.elastic_bins(cdfs[nuc], d.atomic_weight_ratio, Em[c0:c1],
                                                                 self.fine, chunk=c1 - c0)
                            T = sp.csr_matrix((s_el[c0:c1][rows] * prob, (rows, cols_)), shape=(c1 - c0, nF))
                            Kel += np.asarray((T.T @ wUc[c0:c1]).T.todense())
                    else:
                        rows, cols_, prob = bfm.elastic_bins(cdfs[nuc], d.atomic_weight_ratio, Em, self.fine)
                        T = sp.csr_matrix((s_el[rows] * prob, (rows, cols_)), shape=(Em.size, nF))
                        Kel += (T.T @ wU).T
                    if 18 in d.reactions:
                        nsf = N * bfm._nu_fission_on(d, paths[nuc], Em)
                        a, bq = self.fine[:-1], self.fine[1:]
                        pts = (0.5 * (a + bq)[:, None] + 0.5 * (bq - a)[:, None] * mid_q[None, :]).ravel()
                        wts = 0.5 * (bq - a)[:, None] * w_q[None, :]
                        for kw in range(n_windows):
                            sw_ = win == kw
                            if not sw_.any():
                                continue
                            Ew = math.exp(0.5 * (u[sw_][0] + u[sw_][-1]))
                            chi = (rmc.fission_chi(mid, nuc, Ew, pts).reshape(nF, 4) * wts).sum(axis=1)
                            Kfp += np.outer(wU[sw_].T @ nsf[sw_], chi)
                self.K_el[(mi, g)] = Kel
                self.K_fp[(mi, g)] = Kfp
                # non-elastic scattering by sampler draws per window
                prod, _ = rmc.channel_production(mid, Em)
                pne = prod['inelastic']
                Kne = np.zeros((L, nF))
                if np.any(pne > 0):
                    for kw in range(n_windows):
                        ib = np.flatnonzero((win == kw) & (pne > 0))
                        if ib.size == 0:
                            continue
                        pw = w[ib] * pne[ib]
                        h = np.zeros(nF)
                        pick = ib[rng.choice(ib.size, size=8, p=pw / pw.sum())]
                        for i in pick:
                            dr = rmc.sample_sampler_route(mid, Em[i], np.array([0.0, 0.0, 1.0]), 64,
                                                          seed=int(rng.integers(1 << 40)))
                            ok = dr['kind'] == 2
                            j = np.searchsorted(self.fine, dr['E'][ok], side='right') - 1
                            good = (j >= 0) & (j < nF)
                            np.add.at(h, j[good], dr['production'][ok][good] / pne[i])
                        Kne += np.outer(wU[ib].T @ pne[ib], h / (8 * 64))
                self.K_ne[(mi, g)] = Kne
            for a_ in self.mats:
                for c_ in self.mats:
                    if a_ != c_:
                        self.cross[(a_, c_, g)] = eig[c_][0].T @ eig[a_][0]
            if verbose:
                print(f'  RESOLVE group {g}: {Em.size} union points, L = {L}, '
                      f'D in [{min(self.D[(mi, g)].min() for mi in self.mats):.3g}, '
                      f'{max(self.D[(mi, g)].max() for mi in self.mats):.3g}], {time.time() - t0:.1f} s',
                      flush=True)
        self.off = np.concatenate([[0], np.cumsum([self.L[g] for g in range(self.G)])]).astype(int)

    # -- C++ library ----------------------------------------------------------
    def load(self, rmc, slot=2):
        blocks = {(mi, g): (self.grids[g], None, self.D[(mi, g)]) for (mi, g) in self.D}
        rmc.resolve_load(len(self.mats), self.G, blocks, self.cross, {}, slot=slot)

    # -- maps -------------------------------------------------------------------
    def source(self, e):
        """Fine-bin emission per unit volume e [R, nF] -> lane source [R, NL] in
        each region's material lanes."""
        R = e.shape[0]
        q = np.zeros((R, self.off[-1]))
        for mi in self.mats:
            rs = np.flatnonzero(self.region_mat == mi)
            for g in range(self.G):
                q[rs, self.off[g]:self.off[g + 1]] = e[rs] @ self.P[(mi, g)]
        return q

    def collide(self, Phi, groups=None):
        """Region-integrated emission into the fine bins of lane fluxes Phi
        [R, NL]: dict el, ne, fp of [R, nF]."""
        R = Phi.shape[0]
        out = {k: np.zeros((R, self.nF)) for k in ('el', 'ne', 'fp')}
        for mi in self.mats:
            rs = np.flatnonzero(self.region_mat == mi)
            for g in (range(self.G) if groups is None else groups):
                P = Phi[rs, self.off[g]:self.off[g + 1]]
                out['el'][rs] += P @ self.K_el[(mi, g)]
                out['ne'][rs] += P @ self.K_ne[(mi, g)]
                out['fp'][rs] += P @ self.K_fp[(mi, g)]
        return out

    def collisions(self, Phi, g):
        c = 0.0
        for mi in self.mats:
            rs = np.flatnonzero(self.region_mat == mi)
            c += float((Phi[rs, self.off[g]:self.off[g + 1]] @ self.tot[(mi, g)]).sum())
        return c

    def fine_flux(self, Phi):
        R = Phi.shape[0]
        out = np.zeros((R, self.nF))
        for mi in self.mats:
            rs = np.flatnonzero(self.region_mat == mi)
            for g in range(self.G):
                out[rs] += Phi[rs, self.off[g]:self.off[g + 1]] @ self.Bf[(mi, g)]
        return out

    def band_flux(self, Phi, off_band):
        """Region-integrated flux per band of the long rays [R, NB]."""
        R = Phi.shape[0]
        out = np.zeros((R, int(off_band[-1])))
        for mi in self.mats:
            rs = np.flatnonzero(self.region_mat == mi)
            for g in range(self.G):
                Cg = self.Cb[(mi, g)]
                out[rs, off_band[g]:off_band[g] + Cg.shape[1]] = Phi[rs, self.off[g]:self.off[g + 1]] @ Cg
        return out


# ---------------------------------------------------------------------------
# Low-order iteration
# ---------------------------------------------------------------------------

def low_order(rmc, lo, V, emission0, k0, n_iter, n_rays, n_avg, seed, dead=40.0, active=200.0,
              verbose=True):
    """Lane flux by source iteration with group rebalance (band_field.low_order
    with lanes). emission0 [R, nF] per unit volume. Returns the averaged lane
    fluxes (region-integrated, production 1) and the history."""
    G = lo.G
    edges = np.array(rmc.field_groups())
    gof = bfm.group_of_fine(lo.fine, edges)
    e = emission0.copy()
    acc, n_acc, hist = None, 0, []
    for it in range(n_iter):
        t0 = time.time()
        q = lo.source(e)
        Phi, off = rmc.resolve_sweep(n_rays, q, dead=dead, active=active, seed=seed + it, slot=2)
        t_sw = time.time() - t0
        S, F, Tg = np.zeros((G, G)), np.zeros((G, G)), np.zeros(G)
        parts_s, parts_f = [], []
        for g in range(G):
            Pg = np.zeros_like(Phi)
            Pg[:, lo.off[g]:lo.off[g + 1]] = Phi[:, lo.off[g]:lo.off[g + 1]]
            c = lo.collide(Pg, groups=[g])
            s = c['el'] + c['ne']
            parts_s.append(s)
            parts_f.append(c['fp'])
            S[g] = np.bincount(gof, weights=s.sum(axis=0), minlength=G)
            F[g] = np.bincount(gof, weights=c['fp'].sum(axis=0), minlength=G)
            Tg[g] = lo.collisions(Phi, g)
        M = np.linalg.solve(np.diag(Tg) - S.T, F.T)
        wv, vecs = np.linalg.eig(M)
        i = int(np.argmax(wv.real))
        lam = float(wv[i].real)
        f = np.abs(vecs[:, i].real)
        f = f / (f @ F.sum(axis=1))
        Phi_n = Phi.copy()
        for g in range(G):
            Phi_n[:, lo.off[g]:lo.off[g + 1]] *= f[g]
        s = sum(f[g] * parts_s[g] for g in range(G))
        fp = sum(f[g] * parts_f[g] for g in range(G))
        e = (s + fp / lam) / V[:, None]
        if it >= n_iter - n_avg:
            acc = Phi_n.copy() if acc is None else acc + Phi_n
            n_acc += 1
        hist.append(dict(k=lam, f=f.tolist(), t=time.time() - t0, t_sweep=t_sw))
        if verbose:
            print(f'  iteration {it:3d}  k {lam:.5f}  rebalance {np.round(f / f.mean(), 3)}  '
                  f'sweep {t_sw:.2f} s, total {time.time() - t0:.2f} s', flush=True)
    return acc / n_acc, hist


def balance(lo, Phi):
    c = lo.collide(Phi)
    P = c['fp'].sum()
    coll = sum(lo.collisions(Phi, g) for g in range(lo.G))
    return float(P), float(coll - c['el'].sum() - c['ne'].sum())


def write_field(files, out_dir, lo, Phi, k, V):
    """The RESOLVE field in the frozen-field layout (band_field.write_field
    with the decoded flux)."""
    import shutil
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fine = lo.fine
    dE = np.diff(fine)
    c = lo.collide(Phi)
    s = (c['el'] + c['ne']) / V[:, None]
    f = c['fp'] / V[:, None]
    with h5py.File(files['lifts']) as lf:
        edges = lf['group_edges'][()]
        base = {key: lf[key][()] for key in ('h_s', 'h_f', 'h_phi')}
        base_ids = lf['material_ids'][()]
    G = len(edges) - 1
    gof = bfm.group_of_fine(fine, edges)
    R = s.shape[0]
    qf = f / k
    Qs = np.stack([np.bincount(gof, weights=row, minlength=G) for row in s])
    Qf = np.stack([np.bincount(gof, weights=row, minlength=G) for row in qf])
    phi_fine = lo.fine_flux(Phi) / V[:, None]
    phi = np.stack([np.bincount(gof, weights=row, minlength=G) for row in phi_fine])

    def lift(x, X):
        x = np.maximum(x, 0.0)          # the decoded emission can ring below zero
        h = x / np.maximum(X[:, gof], 1e-300) / dE[None, :]
        for g in range(G):
            selg = gof == g
            mean = np.where(X[:, g] > 0, 1.0 / (edges[g + 1] - max(edges[g], fine[0])), 0.0)
            h[:, selg] = np.maximum(h[:, selg], 1e-6 * mean[:, None])
            mass = (h[:, selg] * dE[selg]).sum(axis=1)
            h[:, selg] /= np.where(mass > 0, mass, 1.0)[:, None]
        return h

    hs, hf, hp = lift(s, Qs), lift(qf, Qf), lift(phi_fine, phi)
    field = out_dir / 'rmc_field.h5'
    shutil.copy(files['field'], field)
    with h5py.File(field, 'r+') as ff:
        for key, arr in (('Q_s', Qs), ('Q_f', Qf), ('phi', phi)):
            ds = ff['regions'][key]
            ds[...] = arr.reshape(ds.shape)
        ff.attrs['k_mg'] = float(k)
    lifts = out_dir / 'rmc_lifts.h5'
    nB = len(base_ids)
    with h5py.File(lifts, 'w') as lf:
        lf.attrs['version'] = 1
        lf['fine_edges'] = fine
        lf['group_edges'] = edges
        mids = np.concatenate([base_ids, np.where(lo.region_mat >= 0,
                                                  bfm._material_ids(files)[np.maximum(lo.region_mat, 0)],
                                                  base_ids[0])])
        lf['material_ids'] = mids.astype(np.int32)
        for key, h in (('h_s', hs), ('h_f', hf), ('h_phi', hp)):
            lf[key] = np.concatenate([base[key], h.ravel()])
        lf['region_rows'] = (nB + np.arange(R)).astype(np.int32)
    vols = out_dir / 'rmc_volumes.h5'
    shutil.copy(files['volumes'], vols)
    with h5py.File(vols, 'r+') as vf:
        vf.attrs['scale'] = (1.0 / k) / float(np.sum(V[:, None] * Qf))
    neg = dict(s=float(np.minimum(s, 0).sum() / np.abs(s).sum()), f=float(np.minimum(f, 0).sum() / np.abs(f).sum()))
    return dict(field=field, lifts=lifts, volumes=vols), neg


# ---------------------------------------------------------------------------
# Control of the long rays
# ---------------------------------------------------------------------------

def control(rmc, lo, files, V, off_band, n_rays=400, seed=11, region_mat=None):
    """The loaded field's lane flux at unit amplitudes (lane sweep of its
    fine-bin emission), decoded onto the long rays' bands [R, NB]
    (region-integrated), as the MG control's mg_flux x split."""
    import band_field as b_
    class _T:
        pass
    t = _T()
    t.fine = lo.fine
    e = b_.initial_emission(rmc, files, t, lo.region_mat)
    q = lo.source(e)
    Phi, _ = rmc.resolve_sweep(n_rays, q, seed=seed, slot=2)
    return lo.band_flux(Phi, off_band), Phi


# ---------------------------------------------------------------------------
# Accuracy of the attenuation (gate)
# ---------------------------------------------------------------------------

def attenuation_error(lo, rmc, g, mi_path, ells, spectrum):
    """L1 error of s(E) exp(-l Sigma_t(E)) through material mi_path for the
    lanes of that material, against CE, for the spectrum s per lethargy on
    the union grid of group g."""
    e = lo.grids[g]
    Em = np.sqrt(e[:-1] * e[1:])
    w = np.diff(np.log(e))
    U, D = lo.U[(mi_path, g)], lo.D[(mi_path, g)]
    sig = rmc.xs_total(lo.mats[mi_path], Em)
    z = (w[:, None] * U).T @ spectrum
    out = []
    for l in ells:
        exact = spectrum * np.exp(-l * sig)
        approx = U @ (z * np.exp(-l * D))
        out.append(float(np.sum(w * np.abs(exact - approx)) / np.sum(w * np.abs(spectrum))))
    return out


# ---------------------------------------------------------------------------

def main():
    import openmc.lib.rmc as rmc
    import pipeline
    import problems
    import zone_lifts as zl
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--work', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--mg-lifts', required=True)
    ap.add_argument('--bands', default='128x16')
    ap.add_argument('--b', type=int, nargs='+', default=[8])
    ap.add_argument('--m', type=int, nargs='+', default=[4])
    ap.add_argument('--iterations', type=int, default=40)
    ap.add_argument('--rays', type=int, default=100)
    ap.add_argument('--average', type=int, default=20)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--gate-only', action='store_true')
    args = ap.parse_args()
    raise SystemExit('use resolve_build.py (needs the stage8 workspace helpers)')


if __name__ == '__main__':
    main()
