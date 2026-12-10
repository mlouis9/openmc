"""The band field: a frozen field whose emission is band fluxes times the CE
emission laws, solved by a low-order iteration of band sweeps, and the
constant terms of its residual for the RMC eigenvalue iteration.

    python band_field.py build --b-m 32x16 --iterations 40 --rays 20
    python band_field.py bracket --b-m 32x16 --sweeps 16 --rays 40

The bands are those of resolve_basis.build_subgroup (a lethargy window of a
group times a level of the fuel's total cross section). In a band k the
flux is flat per lethargy, phi(E) = Phi_k / (mass_k E), with Phi_k the
region-integrated band flux of rmc.band_sweep. The CE emission of a band
into the fine lift bins j of the field is a table per material and group:

    K_el[k, j]  stationary-target elastic, from OpenMC's centre-of-mass
                angular CDFs (lin-lin in mu, interpolated in incident
                energy as AngleDistribution::evaluate does); exact up to the
                midpoint rule on the union grid of the incident energy;
    K_ne[k, j]  non-elastic scattering (with multiplicity), from draws of
                rmc.sample_sampler_route (used only by the low-order
                iteration);
    K_fp[k, j]  nu-fission production, sum over nuclides of the band mean
                of N nu sigma_f times chi of the nuclide at the window's
                mid energy (rmc.fission_chi), integrated over the fine bin.

Low-order iteration. The emission per unit volume e[R, j] = s[R, j] +
f[R, j] / k is mapped onto the bands by the eV overlap of the fine bins with
the bands' union bins; a band sweep (external source) gives Phi; the
collisions give s = Phi K_el + Phi K_ne and f = Phi K_fp per unit volume. A
group rebalance (the spatially integrated group balance, an eigenproblem in
the groups) sets k and removes the slow spectral mode of the graphite.
Phi is averaged over the last iterations.

The field written from it keeps the files' layout: the field file with
Q_s, Q_f, phi and k_mg replaced, a lift file with one row per region
(region_rows), and the volume file with the scale that makes <1, Q_f> = 1/k.

Bracket. For the band field the residual of tag s is the forward points'
CE-minus-band-partner elastic part (forward_points part 8), the CE
non-elastic part (part 1), and the constant

    c_s[R, j] = a_s E_s + a_f E_f - b_s F_s,

with E_y = Phi^y K_el the band partner's expected elastic emission of the
field's tag-y source (band sweeps with tags = 1, 2) and F_s the field's own
tag-s emission by (region, fine bin). Tag f: part 7 and

    c_f[R, j] = (a_s P_s + a_f P_f) / k - b_f F_f,   P_y = Phi^y K_fp.
"""
import argparse
import json
import math
import os
import shutil
import time
from pathlib import Path

import h5py
import numpy as np
import scipy.sparse as sp

from mg import FINE  # fine lift bins per group (RMC_GROUPS)
NUCLIDES = ['U234', 'U235', 'U236', 'U238', 'O16', 'O17'] + {
    'water': ['H1'], 'fast': []}.get(os.environ.get('RMC_MODERATOR', 'graphite'), ['C0'])
# The union grid holds the points of the fresh fuel's and the moderator's
# nuclides only. For other fuel nuclides (depletion states) the data term's
# two-point Gauss quadrature on this grid (lethargy intervals below 2e-3) was
# checked against a 64-point reference on the 10 MWd/kg water node: the
# absolute error is below 2e-8 of the fission and elastic integrals for every
# nuclide (Pu-239 fission 1.9e-8), far below the statistical noise, while
# adding their grids (Pu-239, Pu-240 and the fission products more than double
# the resonance group's grid) exhausts the memory of the table build.
TEMPERATURE = '294K'
KT = 294.0 * 8.617333262e-5


# ---------------------------------------------------------------------------
# Emission tables
# ---------------------------------------------------------------------------

def _xs_on(data, mt, E):
    """OpenMC's microscopic cross section at E: linear interpolation on the
    nuclide's grid (as the C++ lookup), zero outside a reaction's range."""
    grid = data.energy[TEMPERATURE]
    rx = data[mt]
    xs = rx.xs[TEMPERATURE]
    y = np.zeros(grid.size)
    y[xs._threshold_idx:xs._threshold_idx + xs.y.size] = xs.y
    return np.interp(E, grid, y, left=0.0, right=0.0)


def _nu_fission_on(data, path, E):
    """nu_bar(total) sigma_f, formed at the nuclide's grid points and
    interpolated linearly, as Nuclide's XS_NU_FISSION: nu from the file's
    total_nu when present (delayed neutrons on), else the prompt yield."""
    import openmc.data
    grid = data.energy[TEMPERATURE]
    xs = data[18].xs[TEMPERATURE]
    y = np.zeros(grid.size)
    y[xs._threshold_idx:xs._threshold_idx + xs.y.size] = xs.y
    with h5py.File(path) as f:
        g = f[data.name]
        if 'total_nu' in g:
            nu = openmc.data.Function1D.from_hdf5(g['total_nu/yield'])(grid)
        else:
            nu = data[18].products[0].yield_(grid)
    return np.interp(E, grid, y * nu, left=0.0, right=0.0)


class _AngularCDF:
    """CDF in the centre-of-mass cosine of a nuclide's elastic angular
    distribution: the evaluated density (p normalized by the tabulated c)
    integrated exactly (lin-lin), interpolated linearly in incident energy."""

    def __init__(self, data):
        ad = data[2].products[0].distribution[0].angle
        self.energy = np.asarray(ad.energy, dtype=float)
        self.tables = []
        for t in ad.mu:
            if t.interpolation != 'linear-linear':
                raise ValueError('only lin-lin angular tables are tabulated')
            x, p = np.asarray(t.x, float), np.asarray(t.p, float)
            norm = float(t.c[-1]) if getattr(t, 'c', None) is not None else np.trapezoid(p, x)
            p = p / norm
            c = np.concatenate([[0.0], np.cumsum(0.5 * (p[1:] + p[:-1]) * np.diff(x))])
            self.tables.append((x, p, c))

    def index(self, E):
        n = self.energy.size
        i = np.clip(np.searchsorted(self.energy, E, side='right') - 1, 0, n - 2)
        r = np.clip((E - self.energy[i]) / (self.energy[i + 1] - self.energy[i]), 0.0, 1.0)
        return i, r

    def _cdf(self, l, mu):
        x, p, c = self.tables[l]
        s = np.clip(np.searchsorted(x, mu, side='right') - 1, 0, x.size - 2)
        d = mu - x[s]
        m = (p[s + 1] - p[s]) / (x[s + 1] - x[s])
        out = c[s] + p[s] * d + 0.5 * m * d * d
        return np.where(mu <= x[0], 0.0, np.where(mu >= x[-1], c[-1], out))

    def __call__(self, ia, r, mu):
        """CDF at mu for points with table index ia and factor r."""
        out = np.empty(mu.size)
        for l in np.unique(ia):
            sel = ia == l
            out[sel] = ((1.0 - r[sel]) * self._cdf(l, mu[sel]) +
                        r[sel] * self._cdf(l + 1, mu[sel]))
        return out


def elastic_dense(cdf, A, E, fine, v, band, L, max_pairs=4_000_000):
    """Dense [L, nF] band-to-fine-bin elastic emission sum_i v_i prob_i(bin)
    over incident points i of band band[i], accumulated chunk by chunk so that
    a light target, whose kernel reaches every lower bin (hydrogen), never
    holds all (point, bin) pairs at once."""
    nF = fine.size - 1
    out = np.zeros(L * nF)
    alpha = ((A - 1.0) / (A + 1.0)) ** 2
    span = np.maximum(np.searchsorted(fine, E, side='left') -
                      np.searchsorted(fine, alpha * E, side='right'), 0) + 2
    c0 = 0
    while c0 < E.size:
        cum = np.cumsum(span[c0:])
        c1 = c0 + max(1, int(np.searchsorted(cum, max_pairs)))
        rows, cols, prob = elastic_bins(cdf, A, E[c0:c1], fine, chunk=c1 - c0)
        out += np.bincount(band[c0:c1][rows] * nF + cols, weights=v[c0:c1][rows] * prob,
                           minlength=L * nF)
        c0 = c1
    return out.reshape(L, nF)


def elastic_bins(cdf, A, E, fine, chunk=4000):
    """Stationary-target elastic transfer of incident energies E into the fine
    bins: (rows, cols, prob) with prob the probability of the fine bin."""
    alpha = ((A - 1.0) / (A + 1.0)) ** 2
    nF = fine.size - 1
    R, C, P = [], [], []
    for c0 in range(0, E.size, chunk):
        Ec = E[c0:c0 + chunk]
        lo = alpha * Ec
        jl = np.searchsorted(fine, lo, side='right')       # first edge above lo
        jh = np.searchsorted(fine, Ec, side='left')         # first edge at/above E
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
        keep = np.diff(owner) == 0           # differences within one point list
        own = owner[:-1][keep]
        bin_ = (jl[own] - 1 + pos[:-1][keep])
        prob = dF[keep]
        ok = (bin_ >= 0) & (bin_ < nF) & (prob > 0)
        R.append(own[ok] + c0)
        C.append(bin_[ok])
        P.append(prob[ok])
    return np.concatenate(R), np.concatenate(C), np.concatenate(P)


class BandTables:
    """Emission tables of the bands of build_subgroup() into the fine lift
    bins, per (material index, group)."""

    def __init__(self, rmc, mats, grids, info, fine, n_windows, ne_draws=(8, 64), seed=5,
                 verbose=False):
        import openmc.data
        import openmc.lib
        lib = openmc.data.DataLibrary.from_xml(os.environ['OPENMC_CROSS_SECTIONS'])
        self.fine = np.asarray(fine, float)
        nF = self.fine.size - 1
        self.nF = nF
        self.mats, self.grids, self.info = mats, grids, info
        self.G = len(grids)
        data, cdfs, paths = {}, {}, {}
        self.K_el, self.K_ne, self.nf, self.chi = {}, {}, {}, {}
        self.win = {}
        rng = np.random.default_rng(seed)
        mid_q, w_q = np.polynomial.legendre.leggauss(4)
        for mi, mid in mats.items():
            mat = openmc.lib.materials[mid]
            for g, e in grids.items():
                t0 = time.time()
                Em = np.sqrt(e[:-1] * e[1:])
                du = np.diff(np.log(e))
                band, mass = info[(mi, g)]['band'], info[(mi, g)]['mass']
                L = mass.size
                # windows of the bands (build_subgroup's lethargy windows)
                u = np.log(Em)
                w = np.minimum((n_windows * (u - u[0]) / max(u[-1] - u[0], 1e-30)).astype(int),
                               n_windows - 1)
                bwin = np.zeros(L, dtype=np.int64)
                bwin[band] = w
                self.win[(mi, g)] = bwin
                K = sp.csr_matrix((L, nF))
                nf = {}
                for nuc, N in zip(mat.nuclides, mat.densities):
                    if nuc not in data:
                        entry = lib.get_by_material(nuc)
                        data[nuc] = openmc.data.IncidentNeutron.from_hdf5(entry['path'])
                        paths[nuc] = entry['path']
                        cdfs[nuc] = _AngularCDF(data[nuc])
                    d = data[nuc]
                    sel = N * _xs_on(d, 2, Em)
                    if d.atomic_weight_ratio < 2.0:
                        # light target: dense accumulation (the kernel spans
                        # every lower bin, so the pair list would not fit)
                        Kd = elastic_dense(cdfs[nuc], d.atomic_weight_ratio, Em, self.fine,
                                           sel * du, np.asarray(band, np.int64), L)
                        K = K + sp.csr_matrix(Kd)
                        del Kd
                    else:
                        rows, cols, prob = elastic_bins(cdfs[nuc], d.atomic_weight_ratio, Em, self.fine)
                        v = sel[rows] * du[rows] * prob
                        K = K + sp.csr_matrix((v, (band[rows], cols)), shape=(L, nF))
                    if 18 in d.reactions:
                        nf[nuc] = np.bincount(band, weights=du * N * _nu_fission_on(d, paths[nuc], Em),
                                              minlength=L) / mass
                self.K_el[(mi, g)] = sp.csr_matrix(K.multiply(1.0 / mass[:, None]))
                self.nf[(mi, g)] = nf
                # chi of each fissionable nuclide per window, integrated over
                # the fine bins (4-point Gauss-Legendre per bin)
                if nf:
                    a, b = self.fine[:-1], self.fine[1:]
                    pts = (0.5 * (a + b)[:, None] + 0.5 * (b - a)[:, None] * mid_q[None, :]).ravel()
                    wts = (0.5 * (b - a)[:, None] * w_q[None, :])
                    ch = {}
                    for nuc in nf:
                        rows_ = []
                        for k in range(n_windows):
                            sel_w = w == k
                            if not sel_w.any():
                                rows_.append(np.zeros(nF))
                                continue
                            Ew = math.exp(0.5 * (u[sel_w][0] + u[sel_w][-1]))
                            f = rmc.fission_chi(mid, nuc, Ew, pts).reshape(nF, 4)
                            rows_.append((f * wts).sum(axis=1))
                        ch[nuc] = np.array(rows_)
                    self.chi[(mi, g)] = ch
                # non-elastic scattering, by draws of the sampler route
                Kn = np.zeros((L, nF))
                prod, _ = rmc.channel_production(mid, Em)
                pne = prod['inelastic']
                if np.any(pne > 0):
                    tot = np.bincount(band, weights=du * pne, minlength=L)
                    n_E, n_s = ne_draws
                    for k in np.flatnonzero(tot > 0):
                        ib = np.flatnonzero(band == k)
                        pw = du[ib] * pne[ib]
                        pick = ib[rng.choice(ib.size, size=n_E, p=pw / pw.sum())]
                        h = np.zeros(nF)
                        for i in pick:
                            dr = rmc.sample_sampler_route(mid, Em[i], np.array([0.0, 0.0, 1.0]), n_s,
                                                          seed=int(rng.integers(1 << 40)))
                            ok = dr['kind'] == 2      # CHANNEL_KINDS 'inelastic'
                            j = np.searchsorted(self.fine, dr['E'][ok], side='right') - 1
                            good = (j >= 0) & (j < nF)
                            # production of the draw relative to the band's mean
                            np.add.at(h, j[good], dr['production'][ok][good] / pne[i])
                        Kn[k] = tot[k] / mass[k] * h / (n_E * n_s)
                self.K_ne[(mi, g)] = sp.csr_matrix(Kn)
                if verbose:
                    print(f'  tables material {mi} group {g}: {L} bands, '
                          f'{self.K_el[(mi, g)].nnz} elastic entries, {time.time() - t0:.1f} s',
                          flush=True)

    def fission(self, mi, g, Phi):
        """Production into the fine bins of band fluxes Phi [n, L]."""
        out = np.zeros((Phi.shape[0], self.nF))
        nf = self.nf.get((mi, g), {})
        if not nf:
            return out
        bwin = self.win[(mi, g)]
        W = self.chi[(mi, g)][next(iter(nf))].shape[0]
        for nuc, v in nf.items():
            per_win = np.zeros((Phi.shape[0], W))
            for k in range(W):
                sel = bwin == k
                per_win[:, k] = Phi[:, sel] @ v[sel]
            out += per_win @ self.chi[(mi, g)][nuc]
        return out

    def nu_fission(self, mi, g):
        nf = self.nf.get((mi, g), {})
        L = self.info[(mi, g)]['mass'].size
        return sum(nf.values()) if nf else np.zeros(L)

    def collide(self, Phi, offset, region_mat, which=('el', 'ne', 'fp')):
        """Emission into the fine bins by region (region-integrated if Phi is):
        dict of [R, nF] arrays for the kinds asked."""
        R = Phi.shape[0]
        out = {w: np.zeros((R, self.nF)) for w in which}
        for mi in self.mats:
            rs = np.flatnonzero(region_mat == mi)
            if rs.size == 0:
                continue
            for g in range(self.G):
                P = Phi[rs, offset[g]:offset[g + 1]]
                P = P[:, :self.info[(mi, g)]['mass'].size]
                if 'el' in which:
                    out['el'][rs] += (self.K_el[(mi, g)].T @ P.T).T
                if 'ne' in which:
                    out['ne'][rs] += (self.K_ne[(mi, g)].T @ P.T).T
                if 'fp' in which:
                    out['fp'][rs] += self.fission(mi, g, P)
        return out


def overlap_maps(grids, info, fine, mi0):
    """fine -> band (A_g [nF, L_g]: fraction of the fine bin's eV width in the
    band) and band -> fine (B_g [L_g, nF]: fraction of the band's lethargy in
    the fine bin), per group."""
    nF = fine.size - 1
    A, B = {}, {}
    for g, e in grids.items():
        band, mass = info[(mi0, g)]['band'], info[(mi0, g)]['mass']
        L = mass.size
        # union bin i overlaps fine bins between searchsorted positions
        j0 = np.searchsorted(fine, e[:-1], side='right') - 1
        j1 = np.searchsorted(fine, e[1:], side='left') - 1
        rows, cols, eV, lu = [], [], [], []
        for off in range(int((j1 - j0).max()) + 1):
            j = j0 + off
            ok = (j <= j1) & (j >= 0) & (j < nF)
            i = np.flatnonzero(ok)
            jj = j[ok]
            lo = np.maximum(e[i], fine[jj])
            hi = np.minimum(e[i + 1], fine[jj + 1])
            pos = hi > lo
            rows.append(i[pos]), cols.append(jj[pos])
            eV.append((hi - lo)[pos]), lu.append(np.log(hi[pos] / lo[pos]))
        rows, cols = np.concatenate(rows), np.concatenate(cols)
        eV, lu = np.concatenate(eV), np.concatenate(lu)
        dE = np.diff(fine)
        A[g] = sp.csr_matrix((eV / dE[cols], (cols, band[rows])), shape=(nF, L))
        B[g] = sp.csr_matrix((lu / mass[band[rows]], (band[rows], cols)), shape=(L, nF))
    return A, B


# ---------------------------------------------------------------------------
# Low-order iteration
# ---------------------------------------------------------------------------

def group_of_fine(fine, edges):
    return np.clip(np.searchsorted(edges, 0.5 * (fine[:-1] + fine[1:]), side='right') - 1,
                   0, len(edges) - 2)


def low_order(rmc, tables, offset, region_mat, V, emission0, k0, n_iter, n_rays, n_avg, seed,
              dead=40.0, active=200.0, verbose=True):
    """Band field by source iteration with group rebalance. emission0 [R, nF]
    is the initial emission per unit volume (s + f/k). Returns the averaged
    band fluxes (region-integrated, production normalized to 1) and k."""
    G = tables.G
    fine = tables.fine
    edges = np.array(rmc.field_groups())
    gof = group_of_fine(fine, edges)
    R = len(region_mat)
    NL = int(offset[-1])
    A = tables.A
    # band total cross section per region
    D = np.zeros((R, NL))
    for mi in tables.mats:
        rs = region_mat == mi
        for g in range(G):
            Dg = tables.Dsig[(mi, g)]
            D[rs, offset[g]:offset[g] + Dg.size] = Dg
    e = emission0.copy()
    k = k0
    acc, n_acc, hist = np.zeros((R, NL)), 0, []
    for it in range(n_iter):
        t0 = time.time()
        q = np.zeros((R, NL))
        for g in range(G):
            q[:, offset[g]:offset[g] + A[g].shape[1]] = (A[g].T @ e.T).T
        Phi, _ = rmc.band_sweep(n_rays, dead=dead, active=active, seed=seed + it, source=q)
        # emission by source group: per group, collide that group's flux
        S = np.zeros((G, G))
        F = np.zeros((G, G))
        Tg = np.zeros(G)
        parts_s, parts_f = [], []
        for g in range(G):
            Pg = np.zeros_like(Phi)
            Pg[:, offset[g]:offset[g + 1]] = Phi[:, offset[g]:offset[g + 1]]
            c = tables.collide(Pg, offset, region_mat)
            s = c['el'] + c['ne']
            parts_s.append(s)
            parts_f.append(c['fp'])
            S[g] = np.bincount(gof, weights=s.sum(axis=0), minlength=G)
            F[g] = np.bincount(gof, weights=c['fp'].sum(axis=0), minlength=G)
            Tg[g] = (Phi[:, offset[g]:offset[g + 1]] * D[:, offset[g]:offset[g + 1]]).sum()
        # T f = S^T f + F^T f / lam: generalized eigenproblem, dominant lam
        M = np.linalg.solve(np.diag(Tg) - S.T, F.T)
        w, vecs = np.linalg.eig(M)
        i = int(np.argmax(w.real))
        lam = float(w[i].real)
        f = np.abs(vecs[:, i].real)
        f = f / (f @ F.sum(axis=1))          # production normalized to 1
        k = lam
        Phi_n = Phi.copy()
        for g in range(G):
            Phi_n[:, offset[g]:offset[g + 1]] *= f[g]
        s = sum(f[g] * parts_s[g] for g in range(G))
        fp = sum(f[g] * parts_f[g] for g in range(G))
        e = (s + fp / k) / V[:, None]
        if it >= n_iter - n_avg:
            acc += Phi_n
            n_acc += 1
        hist.append(dict(k=k, f=f.tolist(), t=time.time() - t0))
        if verbose:
            print(f'  iteration {it:3d}  k {k:.5f}  rebalance {np.round(f / f.mean(), 3)}  '
                  f'{time.time() - t0:.1f} s', flush=True)
    return acc / n_acc, hist


# ---------------------------------------------------------------------------
# Field files
# ---------------------------------------------------------------------------

def band_emission(tables, Phi, offset, region_mat, V):
    """(s, f) per unit volume by fine bin, and the balance k = P / L, for
    region-integrated band fluxes Phi."""
    c = tables.collide(Phi, offset, region_mat)
    return (c['el'] + c['ne']) / V[:, None], c['fp'] / V[:, None]


def band_balance(tables, Phi, offset, region_mat):
    """Production and net loss (collisions less scattering production) of the
    band fluxes."""
    c = tables.collide(Phi, offset, region_mat)
    P = c['fp'].sum()
    coll = 0.0
    for mi in tables.mats:
        rs = region_mat == mi
        for g in range(tables.G):
            Dg = tables.Dsig[(mi, g)]
            coll += (Phi[rs, offset[g]:offset[g] + Dg.size] * Dg).sum()
    return float(P), float(coll - c['el'].sum() - c['ne'].sum())


def write_field(files, out_dir, s, f, k, Phi, offset, tables, region_mat, V):
    """Write the band field: field file (Q_s, Q_f = f / k, phi, k_mg), lift
    file with one row per region, and the volume file with its scale."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fine = tables.fine
    dE = np.diff(fine)
    with h5py.File(files['lifts']) as lf:
        edges = lf['group_edges'][()]
        base = {key: lf[key][()] for key in ('h_s', 'h_f', 'h_phi')}
        base_ids = lf['material_ids'][()]
    G = len(edges) - 1
    gof = group_of_fine(fine, edges)
    R = s.shape[0]
    nF = fine.size - 1
    qf = f / k
    Qs = np.stack([np.bincount(gof, weights=row, minlength=G) for row in s])
    Qf = np.stack([np.bincount(gof, weights=row, minlength=G) for row in qf])
    # flux per unit volume by fine bin: flat per lethargy within each band
    phi_fine = np.zeros((R, nF))
    for g in range(G):
        L = tables.B[g].shape[0]
        phi_fine += (tables.B[g].T @ Phi[:, offset[g]:offset[g] + L].T).T
    phi_fine /= V[:, None]
    phi = np.stack([np.bincount(gof, weights=row, minlength=G) for row in phi_fine])

    def lift(x, X):
        h = x / np.maximum(X[:, gof], 1e-300) / dE[None, :]
        # keep a small floor where the group has content: the forward
        # points' tag-f partner needs the source lift wherever a band of the
        # source has mass
        for g in range(G):
            sel = gof == g
            mean = np.where(X[:, g] > 0, 1.0 / (edges[g + 1] - max(edges[g], fine[0])), 0.0)
            h[:, sel] = np.maximum(h[:, sel], 1e-6 * mean[:, None])
            mass = (h[:, sel] * dE[sel]).sum(axis=1)
            h[:, sel] /= np.where(mass > 0, mass, 1.0)[:, None]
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
        mid = np.concatenate([base_ids, np.where(region_mat >= 0,
                                                 _material_ids(files)[np.maximum(region_mat, 0)], base_ids[0])])
        lf['material_ids'] = mid.astype(np.int32)
        for key, h in (('h_s', hs), ('h_f', hf), ('h_phi', hp)):
            lf[key] = np.concatenate([base[key], h.ravel()])
        lf['region_rows'] = (nB + np.arange(R)).astype(np.int32)
    vols = out_dir / 'rmc_volumes.h5'
    shutil.copy(files['volumes'], vols)
    with h5py.File(vols, 'r+') as vf:
        vf.attrs['scale'] = (1.0 / k) / float(np.sum(V[:, None] * Qf))
    return dict(files, field=field, lifts=lifts, volumes=vols)


def _material_ids(files):
    import openmc.lib
    return np.array([int(m) for m in openmc.lib.materials])


# ---------------------------------------------------------------------------
# Session helpers
# ---------------------------------------------------------------------------

def setup(rmc, files, b, m, spacing='log'):
    """Group edges, material indices, region materials, union grids and the
    band library (loaded in slots 0 and 1, with the loaded field's sources)."""
    import openmc.lib
    import resolve_basis as rb
    edges = np.array(rmc.field_groups())
    edges[0] = 1e-5
    mats = {i: int(mm) for i, mm in enumerate(openmc.lib.materials)}
    id2i = {v: i for i, v in mats.items()}
    with h5py.File(files['field']) as f:
        mid = f['regions/material_id'][()]
    region_mat = np.array([id2i.get(int(x), -1) for x in mid])
    grids = {g: rb.union_grid(NUCLIDES, edges[g], edges[g + 1]) for g in range(len(edges) - 1)}
    blocks, cross, sources, info = rb.build_subgroup(rmc, mats, region_mat, grids, b, m,
                                                     spacing=spacing)
    bands = {key: (v['band'], v['mass'], v['sigma_el']) for key, v in info.items()}
    for slot in (0, 1):
        rmc.resolve_load(len(mats), len(edges) - 1, blocks, cross, sources, slot=slot, bands=bands)
    return dict(edges=edges, mats=mats, region_mat=region_mat, grids=grids, info=info,
                blocks=blocks)


def load_tables(rmc, files, ctx, b, m, cache=None, verbose=True):
    """BandTables for the context, with the overlap maps and band total cross
    sections, cached in a pickle."""
    import pickle
    if cache is not None and Path(cache).exists():
        class _Unpickler(pickle.Unpickler):
            def find_class(self, module, name):
                return BandTables if name == 'BandTables' else super().find_class(module, name)
        with open(cache, 'rb') as fh:
            return _Unpickler(fh).load()
    with h5py.File(files['lifts']) as f:
        fine = f['fine_edges'][()]
    t = BandTables(rmc, ctx['mats'], ctx['grids'], ctx['info'], fine, b, verbose=verbose)
    t.A, t.B = overlap_maps(ctx['grids'], ctx['info'], fine, next(iter(ctx['mats'])))
    t.Dsig = {key: blk[2] for key, blk in ctx['blocks'].items()}
    if cache is not None:
        with open(cache, 'wb') as fh:
            pickle.dump(t, fh)
    return t


def offsets(tables):
    off = [0]
    for g in range(tables.G):
        off.append(off[-1] + max(tables.info[(mi, g)]['mass'].size for mi in tables.mats))
    return np.array(off)


def initial_emission(rmc, files, tables, region_mat):
    """The loaded (multigroup) field's emission per unit volume by fine bin,
    tag s plus tag f."""
    fine = tables.fine
    mid = 0.5 * (fine[:-1] + fine[1:])
    dE = np.diff(fine)
    edges = np.array(rmc.field_groups())
    gof = group_of_fine(fine, edges)
    R = len(region_mat)
    e = np.zeros((R, fine.size - 1))
    for r in range(R):
        for t in 'sf':
            Q = rmc.field_emission(r, t)
            h = rmc.field_shape(np.full(mid.size, r), mid, t)
            e[r] += Q[gof] * h * dE
    return e


def field_cells(rmc, tables, V):
    """The loaded field's emission by (region, fine bin), region-integrated
    (volume times scaled emission times the lift's bin mass): F_s, F_f."""
    fine = tables.fine
    mid = 0.5 * (fine[:-1] + fine[1:])
    dE = np.diff(fine)
    edges = np.array(rmc.field_groups())
    gof = group_of_fine(fine, edges)
    out = {}
    for t in 'sf':
        X = np.zeros((len(V), fine.size - 1))
        for r in range(len(V)):
            Q = rmc.field_emission(r, t)
            h = rmc.field_shape(np.full(mid.size, r), mid, t)
            X[r] = V[r] * Q[gof] * h * dE
        out[t] = X
    return out


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

def band_work(files, b, m):
    # RMC_BAND_VARIANT selects a variant of the band field written next to
    # it (band_field_{b}x{m}_{variant}), e.g. one with other lifts
    v = os.environ.get('RMC_BAND_VARIANT', '')
    return Path(files['work']) / (f'band_field_{b}x{m}' + (f'_{v}' if v else ''))


def build(rmc, files, b, m, out, k0, iterations=40, rays=20, average=25, seed=1, verbose=True):
    """Build and write the band field from the loaded (multigroup) field of
    files. Returns the band field's files and a summary."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    ctx = setup(rmc, files, b, m)
    t0 = time.time()
    tables = load_tables(rmc, files, ctx, b, m, cache=out / 'tables.pkl', verbose=verbose)
    t_tables = time.time() - t0
    with h5py.File(files['volumes']) as f:
        V = f['V_A'][()]
    off = offsets(tables)
    e0 = initial_emission(rmc, files, tables, ctx['region_mat'])
    e0 *= 1.0 / np.sum(V[:, None] * e0)
    Phi, hist = low_order(rmc, tables, off, ctx['region_mat'], V, e0, k0, iterations, rays,
                          average, seed=seed, verbose=verbose)
    s, f = band_emission(tables, Phi, off, ctx['region_mat'], V)
    P, Lnet = band_balance(tables, Phi, off, ctx['region_mat'])
    k = P / Lnet
    new = write_field(files, out, s, f, k, Phi, off, tables, ctx['region_mat'], V)
    np.save(out / 'Phi.npy', Phi)
    info = dict(k=k, P=P, L=Lnet, k0=k0, hist=hist, t_tables=t_tables)
    (out / 'build.json').write_text(json.dumps(info, indent=1))
    return new, info


def bracket(rmc, files, band, b, m, sweeps=16, rays=40, seed=1, verbose=True):
    """With the band field of `band` loaded: Phi^y of its tag-y source (band
    sweeps, tags 1 and 2), E_y = Phi^y K_el, P_y = Phi^y K_fp and the
    field's own F_s, F_f by (region, fine bin), with the sweeps' errors;
    saved to bracket.npz next to the band field. files: the multigroup
    field's (for the cached tables)."""
    out = Path(band['field']).parent
    ctx = setup(rmc, band, b, m)
    tables = load_tables(rmc, files, ctx, b, m, cache=out / 'tables.pkl', verbose=verbose)
    # running sums (memory does not grow with the number of sweeps); per-sweep
    # totals give the error of totals, which the per-bin errors (correlated
    # within a sweep) do not
    Es = Eq = Ps = Pq = None
    tot = []
    t0 = time.time()
    for i in range(sweeps):
        Ey, Py = [], []
        for tag in (1, 2):
            Phi, off = rmc.band_sweep(rays, dead=40.0, active=200.0, seed=seed + 17 * i + tag,
                                      tags=tag)
            c = tables.collide(Phi, off, ctx['region_mat'], which=('el', 'fp'))
            Ey.append(np.asarray(c['el']))
            Py.append(np.asarray(c['fp']))
        Ey, Py = np.array(Ey), np.array(Py)
        if Es is None:
            Es, Eq, Ps, Pq = np.zeros_like(Ey), np.zeros_like(Ey), np.zeros_like(Py), np.zeros_like(Py)
        Es += Ey; Eq += Ey * Ey; Ps += Py; Pq += Py * Py
        tot.append((float(Ey.sum()), float(Py.sum())))
    T = time.time() - t0
    n = sweeps
    E_mean, P_mean = Es / n, Ps / n
    sd = lambda s1, s2: np.sqrt(np.maximum(s2 / n - (s1 / n) ** 2, 0.0) * n / max(n - 1, 1) / n)
    tot = np.array(tot)
    with h5py.File(band['volumes']) as f:
        V = f['V_A'][()]
    F = field_cells(rmc, tables, V)
    with h5py.File(band['field']) as f:
        k_band = float(f.attrs['k_mg'])
    res = dict(E=E_mean, P=P_mean, E_err=sd(Es, Eq), P_err=sd(Ps, Pq), F_s=F['s'], F_f=F['f'], time=T,
               n=n, k=k_band, E_total_err=tot[:, 0].std(ddof=1) / math.sqrt(n) if n > 1 else 0.0,
               P_total_err=tot[:, 1].std(ddof=1) / math.sqrt(n) if n > 1 else 0.0)
    np.savez(out / 'bracket.npz', **res)
    return res


def band_files(files, b, m):
    d = band_work(files, b, m)
    return dict(files, field=d / 'rmc_field.h5', lifts=d / 'rmc_lifts.h5',
                volumes=d / 'rmc_volumes.h5')


def cmd_build(args, w, files, k_mg):
    import openmc.lib.rmc as rmc
    import pipeline
    b, m = map(int, args.b_m.split('x'))
    out = band_work(files, b, m)
    with pipeline.ce_session(w.model, w.mesh, out / 'session_build'):
        rmc.field_load(files['field'], files['lifts'], files['volumes'])
        _, info = build(rmc, files, b, m, out, k_mg, args.iterations, args.rays, args.average,
                        args.seed)
        rmc.field_free()
    print(f"band field: k (balance of the averaged flux) {info['k']:.5f}, "
          f"tables {info['t_tables']:.0f} s", flush=True)


def cmd_bracket(args, w, files, k_mg):
    import openmc.lib.rmc as rmc
    import pipeline
    b, m = map(int, args.b_m.split('x'))
    bf = band_files(files, b, m)
    with pipeline.ce_session(w.model, w.mesh, band_work(files, b, m) / 'session_bracket'):
        rmc.field_load(bf['field'], bf['lifts'], bf['volumes'])
        r = bracket(rmc, files, bf, b, m, args.sweeps, args.rays, args.seed)
        rmc.field_free()
    Em, Pm, k = r['E'], r['P'], r['k']
    bs = Em[0] + Em[1] - r['F_s']
    bfv = (Pm[0] + Pm[1]) / k - r['F_f']
    print(json.dumps(dict(time=r['time'], E=[float(x.sum()) for x in Em],
                          P=[float(x.sum()) for x in Pm],
                          F=[float(r['F_s'].sum()), float(r['F_f'].sum())],
                          bracket_s=[float(bs.sum()), float(np.abs(bs).sum())],
                          bracket_f=[float(bfv.sum()), float(np.abs(bfv).sum())])), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('command', choices=['build', 'bracket'])
    p.add_argument('--work', default='pincell')
    p.add_argument('--b-m', default='32x16', help='windows x levels of the bands')
    p.add_argument('--iterations', type=int, default=40)
    p.add_argument('--average', type=int, default=20)
    p.add_argument('--rays', type=int, default=20)
    p.add_argument('--sweeps', type=int, default=16)
    p.add_argument('--seed', type=int, default=1)
    args = p.parse_args()
    import fine_lifts as fl
    w, files, k_mg = fl.fine_lift_files(args.work, FINE)
    {'build': cmd_build, 'bracket': cmd_bracket}[args.command](args, w, files, k_mg)


if __name__ == '__main__':
    # run through the module so that pickled tables name band_field.BandTables
    import band_field
    band_field.main()
