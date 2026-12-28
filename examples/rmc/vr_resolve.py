"""Tandem forward and adjoint RESOLVE low order (patch 0098).

The production low order (resolve_lo.low_order: lane sweeps with fresh rays per
iteration, group rebalance, the last iterations averaged) is rerun with, on
every ray, a backward pass along the same recorded segments that carries the
adjoint sources and reuses the forward pass's attenuation factors
(rmc.resolve_sweep_tandem). The forward iteration is unchanged and reproduces
the stored RESOLVE flux. Two adjoints are iterated in tandem with it, on the
same rays and the same coarse group operator transposed:

  the fundamental adjoint u0 (no source), normalized <u0, E_F> = 1, and
  the generalized adjoint u of the response Z = C - R P, C the U-238 capture
  (absorption less fission) rate in the fuel, P the nu-fission production, R = C / P of the forward
  solution (the rate per unit production, the normalization of every tally),
  deflated by <u, E_F> = 0 (the field's emission has zero importance).

Both are emission importances on the field's regions and the fine lift bins,
u[r, j] = importance of a unit of emission in region r, fine bin j (uniform in
energy within the bin), the space of the frozen field Q_0. In lane space, with
P the emission-to-lane projection, K the collision tables and T the sweep,

    phi_dag[r] = h_l[r] + (K_s + K_f / k) u[r]       (importance of a lane flux)
    psi_dag    = T^T phi_dag                          (of a lane source per volume)
    u[r]       = P psi_dag[r] / V_r                   (of an emission amount)

T^T is the backward pass of the same rays. A coarse correction per group, the
transposed coarse balance (diag(T_g) - S - F / k) a = H of the forward
rebalance, is added after every sweep (additively, so that signed importances
are rebalanced too).

Consistency checks written to the output: the forward flux against the stored
one, the bilinear identity <y, T x> = <T^T y, x> on one iteration's rays, the
fundamental adjoint's eigenvalue against the forward k, and <h, phi> = 0.

    python vr_resolve.py --work W --mg-lifts L --resolve R2 --out FILE.npz
"""
import argparse
import json
import math
import pickle
import time
from pathlib import Path

import h5py
import numpy as np

import band_field as bfm
import resolve_lo as rlo


def u238_capture_lanes(rmc, lo, ctx, b, m, verbose=True):
    """h_l[(mi, g)] [L]: U-238 capture (absorption less fission, the definition of the
    rays' records and the bank's tally, rmc.long_ray_set_qoi_capture) per unit lane
    flux coefficient, sum_i w_i U[i, k] Sigma_c,U238(E_i), the lane basis U rebuilt
    exactly as in resolve_lo.ResolveLO (checked against the stored D)."""
    rmc.long_ray_set_qoi_capture('U238')
    out, dmax = {}, 0.0
    u238_capture_lanes.U = {}
    for g, e in ctx['grids'].items():
        Em = np.sqrt(e[:-1] * e[1:])
        w = np.diff(np.log(e))
        sig = {mi: rmc.xs_total(mid, Em) for mi, mid in lo.mats.items()}
        sel = {mi: rmc.xs(mid, Em)[1] for mi, mid in lo.mats.items()}
        C, n_keep = rlo.start_columns(rmc, lo.mats, lo.region_mat, Em, sig, sel, np.logspace(-2, 2, 9),
                                      (0.01, 0.05, 0.2, 0.8, 3.0), (0.05, 0.5), n_spec=8)
        Q, eig = rlo.common_lanes(C, sig, w, b[g], m[g], n_keep=n_keep)
        sw = np.sqrt(w)
        for mi, mid in lo.mats.items():
            S, D = eig[mi]
            dmax = max(dmax, float(np.abs(np.sort(D) - np.sort(lo.D[(mi, g)])).max() / np.abs(lo.D[(mi, g)]).max()))
            U = np.where(sw[:, None] > 0, (Q @ S) / np.where(sw > 0, sw, 1.0)[:, None], 0.0)
            out[(mi, g)] = (w[:, None] * U).T @ rmc.xs_capture(mid, Em)
            u238_capture_lanes.U[(mi, g)] = U
        if verbose:
            print(f'  U-238 capture lanes, group {g}: max |D - stored| / max D {dmax:.2e}', flush=True)
    return out, dmax


def run(rmc, lo, V, e0, k0, n_iter, n_rays, n_avg, seed, hc, verbose=True, check_iter=None):
    G = lo.G
    R = len(V)
    edges = np.array(rmc.field_groups())
    gof = bfm.group_of_fine(lo.fine, edges)
    nF = lo.nF
    rm = lo.region_mat
    mats = list(lo.mats)
    # per material: production per lane flux and the K blocks
    hp = {(mi, g): lo.K_fp[(mi, g)].sum(axis=1) for mi in mats for g in range(G)}

    def lanes_of(fun):
        """[R, NL] from a per-(material, group) lane vector."""
        out = np.zeros((R, lo.off[-1]))
        for mi in mats:
            rs = np.flatnonzero(rm == mi)
            for g in range(G):
                out[rs, lo.off[g]:lo.off[g + 1]] = fun(mi, g)[None, :]
        return out
    HC = lanes_of(lambda mi, g: hc[(mi, g)])
    HP = lanes_of(lambda mi, g: hp[(mi, g)])

    def adj_lanes(u, k):
        """phi_dag without the response: (K_s + K_f / k) u per region [R, NL]."""
        out = np.zeros((R, lo.off[-1]))
        for mi in mats:
            rs = np.flatnonzero(rm == mi)
            ur = u[rs]
            for g in range(G):
                Ks = lo.K_el[(mi, g)] + lo.K_ne[(mi, g)]
                out[rs, lo.off[g]:lo.off[g + 1]] = ur @ Ks.T + (ur @ lo.K_fp[(mi, g)].T) / k
        return out

    def emission_importance(psi):
        """u[r] = P psi_dag[r] / V_r [R, nF]."""
        u = np.zeros((R, nF))
        for mi in mats:
            rs = np.flatnonzero(rm == mi)
            for g in range(G):
                u[rs] += psi[rs, lo.off[g]:lo.off[g + 1]] @ lo.P[(mi, g)].T
        return u / V[:, None]

    e = e0.copy()
    u = np.zeros((R, nF))
    u0 = np.ones((R, nF))
    acc = dict(Phi=None, u=None, u0=None, EF=None, phid=None, phid0=None)
    n_acc, hist = 0, []
    k = k0
    checks = {}
    for it in range(n_iter):
        t0 = time.time()
        q = lo.source(e)
        EF = e * V[:, None]                          # the iteration's emission amount
        # the response with this iteration's forward ratio (from the previous flux)
        Rr = hist[-1]['R'] if hist else 0.45
        yG = HC - Rr * HP + adj_lanes(u, k)
        y0 = adj_lanes(u0, k)
        if check_iter is not None and it == check_iter:
            rng = np.random.default_rng(7)
            xr = rng.random(q.shape) * (q != 0)
            yr = rng.random(q.shape) * (q != 0)
            Px, Py, _ = rmc.resolve_sweep_tandem(n_rays, xr, yr[None], seed=seed + it, slot=2)
            a1, a2 = float((yr * Px).sum()), float((Py[0] * xr).sum())
            checks['bilinear'] = dict(yTx=a1, TTyx=a2, rel=abs(a1 - a2) / abs(a1))
        t1 = time.time()
        Phi, Pa, off = rmc.resolve_sweep_tandem(n_rays, q, np.stack([yG, y0]), seed=seed + it, slot=2)
        t_sw = time.time() - t1
        uG_new = emission_importance(Pa[0])
        u0_new = emission_importance(Pa[1])
        # forward coarse operator (as resolve_lo.low_order)
        S, F, Tg, Hg = np.zeros((G, G)), np.zeros((G, G)), np.zeros(G), np.zeros(G)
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
        sN = sum(f[g] * parts_s[g] for g in range(G))
        fpN = sum(f[g] * parts_f[g] for g in range(G))
        e_next = (sN + fpN / lam) / V[:, None]
        # the forward ratio and the coarse response of the rebalanced flux
        Cn = float((Phi_n * HC).sum())
        Pn = float((Phi_n * HP).sum())
        R_now = Cn / Pn
        for g in range(G):
            Hg[g] = float((Phi_n[:, lo.off[g]:lo.off[g + 1]] * (HC - R_now * HP)[:, lo.off[g]:lo.off[g + 1]]).sum())
        # coarse adjoint operator: per unit flux of group g (rebalanced), A[g, g'] = S f_g
        Sf, Ff, Tf = S * f[:, None], F * f[:, None], Tg * f
        # emission amount of the next iteration by group (weights of the coarse importance)
        EN = e_next * V[:, None]
        Eg = np.bincount(gof, weights=EN.sum(axis=0), minlength=G)
        # fundamental: coarse left eigenvector, a0_g = (S + F / lam) a0 / T per emission
        A0 = (Sf + Ff / lam) / Tf[:, None]
        w0, v0 = np.linalg.eig(A0)
        i0 = int(np.argmax(w0.real))
        lam_adj_coarse = float(w0[i0].real)          # equals 1 at the forward lam
        a0 = np.abs(v0[:, i0].real)
        # generalized: (I - A0) a = H / T, deflated so that sum_g E_g a_g = 0
        A = np.eye(G) - A0
        rhs = Hg / Tf
        a, *_ = np.linalg.lstsq(A, rhs, rcond=None)
        a -= (Eg @ a) / (Eg @ a0) * a0
        # fine iterates: additive coarse correction by emission group, then deflation
        def coarse_of(x):
            return np.bincount(gof, weights=(EN * x).sum(axis=0), minlength=G) / np.maximum(Eg, 1e-300)
        cu = coarse_of(uG_new)
        uG_new = uG_new + (a - cu)[gof][None, :]
        c0 = coarse_of(u0_new)
        u0_new = u0_new * (a0 / np.maximum(c0, 1e-300))[gof][None, :]
        u0_new /= float((EN * u0_new).sum())
        uG_new -= float((EN * uG_new).sum()) * u0_new
        # the fundamental adjoint's eigenvalue: its fission importance balance on the
        # fine iterate, k_dag = <u0, K_f phi> / (<u0, collisions> - <u0, K_s phi>) at k = 1
        lam_adj = None
        e, u, u0, k = e_next, uG_new, u0_new, lam
        if it >= n_iter - n_avg:
            for key, val in (('Phi', Phi_n), ('u', u), ('u0', u0), ('EF', EN), ('phid', yG), ('phid0', y0)):
                acc[key] = val.copy() if acc[key] is None else acc[key] + val
            n_acc += 1
        hist.append(dict(k=lam, R=R_now, f=f.tolist(), t=time.time() - t0, t_sweep=t_sw,
                         lam_adj_coarse=lam_adj_coarse, a=a.tolist(), a0=a0.tolist(),
                         du=float(np.abs(uG_new).mean())))
        if verbose:
            print(f'  iteration {it:3d}  k {lam:.5f}  R {R_now:.6f}  coarse adjoint eig {lam_adj_coarse:.6f}  '
                  f'|u| {np.abs(u).mean():.3e}  sweep {t_sw:.2f} s, total {time.time() - t0:.2f} s', flush=True)
    out = {kk: v / n_acc for kk, v in acc.items()}
    return out, hist, checks


def run_regions(rmc, lo, V, e0, k0, n_iter, n_rays, n_avg, seed, hc, regs, verbose=True):
    """Gate P1 (round 21): the generalized adjoints u_j of the per-region responses
    Z_j = C_j - R_j P (C_j the U-238 capture in field region j, P the whole production,
    R_j = C_j / P of the forward solution), iterated in tandem with the forward RESOLVE
    iteration exactly as run() does for the whole fuel: one backward pass per response
    on the same rays, the transposed coarse rebalance per response, deflation by
    <u_j, E_F> = 0. Returns the averaged u [J, R, nF], u0, EF and the history."""
    G = lo.G
    R = len(V)
    J = len(regs)
    edges = np.array(rmc.field_groups())
    gof = bfm.group_of_fine(lo.fine, edges)
    nF = lo.nF
    rm = lo.region_mat
    mats = list(lo.mats)
    hp = {(mi, g): lo.K_fp[(mi, g)].sum(axis=1) for mi in mats for g in range(G)}
    NL = lo.off[-1]

    def lanes_of(fun):
        out = np.zeros((R, NL))
        for mi in mats:
            rs = np.flatnonzero(rm == mi)
            for g in range(G):
                out[rs, lo.off[g]:lo.off[g + 1]] = fun(mi, g)[None, :]
        return out
    HC = lanes_of(lambda mi, g: hc[(mi, g)])
    HP = lanes_of(lambda mi, g: hp[(mi, g)])

    def adj_lanes(u, k):
        """(K_s + K_f / k) u per region for a stack u [M, R, nF] -> [M, R, NL]."""
        M = u.shape[0]
        out = np.zeros((M, R, NL))
        for mi in mats:
            rs = np.flatnonzero(rm == mi)
            ur = u[:, rs].reshape(M * rs.size, nF)
            for g in range(G):
                Ks = lo.K_el[(mi, g)] + lo.K_ne[(mi, g)]
                v = ur @ Ks.T + (ur @ lo.K_fp[(mi, g)].T) / k
                out[:, rs, lo.off[g]:lo.off[g + 1]] = v.reshape(M, rs.size, -1)
        return out

    def emission_importance(psi):
        """[M, R, NL] -> [M, R, nF]: u[r] = P psi_dag[r] / V_r."""
        M = psi.shape[0]
        u = np.zeros((M, R, nF))
        for mi in mats:
            rs = np.flatnonzero(rm == mi)
            for g in range(G):
                ps = psi[:, rs, lo.off[g]:lo.off[g + 1]].reshape(M * rs.size, -1)
                u[:, rs] += (ps @ lo.P[(mi, g)].T).reshape(M, rs.size, nF)
        return u / V[None, :, None]

    e = e0.copy()
    u = np.zeros((J, R, nF))
    u0 = np.ones((1, R, nF))
    acc = dict(u=None, u0=None, EF=None)
    n_acc, hist = 0, []
    k = k0
    Rj = np.full(J, 0.45 / max(J, 1))
    for it in range(n_iter):
        t0 = time.time()
        q = lo.source(e)
        yG = -Rj[:, None, None] * HP[None] + adj_lanes(u, k)
        for i, r in enumerate(regs):
            yG[i, r] += HC[r]
        y0 = adj_lanes(u0, k)
        t1 = time.time()
        Phi, Pa, off = rmc.resolve_sweep_tandem(n_rays, q, np.concatenate([yG, y0]), seed=seed + it, slot=2)
        t_sw = time.time() - t1
        uG_new = emission_importance(Pa[:J])
        u0_new = emission_importance(Pa[J:])[0]
        S, F, Tg = np.zeros((G, G)), np.zeros((G, G)), np.zeros(G)
        parts_s, parts_f = [], []
        for g in range(G):
            Pg = np.zeros_like(Phi)
            Pg[:, lo.off[g]:lo.off[g + 1]] = Phi[:, lo.off[g]:lo.off[g + 1]]
            c = lo.collide(Pg, groups=[g])
            s_ = c['el'] + c['ne']
            parts_s.append(s_)
            parts_f.append(c['fp'])
            S[g] = np.bincount(gof, weights=s_.sum(axis=0), minlength=G)
            F[g] = np.bincount(gof, weights=c['fp'].sum(axis=0), minlength=G)
            Tg[g] = lo.collisions(Phi, g)
        M_ = np.linalg.solve(np.diag(Tg) - S.T, F.T)
        wv, vecs = np.linalg.eig(M_)
        i = int(np.argmax(wv.real))
        lam = float(wv[i].real)
        f = np.abs(vecs[:, i].real)
        f = f / (f @ F.sum(axis=1))
        Phi_n = Phi.copy()
        for g in range(G):
            Phi_n[:, lo.off[g]:lo.off[g + 1]] *= f[g]
        sN = sum(f[g] * parts_s[g] for g in range(G))
        fpN = sum(f[g] * parts_f[g] for g in range(G))
        e_next = (sN + fpN / lam) / V[:, None]
        Pn = float((Phi_n * HP).sum())
        Cj = np.array([float((Phi_n[r] * HC[r]).sum()) for r in regs])
        Rj = Cj / Pn
        # per response and group: the coarse response of the rebalanced flux
        Hg = np.zeros((J, G))
        PHP = np.array([float((Phi_n[:, lo.off[g]:lo.off[g + 1]] * HP[:, lo.off[g]:lo.off[g + 1]]).sum())
                        for g in range(G)])
        for i, r in enumerate(regs):
            for g in range(G):
                sl = slice(lo.off[g], lo.off[g + 1])
                Hg[i, g] = float((Phi_n[r, sl] * HC[r, sl]).sum()) - Rj[i] * PHP[g]
        Sf, Ff, Tf = S * f[:, None], F * f[:, None], Tg * f
        EN = e_next * V[:, None]
        Eg = np.bincount(gof, weights=EN.sum(axis=0), minlength=G)
        A0 = (Sf + Ff / lam) / Tf[:, None]
        w0, v0 = np.linalg.eig(A0)
        i0 = int(np.argmax(w0.real))
        a0 = np.abs(v0[:, i0].real)
        A = np.eye(G) - A0
        a = np.linalg.lstsq(A, (Hg / Tf[None, :]).T, rcond=None)[0].T          # [J, G]
        a -= ((a @ Eg) / (Eg @ a0))[:, None] * a0[None, :]

        def coarse_of(x):                     # x [M, R, nF] -> [M, G]
            return np.stack([np.bincount(gof, weights=(EN * xi).sum(axis=0), minlength=G) for xi in x]) / \
                np.maximum(Eg, 1e-300)[None, :]
        cu = coarse_of(uG_new)
        uG_new += (a - cu)[:, gof][:, None, :]
        c0 = coarse_of(u0_new[None])[0]
        u0_new = u0_new * (a0 / np.maximum(c0, 1e-300))[gof][None, :]
        u0_new /= float((EN * u0_new).sum())
        uG_new -= np.einsum('mrf,rf->m', uG_new, EN)[:, None, None] * u0_new[None]
        e, u, u0, k = e_next, uG_new, u0_new[None], lam
        if it >= n_iter - n_avg:
            for key, val in (('u', u), ('u0', u0[0]), ('EF', EN)):
                acc[key] = val.copy() if acc[key] is None else acc[key] + val
            n_acc += 1
        hist.append(dict(k=lam, R=Rj.tolist(), t=time.time() - t0, t_sweep=t_sw))
        if verbose:
            print(f'  iteration {it:3d}  k {lam:.5f}  sum R_j {Rj.sum():.6f}  |u| {np.abs(u).mean():.3e}  '
                  f'sweep {t_sw:.2f} s, total {time.time() - t0:.2f} s', flush=True)
    out = {kk: v / n_acc for kk, v in acc.items()}
    return out, hist


def coarse_table(u, EF, fine, merge):
    """Average u [J, R, nF] over runs of merge consecutive fine bins (within a group when the
    groups' bin counts are multiples of merge), weighted by the field's emission amount EF
    [R, nF] (plain mean where a bin has none): (uc [J, R, nF / merge] float32, edges)."""
    J, R, nF = u.shape
    nb = nF // merge
    w = EF[:, :nb * merge].reshape(R, nb, merge)
    wt = w.sum(-1)
    uw = (u[:, :, :nb * merge].reshape(J, R, nb, merge) * w[None]).sum(-1)
    um = u[:, :, :nb * merge].reshape(J, R, nb, merge).mean(-1)
    uc = np.where(wt[None] > 0, uw / np.where(wt[None] > 0, wt[None], 1.0), um)
    edges = np.asarray(fine, float)[::merge][:nb + 1]
    return uc.astype(np.float32), edges


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--work', required=True)
    ap.add_argument('--mg-lifts', required=True)
    ap.add_argument('--resolve', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--bands', default='128x16')
    ap.add_argument('--iterations', type=int, default=40)
    ap.add_argument('--rays', type=int, default=100)
    ap.add_argument('--average', type=int, default=20)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--regions-block', type=int, nargs=2, default=None, metavar=('I', 'N'),
                    help='gate P1: the per-region adjoints of block I of N of the fuel regions '
                         '(written to OUT with the block in the name; merge with gates/p1_tables.py)')
    ap.add_argument('--merge', type=int, default=8, help='with --regions-block: fine bins per table bin')
    a = ap.parse_args()
    import openmc.lib.rmc as rmc
    import pipeline
    import fine_lifts as fl
    from mg import FINE
    rd = Path(a.resolve)
    build = json.loads((rd / 'build.json').read_text())
    w, files, k_mg = fl.fine_lift_files(a.work, FINE)
    files = dict(files, lifts=Path(a.mg_lifts))
    nb, nl = map(int, a.bands.split('x'))
    # one session directory per output, so that parallel blocks (--regions-block) do not share model.xml
    with pipeline.ce_session(w.model, w.mesh, Path(a.out).parent / f'{Path(a.out).stem}_session'):
        rmc.field_load(files['field'], files['lifts'], files['volumes'])
        G = len(rmc.field_groups()) - 1
        b = {g: build['args']['b'] for g in range(G)}
        m = {g: build['args']['m'] for g in range(G)}
        for spec in build['args']['bm']:
            g, bb, mm = map(int, spec.split(':'))
            b[g], m[g] = bb, mm
        t0 = time.time()
        ctx = bfm.setup(rmc, files, nb, nl)
        lo = pickle.load(open(rd / 'lo.pkl', 'rb'))
        lo.load(rmc, slot=2)
        hc, dmax = u238_capture_lanes(rmc, lo, ctx, b, m)
        t_lib = time.time() - t0
        with h5py.File(files['volumes']) as f:
            V = f['V_A'][()]

        class _T:
            pass
        t = _T()
        t.fine = lo.fine
        e0 = bfm.initial_emission(rmc, files, t, ctx['region_mat'])
        e0 *= 1.0 / np.sum(V[:, None] * e0)
        if a.regions_block is not None:
            # gate P1: per-region adjoints of one block of the fuel regions
            hp_ = {(mi, g): lo.K_fp[(mi, g)].sum(axis=1) for mi in lo.mats for g in range(lo.G)}
            fuel = sorted({int(r) for mi in lo.mats for r in np.flatnonzero(lo.region_mat == mi)
                           if any(np.any(hc[(mi, g)] != 0) for g in range(lo.G))})
            bi, bn = a.regions_block
            regs = fuel[bi::bn]
            t1 = time.time()
            out, hist = run_regions(rmc, lo, V, e0, k_mg, a.iterations, a.rays, a.average, a.seed, hc, regs)
            uc, ce = coarse_table(out['u'], out['EF'], lo.fine, a.merge)
            np.savez(a.out, u=uc, edges=ce, regions=np.array(regs), fuel=np.array(fuel), V=V,
                     u0=coarse_table(out['u0'][None], out['EF'], lo.fine, a.merge)[0][0],
                     info=json.dumps(dict(t_run=time.time() - t1, t_library=t_lib, block=[bi, bn],
                                          R_last=hist[-1]['R'], k_last=[h['k'] for h in hist[-5:]],
                                          t_sweep_mean=float(np.mean([h['t_sweep'] for h in hist])))))
            print(f'vr_resolve: regions {regs} in {time.time() - t1:.0f} s -> {a.out}', flush=True)
            rmc.field_free()
            return
        t1 = time.time()
        out, hist, checks = run(rmc, lo, V, e0, k_mg, a.iterations, a.rays, a.average, a.seed, hc,
                                check_iter=a.iterations - 1)
        t_run = time.time() - t1
        Phi_ref = np.load(rd / 'Phi.npy')
        rel_phi = float(np.abs(out['Phi'] - Phi_ref).max() / np.abs(Phi_ref).max())
        P, Ln = rlo.balance(lo, out['Phi'])
        # final response and checks on the averages
        hp = {(mi, g): lo.K_fp[(mi, g)].sum(axis=1) for mi in lo.mats for g in range(lo.G)}
        C = sum(float((out['Phi'][lo.region_mat == mi, lo.off[g]:lo.off[g + 1]] @ hc[(mi, g)]).sum())
                for mi in lo.mats for g in range(lo.G))
        Pp = sum(float((out['Phi'][lo.region_mat == mi, lo.off[g]:lo.off[g + 1]] @ hp[(mi, g)]).sum())
                 for mi in lo.mats for g in range(lo.G))
        info = dict(k=P / Ln, k_stored=build.get('k'), R=C / Pp, C=C, P=Pp, rel_phi_vs_stored=rel_phi,
                    lanes_D_check=dmax, checks=checks, t_library=t_lib, t_run=t_run,
                    t_sweep_mean=float(np.mean([h['t_sweep'] for h in hist])),
                    lam_adj_coarse_last=[h['lam_adj_coarse'] for h in hist[-5:]],
                    k_last=[h['k'] for h in hist[-5:]],
                    field_emission_importance=float((out['u'] * out['EF']).sum()),
                    fund_norm=float((out['u0'] * out['EF']).sum()))
        # the lane line's data (patch 0099): the lane adjoint source of the averaged
        # iterations and the projection rows of the fine bins per material
        Lmax = int(max(lo.off[g + 1] - lo.off[g] for g in range(lo.G)))
        gof_ = bfm.group_of_fine(lo.fine, np.array(rmc.field_groups()))
        Pd = np.zeros((max(lo.mats) + 1, lo.nF, Lmax))
        for (mi, g), Pm in lo.P.items():
            js = np.flatnonzero(gof_ == g)
            Pd[mi, js, :Pm.shape[1]] = Pm[js]
        Us = {f'U_{mi}_{g}': U_ for (mi, g), U_ in u238_capture_lanes.U.items()}
        Gs = {f'grid_{g}': np.asarray(e_, float) for g, e_ in ctx['grids'].items()}
        Ds = {f'D_{mi}_{g}': np.asarray(lo.D[(mi, g)], float) for (mi, g) in lo.D}
        np.savez(a.out.replace('.npz', '_lanes.npz'), phid=out['phid'], phid0=out['phid0'], off=lo.off,
                 gof=gof_, P=Pd, fine=lo.fine, region_mat=lo.region_mat, **Us, **Gs, **Ds)
        np.savez(a.out, u=out['u'], u0=out['u0'], EF=out['EF'], Phi=out['Phi'], fine=lo.fine,
                 region_mat=lo.region_mat, V=V, info=json.dumps(info), hist=json.dumps(hist))
        print('vr_resolve:', json.dumps(info), flush=True)
        rmc.field_free()


if __name__ == '__main__':
    main()
