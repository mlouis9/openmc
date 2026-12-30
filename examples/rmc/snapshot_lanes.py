"""Snapshot lanes: the low part of the ray responses on ordinary continuous-energy sweeps at a few energies per group.

For the frozen field and one ray, the fuel's track integrals of the first-flight flux I(E) at different energies are
nearly linearly dependent: they are smooth functions of the materials' total cross sections and of the emission's
shape. L energies E_i per group are swept as they are, and every other energy is expressed through them,
    I(E) = sum_i c_i(E) I(E_i) + e(E),
with c(E) fitted once by least squares on training rays (empirical interpolation: SVD of the training integrals, greedy
interpolation points). The low part is sum_i S_i I(E_i), S_i = int Sigma(E) c_i(E) dE, and the difference term scores
Sigma(E) e(E) with the same c, so the estimate is exact for any c. The error e decreases exponentially with L.

Against the RESOLVE lanes (a Galerkin basis on the cross sections, whose integrals are accurate and whose flux at one
energy is not), the difference term's variance per sample falls by 1e-4 at 16 and 1e-5 at 24 lanes in the resonance
group (gates/lane_lab.py). A lane has the material's own total cross section, so it crosses between materials unchanged:
no crossing matrices.

File: grid_<g> [n + 1], C_<g> [n, L] with c_i(E) = C[bin, i] / E, E_<g> [L] lane energies, off, info.
"""
import json
import time

import numpy as np


def _rays(rmc, rng, n, half, dead, active):
    out = []
    while len(out) < n:
        r = np.array([rng.uniform(-half, half), rng.uniform(-half, half), rng.uniform(-1, 1)])
        mu, ph = rng.uniform(-1, 1), rng.uniform(0, 2 * np.pi)
        s = np.sqrt(1 - mu * mu)
        t = rmc.trace(r, np.array([s * np.cos(ph), s * np.sin(ph), mu]), max_segments=20000)
        l = np.asarray(t['length'])
        c = np.cumsum(l)
        k = int(np.searchsorted(c, dead + active)) + 1
        reg = np.asarray(t['region'])[:k]
        if k <= len(l) and (reg >= 0).all():
            out.append((l[:k], reg, c[:k] - l[:k] >= dead))
    return out


def _sweep(ray, st, q, mat, fi, nf):
    """Track integrals per fuel region and tag, [2 nf, nE]: st [materials, nE], q [2, regions, nE] on fi's region map."""
    l, reg, act = ray
    nE = st.shape[1]
    psi, I = np.zeros((2, nE)), np.zeros((2, nf, nE))
    for li, r, a in zip(l, reg, act):
        s = st[mat[r]]
        e = np.exp(-s * li)
        qs = q[:, r] / s
        if a and fi[r] >= 0:
            I[:, fi[r]] += qs * li + (psi - qs) * (1 - e) / s
        psi = qs + (psi - qs) * e
    return I.reshape(2 * nf, nE)


def _deim(V):
    p = [int(np.argmax(np.abs(V[:, 0])))]
    for j in range(1, V.shape[1]):
        c = np.linalg.solve(V[p][:, :j], V[p, j])
        p.append(int(np.argmax(np.abs(V[:, j] - V[:, :j] @ c))))
    return np.array(p)


def build(rmc, out, grids, mats, region_mat, fuel, half, tol=1e-3, sizes=(8, 12, 16, 24, 32, 48), n_rays=16, n_cand=6000,
          dead=40.0, active=60.0, seed=1, chunk=4000, dlog=3e-3):
    """grids {g: edges}, mats {index: material id}, region_mat [R], fuel: regions that carry responses. A bin over which
    a total cross section changes by more than dlog (relative) is split, since the coefficients are constant per bin."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    mat = np.asarray(region_mat, int)
    order = sorted(mats)
    pos = {m: i for i, m in enumerate(order)}
    mi = np.array([pos.get(int(m), -1) for m in mat])
    fi = np.full(mat.size, -1)
    fi[np.asarray(fuel)] = np.arange(len(fuel))
    R = _rays(rmc, rng, n_rays, half, dead, active)
    regs = np.unique(np.concatenate([r[1] for r in R]))
    loc = np.full(mat.size, -1)
    loc[regs] = np.arange(len(regs))
    rays = [(l, loc[r], a) for l, r, a in R]
    mloc, floc = mi[regs], fi[regs]

    def integrals(E):
        st = np.array([rmc.xs_total(mats[m], E) for m in order])
        rr, EE = np.repeat(regs, E.size), np.tile(E, len(regs))
        q = np.array([rmc.field_evaluate(rr, EE, t).reshape(len(regs), E.size) for t in 'sf'])
        return np.concatenate([_sweep(r, st, q, mloc, floc, len(fuel)) for r in rays])

    data, info, off = {}, [], [0]
    for g in sorted(grids):
        e = np.asarray(grids[g], float)
        le = np.log(np.maximum(e, 1e-5))
        xs = np.array([rmc.xs_total(mats[m], np.maximum(e, 1e-5) * (1 - 1e-12)) for m in order])
        k = np.clip(np.ceil(np.abs(np.diff(np.log(xs), axis=1)).max(0) / dlog), 1, 200).astype(int)
        fine = np.repeat(np.arange(k.size), k)
        j = np.arange(fine.size) - np.repeat(np.cumsum(k) - k, k)
        e = np.append(np.exp(le[fine] + j / k[fine] * (le[fine + 1] - le[fine])), e[-1])
        e[np.cumsum(k) - k] = np.asarray(grids[g], float)[:-1]        # the original edges, exactly
        lo, hi = np.log(np.maximum(e[:-1], 1e-5)), np.log(e[1:])
        mid = np.exp(0.5 * (lo + hi))
        n = mid.size
        # candidates and checks: the grid's own bins, drawn with probability proportional to lethargy width and
        # count alike, so that narrow resonances are represented
        pr = 0.5 * (hi - lo) / (hi - lo).sum() + 0.5 / n
        m_ = min(n_cand, n)
        cand = np.unique(rng.choice(n, m_, p=pr)) if n > m_ else np.arange(n)
        chk = np.unique(rng.choice(n, min(2000, n), p=pr))
        T, Tc = integrals(mid[cand]), integrals(mid[chk])
        rows = np.abs(T).max(1) > 0
        nrm = np.linalg.norm(T[rows], axis=0)
        ok = nrm > 0
        if not ok.any():
            data[f'grid_{g}'], data[f'E_{g}'], data[f'C_{g}'] = e, np.zeros(0), np.zeros((n, 0))
            off.append(off[-1])
            continue
        V, s, _ = np.linalg.svd((T[rows][:, ok] / nrm[ok]).T, full_matrices=False)
        for L in [v for v in sizes if v <= min(V.shape[1], int((s > 1e-12 * s[0]).sum()))] or [min(V.shape[1], sizes[0])]:
            p = cand[np.flatnonzero(ok)[_deim(V[:, :L])]]
            B = integrals(mid[p])[rows]
            sc = np.linalg.norm(B, axis=0)
            fit = lambda Y: np.linalg.lstsq(B / sc, Y, rcond=1e-11)[0] / sc[:, None]
            c = fit(Tc[rows])
            err = np.linalg.norm(Tc[rows] - B @ c, axis=0) / np.maximum(np.linalg.norm(Tc[rows], axis=0), 1e-300)
            rms = float(np.sqrt(np.mean(err ** 2)))
            if rms < tol:
                break
        C = np.empty((n, L))
        P = np.linalg.pinv(B / sc, rcond=1e-11) / sc[:, None]
        for a in range(0, n, chunk):
            s_ = slice(a, min(n, a + chunk))
            C[s_] = ((P @ integrals(mid[s_])[rows]) * mid[s_]).T
        data[f'grid_{g}'], data[f'E_{g}'], data[f'C_{g}'] = e, mid[p], C
        off.append(off[-1] + L)
        info.append(dict(group=int(g), bins=int(n), lanes=int(L), rms_error=rms, max_error=float(err.max()),
                         norm=float(np.abs(c).sum(0).max())))
        print(f'  snapshot lanes: group {g}, {n} bins, {L} lanes, relative error rms {rms:.1e} max {err.max():.1e}, '
              f'largest coefficient sum {info[-1]["norm"]:.1f}', flush=True)
    np.savez(out, off=np.array(off), info=json.dumps(dict(groups=info, seconds=time.perf_counter() - t0, n_rays=n_rays, seed=seed)), **data)
    print(f'  snapshot lanes: {off[-1]} lanes in {time.perf_counter() - t0:.0f} s, written {out}', flush=True)


def setup(rmc, backend, npz, lo, primary, capture):
    """Load the lanes into slot 2 in place of the RESOLVE lanes (stage8.qoi_lanes_setup's contract)."""
    d = np.load(npz)
    off = np.asarray(d['off'], int)
    G, NL = off.size - 1, int(off[-1])
    mats, rm = dict(lo.mats), np.asarray(lo.region_mat, int)
    R = rm.size
    blocks, q, S = {}, np.zeros((2, R, NL)), np.zeros((R, NL))
    U, D = {}, {}
    xg, wg = np.array([-np.sqrt(0.6), 0.0, np.sqrt(0.6)]), np.array([5.0, 8.0, 5.0]) / 18.0
    for g in range(G):
        E, e = np.asarray(d[f'E_{g}'], float), np.asarray(d[f'grid_{g}'], float)
        if E.size == 0:
            continue
        C = np.ascontiguousarray(d[f'C_{g}'], dtype=float)
        a_, b_ = np.log(np.maximum(e[:-1], 1e-5)), np.log(e[1:])
        for mi, mid in mats.items():
            st = rmc.xs_total(mid, E)
            blocks[(mi, g)] = (e, C, st)
            U[(mi, g)], D[(mi, g)] = C, st
            acc = np.zeros(e.size - 1)
            for xx, ww in zip(xg, wg):
                Ep = np.exp(0.5 * (a_ + b_) + 0.5 * (b_ - a_) * xx)
                acc += ww * (rmc.xs_capture(mid, Ep) if capture else rmc.xs(mid, Ep)[2]) * (b_ - a_)
            S[np.ix_(rm == mi, np.arange(off[g], off[g + 1]))] = (C.T @ acc)[None, :]
        rr, EE = np.repeat(np.arange(R), E.size), np.tile(E, R)
        for y, tag in enumerate('sf'):
            q[y][:, off[g]:off[g + 1]] = rmc.field_evaluate(rr, EE, tag).reshape(R, E.size)
    rmc.resolve_load(len(mats), G, blocks, {}, {}, slot=2)        # no crossing: a lane keeps its energy
    rmc.long_ray_set_qoi_lanes(2, q, off)
    backend.lr.ql_on = True
    backend.ray_qoi.ql = dict(S=S, off=off, region_mat=rm, mats=mats, grids={g: np.asarray(d[f'grid_{g}'], float) for g in range(G)},
                              U=U, q=q, D=D, cross={})
    backend.ray_qoi.ql_primary = bool(primary)
    print(f'  QOI lanes: {NL} snapshot lanes from {npz}', flush=True)
