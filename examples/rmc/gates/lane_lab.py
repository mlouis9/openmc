"""The difference term's variance per sampled energy for two evaluators of the low part (round 25 follow-up).

    RMC_LAB=lane_lab LL_OUT=out.npz bash production/run_lat.sh NAME ...      (runs inside a production set-up, then exits)

The difference term samples, on every ray and at sampled energies, sigma_c(E) [I_CE(E) - I_low(E)], I the fuel's track
integral of the first-flight flux of the frozen field. Two low parts on the same rays:
  resolve    production's RESOLVE lanes (block Krylov basis on the cross sections, Galerkin);
  snapshot   L ordinary continuous-energy sweeps per group at chosen energies E_i, and I(E) = sum_i c_i(E) I(E_i) with
             c(E) fitted once on training rays (empirical interpolation). Diagonal in every material: no crossing
             matrices. Any c is exact in the mean, because the difference term is scored with the same c.
Reported per group: the sampling standard deviation per ray and energy under the best energy proposal,
int sqrt(E_ray[d(u)^2]) du, relative to the whole-fuel rate per ray. The variance of the term goes with its square."""
import os
import time

import numpy as np


def rays(rmc, rng, n, x0, x1, dead, active):
    out = []
    while len(out) < n:
        r = np.array([rng.uniform(x0, x1), rng.uniform(x0, x1), rng.uniform(-1, 1)])
        mu, ph = rng.uniform(-1, 1), rng.uniform(0, 2 * np.pi)
        s = np.sqrt(1 - mu * mu)
        t = rmc.trace(r, np.array([s * np.cos(ph), s * np.sin(ph), mu]), max_segments=6000)
        l = np.asarray(t['length'])
        c = np.cumsum(l)
        k = int(np.searchsorted(c, dead + active)) + 1
        if k > len(l):
            continue
        out.append((l[:k], np.asarray(t['region'])[:k], c[:k] - l[:k] >= dead))
    return out


def sweep_ce(ray, st, q, fuel_index, nf):
    """Fuel track integrals per fuel region of the first-flight flux at energies: st [2, nE] totals, q(regions) [R, nE]."""
    l, reg, act = ray
    nE = st.shape[1]
    psi, I = np.zeros(nE), np.zeros((nf, nE))
    for li, r, a in zip(l, reg, act):
        s = st[MAT[r]]
        e = np.exp(-s * li)
        qs = q[r] / s
        if a and fuel_index[r] >= 0:
            I[fuel_index[r]] += qs * li + (psi - qs) * (1 - e) / s
        psi = qs + (psi - qs) * e
    return I


def sweep_lanes(ray, D, cross, q, fuel_index, nf):
    l, reg, act = ray
    L = len(D[0])
    psi, I, cur = np.zeros(L), np.zeros((nf, L)), -1
    for li, r, a in zip(l, reg, act):
        m = MAT[r]
        if cur >= 0 and m != cur:
            psi = cross[(cur, m)] @ psi
        cur = m
        s = D[m]
        e = np.exp(-s * li)
        qs = q[r] / s
        if a and fuel_index[r] >= 0:
            I[fuel_index[r]] += qs * li + (psi - qs) * (1 - e) / s
        psi = qs + (psi - qs) * e
    return I


def deim(V):
    """Greedy interpolation points of the columns of an orthonormal basis V [nE, L]."""
    p = [int(np.argmax(np.abs(V[:, 0])))]
    for j in range(1, V.shape[1]):
        c = np.linalg.solve(V[p][:, :j], V[p, j])
        p.append(int(np.argmax(np.abs(V[:, j] - V[:, :j] @ c))))
    return np.array(p)


def run(backend, state, cfg):
    global MAT
    rmc = backend.rmc
    ql = backend.ray_qoi.ql
    MAT = np.asarray(ql['region_mat'])
    fuel = np.asarray(backend.fuel_index)
    fi = np.full(MAT.size, -1)
    fi[fuel] = np.arange(len(fuel))
    mats, off = ql['mats'], ql['off']
    fm = int(MAT[fuel[0]])
    rng = np.random.default_rng(int(os.environ.get('LL_SEED', 1)))
    ntr, nte, nE = (int(v) for v in os.environ.get('LL_N', '16,40,1200').split(','))
    x = float(os.environ.get('LL_HALF', 1.5))
    train, test = rays(rmc, rng, ntr, -x, x, 40., 60.), rays(rmc, rng, nte, -x, x, 40., 60.)
    print(f'lane lab: {ntr} + {nte} rays, {np.mean([len(t[0]) for t in test]):.0f} segments each', flush=True)
    A = 1.0
    Ls = [int(v) for v in os.environ.get('LL_L', '8,16,24,32,48,64').split(',')]
    G = len(off) - 1
    edges = np.asarray(rmc.field_groups())
    edges = np.sort(edges)
    res, tot = [], 0.0
    regs = np.unique(np.concatenate([t[1] for t in train + test]))
    groups = [int(v) for v in os.environ['LL_G'].split(',')] if os.environ.get('LL_G') else range(G)
    for g in groups:
        grid = ql['grids'][g]
        lo, hi = np.log(max(grid[0], 1e-5)), np.log(grid[-1])
        def points(n):
            u = lo + (np.arange(n) + rng.random(n)) / n * (hi - lo)
            E = np.exp(u)
            st = np.array([rmc.xs_total(mats[m], E) for m in sorted(mats)])
            sc = rmc.xs_capture(mats[fm], E)
            Q = np.zeros((MAT.size, n))
            for r in regs:
                rr = np.full(n, r)
                Q[r] = rmc.field_evaluate(rr, E, 's') + rmc.field_evaluate(rr, E, 'f')
            return E, st, sc, Q
        # candidate energies (train) and independent test energies
        Et, stt, sct, Qt = points(nE)
        Ee, ste, sce, Qe = points(nE)
        t0 = time.time()
        T = np.concatenate([sweep_ce(r, stt, Qt, fi, len(fuel)) for r in train])          # [features, nE]
        Te = np.concatenate([sweep_ce(r, ste, Qe, fi, len(fuel)) for r in train])
        keep = np.abs(T).max(1) > 0
        T, Te = T[keep], Te[keep]
        CE = [sweep_ce(r, ste, Qe, fi, len(fuel)) for r in test]
        t_ce = time.time() - t0
        # production's lanes
        Lp = off[g + 1] - off[g]
        D = {m: ql['D'][(m, g)] for m in sorted(mats)}
        cr = {(a, c): ql['cross'][(a, c, g)] for a in mats for c in mats if (a, c, g) in ql['cross']}
        qL = ql['q'][:, :, off[g]:off[g + 1]].sum(0)
        U = ql['U'][(fm, g)]
        ib = np.clip(np.searchsorted(grid, Ee, side='right') - 1, 0, len(grid) - 2)
        LA = [sweep_lanes(r, D, cr, qL, fi, len(fuel)) for r in test]
        wt = sce * Ee * (hi - lo) / nE                          # du quadrature of sigma_c I(E) E
        cap = np.mean([(c.sum(0) * wt).sum() for c in CE])
        tot += cap
        def sd(low):
            d = np.array([(c - x_) for c, x_ in zip(CE, low)]) * wt * nE / (hi - lo)       # [rays, fuel, nE], per lethargy
            w = np.sqrt((d.sum(1) ** 2).mean(0)).mean() * (hi - lo)
            rgn = np.sqrt((d ** 2).mean(0)).mean(1) * (hi - lo)
            mean = d.sum(1).mean() * (hi - lo)
            return w, rgn, mean
        row = dict(g=g, cap=cap, analog=sd([np.zeros_like(c) for c in CE]), resolve=sd([a @ U[ib].T / Ee for a in LA]), L=Lp, snap={})
        # snapshot lanes: scale features and energies so that the fit weighs the response
        sw = np.sqrt(np.maximum(sct * Et, 0)) + 1e-30
        M = (T * sw)
        V, s, _ = np.linalg.svd(M.T, full_matrices=False)
        for L in Ls:
            if L > min(V.shape[1], nE // 4):
                continue
            p = deim(V[:, :L])
            B = T[:, p]
            sc_ = np.linalg.norm(B, axis=0)
            C = np.linalg.lstsq(B / sc_, Te, rcond=1e-10)[0] / sc_[:, None]              # [L, nE test]
            low = [sweep_ce(r, stt[:, p], Qt[:, p], fi, len(fuel)) @ C for r in test]
            row['snap'][L] = sd(low) + (float(np.abs(C).sum(0).max()),)
        res.append(row)
        print(f'group {g} [{np.exp(lo):.3g}, {np.exp(hi):.3g}] eV done ({t_ce:.0f} s of CE sweeps)', flush=True)
    print(f'\ncapture per ray {tot:.4e}; all numbers relative to it')
    print(f'{"group":>5s} {"share":>7s} | {"no low part":>11s} | {"RESOLVE lanes":>22s} | snapshot lanes: sd per sample at L = ' + ', '.join(map(str, Ls)))
    sums = dict(an=0.0, rs=0.0); best = {L: 0.0 for L in Ls}; rg = dict(rs=0.0); rb = {L: 0.0 for L in Ls}
    for r in res:
        a, w = r['analog'][0] / tot, r['resolve'][0] / tot
        sums['an'] += a; sums['rs'] += w; rg['rs'] = rg['rs'] + r['resolve'][1]
        line = f'{r["g"]:5d} {r["cap"] / tot:7.4f} | {a:11.4f} | {w:9.5f} (L {r["L"]:3d}, mean {r["resolve"][2] / tot:+.5f}) | '
        last = None
        for L in Ls:
            v = r['snap'].get(L)
            if v is None:
                v = last
            last = v
            best[L] += v[0] / tot; rb[L] = rb[L] + v[1]
            line += f'{v[0] / tot:.5f} '
        print(line)
    print(f'  sum         | {sums["an"]:11.4f} | {sums["rs"]:9.5f}                         | ' + ' '.join(f'{best[L]:.5f}' for L in Ls))
    print('variance per sample relative to RESOLVE, whole fuel:    ' + ' '.join(f'{(best[L] / sums["rs"]) ** 2:9.2e}' for L in Ls))
    print('variance per sample relative to RESOLVE, median region: ' + ' '.join(f'{np.median((rb[L] / rg["rs"]) ** 2):9.2e}' for L in Ls))
    if os.environ.get('LL_OUT'):
        np.save(os.environ['LL_OUT'], np.array(res, object), allow_pickle=True)
