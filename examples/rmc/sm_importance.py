"""Generalized pin-shape importance of bank states, for the second-moment
(martingale) accounting of the production estimator (patch 0095).

For a unit-weight particle emitted at z = (x, Omega, E), let V(z) be the
vector of expected nu-fission it produces in each fuel region over its
history (through its scatterings until capture or fission). V is at once its
expected contribution to the bank's expected-value tally B and, divided by k,
the expected weight of its fission births per region. With F[:, i] the mean
of V over fission births in fuel region i (isotropic, uniform in the region,
Watt energies), the expected future regional tally of the particle over all
later generations is

    T(z) = sum_{g >= 0} (F / k)^g V(z).

The series grows along the fundamental mode of F, but the normalized shape
S_j = R_j / sum R annihilates that mode to first order, P R = 0 with
P = (I - S 1^T) / Ybar. The shape importance is therefore taken with the
fundamental deflated,

    m(z) = P [ (I - F/k_F + Pi)^{-1} - Pi ] V(z),    Pi = phi psi^T / (psi^T phi),

with k_F, phi, psi the dominant eigenvalue and right and left eigenvectors of
F. The table holds the mean of m over states drawn uniformly in position and
direction within each cell (field region, energy bin). It is used only to
book the population's importance sum_i w_i m(z_i) at fixed points of every
generation (driver.generation, diag['sm']); it changes no particle, so any
table leaves the iteration exact. The quality of the table decides how
nearly the per-step increments are orthogonal (sm_budget.py measures this)."""
import time

import numpy as np


def _watt(rng, n, a=0.988, b=2.249):
    """Watt fission spectrum (U-235 thermal), energies in eV."""
    out = np.empty(n)
    k = 0
    # Watt sampler of Everett and Cashwell: K = 1 + a b / 8, L = a (K + sqrt(K^2 - 1)), M = L / a - 1
    K = 1.0 + a * b / 8.0
    L = a * (K + np.sqrt(K * K - 1.0))
    M = L / a - 1.0
    while k < n:
        xx = -np.log(rng.random(2 * (n - k)))
        yy = -np.log(rng.random(2 * (n - k)))
        ok = (yy - M * (xx + 1.0)) ** 2 <= b * L * xx
        e = L * xx[ok]
        take = min(len(e), n - k)
        out[k:k + take] = e[:take]
        k += take
    return out * 1e6


def _states_in(rmc, lo, hi, r_, n, rng):
    """n points uniform in field region r_ by rejection inside its box."""
    pts = []
    need = n
    while need > 0:
        x = lo[r_] + (hi[r_] - lo[r_]) * rng.random((max(4 * need, 16), 3))
        ok = rmc.field_locate(x) == r_
        pts.append(x[ok][:need])
        need -= int(ok.sum()) if ok.sum() < need else need
    return np.concatenate(pts)[:n]


def _iso(rng, n):
    mu = 2 * rng.random(n) - 1
    ph = 2 * np.pi * rng.random(n)
    st = np.sqrt(1 - mu * mu)
    return np.stack([st * np.cos(ph), st * np.sin(ph), mu], 1)


def _response(rmc, x, u, E, k, seed, fu):
    """Mean over the given states of the regional nu-fission of their whole histories,
    collision-estimated. (The expected-value path tally of propagate_aux covers only part of
    a multi-flight history: a table built from it gave k_F = 0.016 on g30, and is wrong.)"""
    n = len(E)
    b = rmc.Bank(r=x, u=u, E=E, w=np.full(n, 1.0 / n), tag=np.zeros(n, np.int32))
    o, _, aux = rmc.propagate_aux(b, n, k, seed=int(seed), children=False, history=True)
    o.free()
    b.free()
    return np.asarray(aux['region_nu_fission'], float)[fu]


def symmetry_maps(rep, region_mat, tol=1e-6):
    """Images of every region under the 8 symmetries of the square pin cell (x, y) ->
    (+-x, +-y), (+-y, +-x), matched by box center and material; None for a region
    without a full set of images."""
    lo, hi = np.asarray(rep.lo), np.asarray(rep.hi)
    c = 0.5 * (lo + hi)
    mat = np.asarray(region_mat)
    key = {}
    for r_ in range(len(c)):
        key.setdefault((round(c[r_, 0] / tol), round(c[r_, 1] / tol), int(mat[r_])), []).append(r_)
    ops = [(1, 1, 0), (-1, 1, 0), (1, -1, 0), (-1, -1, 0), (1, 1, 1), (-1, 1, 1), (1, -1, 1), (-1, -1, 1)]
    maps = np.full((8, len(c)), -1, int)
    for o, (sx, sy, sw) in enumerate(ops):
        for r_ in range(len(c)):
            x, y = c[r_, 0], c[r_, 1]
            if sw:
                x, y = y, x
            hit = key.get((round(sx * x / tol), round(sy * y / tol), int(mat[r_])), [])
            if len(hit) == 1:
                maps[o, r_] = hit[0]
    return maps


def build(rmc, rep, Y_fuel, fuel_regions, k, per_decade=4, n_cell=192, n_birth=40000,
          E_lo=1e-5, E_hi=2e7, seed=7, region_mat=None, verbose=True):
    """Two independent half-tables (a, b) of the deflated future regional tally g = G V
    [R, nE, Q], each from its own histories and its own fission matrix, pooled over the
    pin cell's symmetries when region_mat is given. Their noises are independent, so
    the cross-covariance of increments booked with a and with b is free of table noise
    in expectation (sm_budget.py). Returns dict(gv_a, gv_b, gv (their mean), m, V, F,
    e_edges, S, Ybar, k_F, dominance, sym, time)."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    lo, hi = np.asarray(rep.lo), np.asarray(rep.hi)
    R = len(lo)
    fu = np.asarray(fuel_regions)
    Q = len(fu)
    Y = np.asarray(Y_fuel, float)
    S = Y / Y.sum()
    nE = int(round(np.log10(E_hi / E_lo) * per_decade))
    e_edges = np.exp(np.linspace(np.log(E_lo), np.log(E_hi), nE + 1))
    maps = symmetry_maps(rep, region_mat) if region_mat is not None else None
    if maps is not None:
        fpos = -np.ones(R, int)
        fpos[fu] = np.arange(Q)
        ok_r = (maps >= 0).all(0)
        ok_f = ok_r[fu] & (fpos[maps[:, fu]] >= 0).all(0)
        sym = bool(ok_f.all())
    else:
        sym = False
    halves = []
    for h in range(2):
        F = np.zeros((Q, Q))
        for i, r_ in enumerate(fu):
            x = _states_in(rmc, lo, hi, r_, n_birth // (2 * Q) + 1, rng)
            n = len(x)
            F[:, i] = _response(rmc, x, _iso(rng, n), _watt(rng, n), k, rng.integers(1 << 62), fu)
        V = np.zeros((R, nE, Q))
        for r_ in range(R):
            x = _states_in(rmc, lo, hi, r_, n_cell * nE, rng).reshape(nE, n_cell, 3)
            for e in range(nE):
                E = np.exp(np.log(e_edges[e]) + np.log(e_edges[e + 1] / e_edges[e]) * rng.random(n_cell))
                V[r_, e] = _response(rmc, x[e], _iso(rng, n_cell), E, k, rng.integers(1 << 62), fu)
            if verbose and (r_ + 1) % max(1, R // 5) == 0:
                print(f'  sm importance half {h}: {r_ + 1}/{R} regions, {time.perf_counter() - t0:.0f} s', flush=True)
        if sym:
            # V[r, e, j] = mean over the symmetries o of V[o(r), e, o(j)]; F likewise
            Vp = np.zeros_like(V)
            Fp = np.zeros_like(F)
            for o in range(8):
                pj = fpos[maps[o, fu]]                     # fuel index of the image of fuel region j
                Vp += V[maps[o]][:, :, pj]
                Fp += F[np.ix_(pj, pj)]
            V, F = Vp / 8, Fp / 8
        halves.append((F, V))
    out = dict(e_edges=e_edges, S=S, Ybar=Y.sum(), fuel=fu, sym=sym)
    for tag, (F, V) in zip('ab', halves):
        m, info = shape_importance(F, V, S, Y)
        out['gv_' + tag] = info['gv']
        out['k_F_' + tag] = info['k_F']
        if tag == 'a':
            out.update(F=F, V=V, k_F=info['k_F'], dominance=info['dominance'], phi_vs_S=info['phi_vs_S'])
    out['gv'] = 0.5 * (out['gv_a'] + out['gv_b'])
    out['time'] = time.perf_counter() - t0
    return out


def shape_importance(F, V, S, Y):
    """m = P [(I - F/k_F + Pi)^{-1} - Pi] V with the fundamental of F deflated."""
    Q = F.shape[0]
    w, vr = np.linalg.eig(F)
    i0 = int(np.argmax(w.real))
    kF = float(w[i0].real)
    phi = np.abs(vr[:, i0].real)
    wl, vl = np.linalg.eig(F.T)
    psi = np.abs(vl[:, int(np.argmax(wl.real))].real)
    Pi = np.outer(phi, psi) / (psi @ phi)
    G = np.linalg.inv(np.eye(Q) - F / kF + Pi) - Pi
    P = (np.eye(Q) - np.outer(S, np.ones(Q))) / Y.sum()
    A = P @ G
    gv = np.einsum('jq,req->rej', G, V)
    m = np.einsum('jq,req->rej', P, gv)
    # diagnostics: dominance ratio of F and how far the field's shape is from F's fundamental
    ws = np.sort(np.abs(w))[::-1]
    return m, dict(k_F=kF, dominance=float(ws[1] / ws[0]) if len(ws) > 1 else 0.0,
                   phi_vs_S=float(np.abs(phi / phi.sum() - S).sum()), A=A, G=G, gv=gv)
