"""A shaped control flux for the long-ray residual: linear in space and P1 in
angle within each region and band, and the term that books it back.

With the shaped reference flux

    phi~(x, E, Omega) = g_k(E) / 4pi [ phi_k/V + grad_k . (x - x_R) + 3 j_k . Omega ]

per region R and band k, the field's residual splits as

    B(a Q^F) - b Q^F = K(psi_CE - psi_b)            T1   rays (unchanged)
                     + K(psi_b - phi~)              T2'  rays, shaped subtraction
                     + K(phi~ - phi-bar)            TS   this module (new)
                     + (K - K_low) phi-bar          T3   data term (unchanged)
                     + K_low phi-bar - b Q^F        T4   (unchanged)

with phi-bar = g_k phi_k /(4 pi V), the flat isotropic part. The low-order
field, its tables, the data term and T4 are untouched: the shape is a
control variate only, subtracted pointwise in T2' and added back exactly in
TS, which is the CE kernel applied to the signed incident density

    g_k(E) / 4pi [ grad_k . (x - x_R) + 3 j_k . Omega ].

TS is sampled fully forward: incident x uniform in the region, Omega
isotropic, E from g_k (lethargy-uniform over the band's union-grid
intervals), weight V (grad . (x - x_R) + 3 j . Omega) / E[n_cell]; then one
collision with OpenMC's own routines (collide_states), weight times the
tag's production. No table, no outgoing-energy bins: its expectation is
K(phi~ - phi-bar) exactly, whatever grad, j and x_R are. The moments come
from band sweeps of the frozen field (transient parts' first moments and
currents), precomputed once; their statistical error affects variance only.
"""
import json
import time

import numpy as np

import band_field as bfm


def region_geometry(rmc, V, lo, hi, n=4_000_000, seed=3, cache=None):
    """Centroids x_R [R, 3] and second-moment matrices S_R = int (x - x_R)
    (x - x_R)^T dV [R, 3, 3] by uniform sampling of the box (any x_R is a
    valid reference point; S_R only maps moments to gradients)."""
    if cache is not None:
        try:
            z = np.load(cache)
            return z['c'], z['S']
        except Exception:
            pass
    rng = np.random.default_rng(seed)
    R = len(V)
    s1 = np.zeros((R, 3))
    s2 = np.zeros((R, 3, 3))
    cnt = np.zeros(R)
    for c0 in range(0, n, 500_000):
        p = lo + (hi - lo) * rng.random((500_000, 3))
        r = rmc.field_locate(p)
        ok = r >= 0
        p, r = p[ok], r[ok]
        cnt += np.bincount(r, minlength=R)
        for a in range(3):
            s1[:, a] += np.bincount(r, weights=p[:, a], minlength=R)
    c = s1 / np.maximum(cnt, 1)[:, None]
    rng = np.random.default_rng(seed)
    for c0 in range(0, n, 500_000):
        p = lo + (hi - lo) * rng.random((500_000, 3))
        r = rmc.field_locate(p)
        ok = r >= 0
        p, r = p[ok], r[ok]
        d = p - c[r]
        for a in range(3):
            for b in range(3):
                s2[:, a, b] += np.bincount(r, weights=d[:, a] * d[:, b], minlength=R)
    S = s2 / np.maximum(cnt, 1)[:, None, None] * V[:, None, None]
    if cache is not None:
        np.savez(cache, c=c, S=S)
    return c, S


def sweep_moments(rmc, centroids, calls=20, rays=10, seed=11, dims=(0, 1)):
    """Band-flux gradients and current densities of the frozen field's
    emission (amplitudes 1) from band sweeps with moment tallies:
    (grad [R, NL, 3], cur [R, NL, 3], info). dims: the axes kept (the
    pincell is uniform in z, so the z moments vanish in expectation)."""
    rmc.band_set_centroids(centroids)
    Mx = J = None
    t0 = time.time()
    for c in range(calls):
        rmc.band_sweep(rays, dead=40.0, active=200.0, seed=seed + 7919 * c, tags=3)
        mx, mj = rmc.band_moments()
        Mx = mx if Mx is None else Mx + mx
        J = mj if J is None else J + mj
    rmc.band_set_centroids(None)
    Mx /= calls
    J /= calls
    keep = np.zeros(3, bool)
    keep[list(dims)] = True
    Mx[..., ~keep] = 0.0
    J[..., ~keep] = 0.0
    return Mx, J, dict(time=time.time() - t0, calls=calls, rays=rays)


def gradients(Mx, J, S, V, dims=(0, 1)):
    """grad = S^{-1} Mx on the kept axes; current density j = J / V."""
    d = list(dims)
    Sk = S[:, d][:, :, d]
    Si = np.linalg.inv(Sk)
    G = np.zeros_like(Mx)
    G[..., d] = np.einsum('rab,rlb->rla', Si, Mx[..., d])
    cur = J / V[:, None, None]
    return G, cur


class ShapeTerm:
    """Sampler of TS = K(phi~ - phi-bar) for gradients G and currents j
    (both per unit volume, at amplitudes 1)."""

    def __init__(self, rmc, rep, tables, ctx, V, centroids, S, G, cur):
        self.rmc, self.rep, self.tables = rmc, rep, tables
        self.V, self.c, self.G, self.j = V, centroids, G, cur
        self.region_mat = ctx['region_mat']
        self.off = bfm.offsets(tables)
        R, NL = G.shape[:2]
        # lane -> (group, band); band intervals in lethargy
        self.lane_g = np.zeros(NL, dtype=np.int64)
        self.lane_k = np.zeros(NL, dtype=np.int64)
        self.iv = {}
        for g in range(tables.G):
            self.lane_g[self.off[g]:self.off[g + 1]] = g
            self.lane_k[self.off[g]:self.off[g + 1]] = np.arange(self.off[g + 1] - self.off[g])
            mi = next(m for m in tables.mats if (m, g) in tables.info)
            band = np.asarray(tables.info[(mi, g)]['band'])
            e = np.asarray(tables.grids[g])
            u0, du = np.log(e[:-1]), np.diff(np.log(e))
            order = np.argsort(band, kind='stable')
            bs = band[order]
            starts = np.searchsorted(bs, np.arange(int(band.max()) + 2))
            cdu = du[order]
            self.iv[g] = (order, starts, u0, cdu)
        # cell masses: V (|grad| rho + 1.5 |j|), rho the region's rms radius
        rho = np.sqrt(np.trace(S, axis1=1, axis2=2) / V)
        self.mass = V[:, None] * (np.linalg.norm(G, axis=2) * rho[:, None] +
                                  1.5 * np.linalg.norm(cur, axis=2))
        self.M = float(self.mass.sum())
        self.p1_rb = True

    def _energies(self, g, k, rng, n):
        order, starts, u0, du = self.iv[g]
        a, b = starts[k], starts[k + 1]
        if b <= a:
            return None
        ids = order[a:b]
        w = du[a:b]
        cw = np.cumsum(w)
        q = rng.random(n) * cw[-1]
        j = np.minimum(np.searchsorted(cw, q, side='right'), b - a - 1)
        return np.exp(u0[ids[j]] + rng.random(n) * w[j])

    def sample(self, n, abar, k, rng, seed):
        """About n incident samples, each collided for both tags: dict s, f of
        banks (r, u, E, w, tag) and info."""
        t0 = time.time()
        R, NL = self.G.shape[:2]
        expect = n * self.mass.ravel() / self.M
        nb = np.floor(expect + rng.random(expect.size)).astype(np.int64)
        live = np.flatnonzero(nb > 0)
        cell = np.repeat(live, nb[live])
        inv = np.repeat(1.0 / expect[live], nb[live])
        reg, lane = cell // NL, cell % NL
        m = cell.size
        # positions uniform in the region (rejection in its box)
        x = np.empty((m, 3))
        todo = np.arange(m)
        while todo.size:
            lo, hi = self.rep.lo[reg[todo]], self.rep.hi[reg[todo]]
            cand = lo + (hi - lo) * rng.random((todo.size, 3))
            ok = self.rmc.field_locate(cand) == reg[todo]
            x[todo[ok]] = cand[ok]
            todo = todo[~ok]
        mu = 2 * rng.random(m) - 1
        ph = 2 * np.pi * rng.random(m)
        st = np.sqrt(np.maximum(0.0, 1 - mu ** 2))
        u = np.column_stack([st * np.cos(ph), st * np.sin(ph), mu])
        E = np.empty(m)
        ok = np.ones(m, bool)
        # energies per lane
        order = np.argsort(lane, kind='stable')
        ls = lane[order]
        bounds = np.flatnonzero(np.diff(ls)) + 1
        for grp in np.split(order, bounds):
            ln = lane[grp[0]]
            e = self._energies(int(self.lane_g[ln]), int(self.lane_k[ln]), rng, grp.size)
            if e is None:
                ok[grp] = False
            else:
                E[grp] = e
        G = self.G[reg, lane]
        J = self.j[reg, lane]
        lin = np.einsum('na,na->n', G, x - self.c[reg])
        base = abar * self.V[reg] * inv
        base[~ok] = 0.0
        out, info = {}, dict(n_incident=int(m))
        for ti, t in enumerate('sf'):
            prod, Eo, uo = self.rmc.collide_states(x, np.where(ok, E, 1.0), u, np.full(m, ti), k=k,
                                                   seed=seed + 31 * ti)
            # P1 part, Rao-Blackwellized over the incident azimuth: given the
            # outgoing direction and the realized scattering cosine mu, the
            # isotropic incident direction is uniform on the cone, so
            # E[3 j.Omega | Omega', mu] = 3 mu j.Omega'. Fission emission is
            # independent of the incident direction: its P1 part is 0.
            if ti == 0 and self.p1_rb:
                mu = np.einsum('na,na->n', u, uo)
                p1 = 3.0 * mu * np.einsum('na,na->n', J, uo)
            elif ti == 0:
                p1 = 3.0 * np.einsum('na,na->n', J, u)
            else:
                p1 = 0.0
            w = base * (lin + p1) * prod
            keep = (prod > 0.0) & (w != 0.0)
            out[t] = dict(r=x[keep], u=uo[keep], E=Eo[keep], w=w[keep],
                          tag=np.full(int(keep.sum()), ti, dtype=np.int32))
            info[f'{t}_TS_abs'] = float(np.abs(w[keep]).sum())
            info[f'{t}_TS_net'] = float(w[keep].sum())
            info[f'{t}_TS_n'] = int(keep.sum())
        info['time'] = time.time() - t0
        return out, info
