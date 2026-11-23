"""A fine control for T2: band angular flux per subcell (region x a pitch grid
in x, y), band and real spherical harmonics up to order N, from the band
rays' own moment tallies (rmc.band_ray_t2p), and the term that books it
back.

    T2 = K(psi_b - phi/4pi) = K(psi_b - psi_h)   [rays, band_ray_t2p]
                            + K(psi_h - phi/4pi)  [AddBack.sample]

psi_h(x, Omega, E) = g_k(E) sum_a c_a(cell, k) Y_a(Omega), flat in the
subcell. Any c fixed before the generation's samples is exact (the same c
in both terms); a lagged running average of the rays' moments is the
tandem form.
"""
import time

import numpy as np

import band_field as bfm

Y00 = 0.28209479177387814
YMAX = np.array([Y00] + [0.4886025119029199] * 3 + [0.5462742152960396, 0.5462742152960396,
                                                   0.6307831305050401, 0.5462742152960396,
                                                   0.5462742152960396])


def sh(order, u):
    """Real orthonormal spherical harmonics [n, (order+1)^2] (as the C++)."""
    x, y, z = u[:, 0], u[:, 1], u[:, 2]
    cols = [np.full(len(u), Y00)]
    if order >= 1:
        c1 = 0.4886025119029199
        cols += [c1 * y, c1 * z, c1 * x]
    if order >= 2:
        c2, c20, c22 = 1.0925484305920792, 0.31539156525252005, 0.5462742152960396
        cols += [c2 * x * y, c2 * y * z, c20 * (3 * z * z - 1), c2 * x * z, c22 * (x * x - y * y)]
    return np.stack(cols, axis=1)


def subcells(rmc, V, lo, hi, pitch, n=4_000_000, seed=5):
    """Subcells of region x pitch grid (x, y): dict pitch, ngx, ngy, map
    [R, ngx, ngy] (compact id or -1), ncell, region [ncell], vol [ncell],
    box lo/hi of each subcell."""
    R = len(V)
    ngx = int(np.ceil((hi[0] - lo[0]) / pitch - 1e-9))
    ngy = int(np.ceil((hi[1] - lo[1]) / pitch - 1e-9))
    cnt = np.zeros(R * ngx * ngy)
    rng = np.random.default_rng(seed)
    for c0 in range(0, n, 500_000):
        p = lo + (hi - lo) * rng.random((500_000, 3))
        r = rmc.field_locate(p)
        ok = r >= 0
        ix = np.clip(((p[ok, 0] - lo[0]) / pitch).astype(int), 0, ngx - 1)
        iy = np.clip(((p[ok, 1] - lo[1]) / pitch).astype(int), 0, ngy - 1)
        cnt += np.bincount((r[ok] * ngx + ix) * ngy + iy, minlength=cnt.size)
    occ = np.flatnonzero(cnt > 0)
    mp = np.full(cnt.size, -1, np.int64)
    mp[occ] = np.arange(occ.size)
    vbox = float(np.prod(hi - lo))
    vol = cnt[occ] / n * vbox
    # rescale to the regions' exact volumes
    reg = occ // (ngx * ngy)
    vs = np.bincount(reg, weights=vol, minlength=R)
    vol *= V[reg] / np.where(vs[reg] > 0, vs[reg], 1)
    ix = (occ // ngy) % ngx
    iy = occ % ngy
    blo = np.column_stack([lo[0] + ix * pitch, lo[1] + iy * pitch, np.full(occ.size, lo[2])])
    bhi = np.column_stack([np.minimum(lo[0] + (ix + 1) * pitch, hi[0]),
                           np.minimum(lo[1] + (iy + 1) * pitch, hi[1]), np.full(occ.size, hi[2])])
    return dict(pitch=float(pitch), ngx=ngx, ngy=ngy, map=mp.reshape(R, ngx, ngy), ncell=int(occ.size),
                region=reg, vol=vol, lo=blo, hi=bhi, box_lo=np.asarray(lo, float))


def lane_classes(rmc, lr, ctx, n_sig):
    """Band class of every lane: (group, quantile bin of the fuel's band
    cross section in log). Returns (lane_class [NL] int32, n_classes)."""
    off = lr.off
    NL = off[-1]
    fuel = next(mi for mi in lr.tables.mats if any(lr.tables.nf.get((mi, g)) for g in range(lr.tables.G)))
    Dl = np.zeros(NL)
    for g in range(lr.tables.G):
        info = ctx['info'][(fuel, g)]
        e = np.asarray(ctx['grids'][g])
        Em = np.sqrt(e[:-1] * e[1:])
        wu = np.diff(np.log(e))
        st = rmc.xs(lr.tables.mats[fuel], Em)[0]
        D = np.bincount(info['band'], weights=wu * st, minlength=info['mass'].size) / np.maximum(info['mass'], 1e-300)
        Dl[off[g]:off[g] + D.size] = D
    lD = np.log10(np.maximum(Dl, 1e-6))
    cls = np.zeros(NL, np.int32)
    for g in range(lr.tables.G):
        x = lD[off[g]:off[g + 1]]
        ed = np.quantile(x, np.linspace(0, 1, n_sig + 1)[1:-1]) if x.size else []
        cls[off[g]:off[g + 1]] = g * n_sig + np.searchsorted(ed, x)
    return cls, lr.tables.G * n_sig


class Moments:
    """Running sum of the rays' class track moments -> the control's
    relative angular coefficients b [ncell, nclass, nm]:
    b_a = sqrt(4 pi) T_a / (V_cell Phi_class), Phi_class = sum of the
    class's phi_k in the cell's region (b_0 = 1, others 0: flat)."""

    def __init__(self, h, phi_cv, order, vbox, active):
        self.h, self.order = h, order
        cls = h['lane_class']
        self.Phi = np.zeros((len(phi_cv), h['nclass']))
        for c in range(h['nclass']):
            self.Phi[:, c] = phi_cv[:, cls == c].sum(1)
        self.S = np.zeros((h['ncell'], h['nclass'], (order + 1) ** 2))
        self.L = np.zeros(h['ncell'])
        self.n_rays = 0
        self.vbox, self.active = vbox, active

    def add(self, H, n_rays, L=None):
        self.S += H[:, :, :self.S.shape[2]]
        if L is not None:
            self.L += L
        self.n_rays += n_rays

    def coef(self, order=None, prior=0.0, ratio=False):
        order = self.order if order is None else order
        nm = (order + 1) ** 2
        flat = np.zeros((self.h['ncell'], self.h['nclass'], nm))
        flat[:, :, 0] = 1.0
        if self.n_rays == 0:
            return flat
        if ratio:
            # random-ray normalization by the realized track length of each
            # subcell: removes the chord-length noise of the analog estimate
            vol_hat = np.where(self.L > 0, self.L / (4 * np.pi), np.inf)
            T = self.S[:, :, :nm] / vol_hat[:, None, None] * self.h['vol'][:, None, None]
        else:
            T = 4 * np.pi * self.vbox / (self.active * self.n_rays) * self.S[:, :, :nm]
        den = self.h['vol'][:, None] * self.Phi[self.h['region']]
        est = np.where(den[:, :, None] > 0, np.sqrt(4 * np.pi) * T / np.where(den > 0, den, 1)[:, :, None], flat)
        if prior > 0:
            return (prior * flat + self.n_rays * est) / (prior + self.n_rays)
        return est


class AddBack:
    """Sampler of K(psi_h - phi/4pi): incident x uniform in the subcell, Omega
    isotropic, E from g_k; OpenMC collision (collide_states)."""

    def __init__(self, rmc, tables, h, lr):
        self.rmc, self.h = rmc, h
        self.off = bfm.offsets(tables)
        NL = self.off[-1]
        self.lane_g = np.zeros(NL, np.int64)
        self.lane_k = np.zeros(NL, np.int64)
        self.iv = {}
        for g in range(tables.G):
            self.lane_g[self.off[g]:self.off[g + 1]] = g
            self.lane_k[self.off[g]:self.off[g + 1]] = np.arange(self.off[g + 1] - self.off[g])
            mi = next(m for m in tables.mats if (m, g) in tables.info)
            band = np.asarray(tables.info[(mi, g)]['band'])
            e = np.asarray(tables.grids[g])
            order = np.argsort(band, kind='stable')
            starts = np.searchsorted(band[order], np.arange(int(band.max()) + 2))
            self.iv[g] = (order, starts, np.log(e[:-1]), np.diff(np.log(e)))

    def _energies(self, lane, rng):
        E = np.full(lane.size, np.nan)
        order = np.argsort(lane, kind='stable')
        ls = lane[order]
        for grp in np.split(order, np.flatnonzero(np.diff(ls)) + 1):
            ln = lane[grp[0]]
            o_, st, u0, du = self.iv[int(self.lane_g[ln])]
            k = int(self.lane_k[ln])
            a, b = st[k], st[k + 1]
            if b <= a:
                continue
            ids = o_[a:b]
            cw = np.cumsum(du[ids])
            jj = np.minimum(np.searchsorted(cw, rng.random(grp.size) * cw[-1], side='right'), b - a - 1)
            E[grp] = np.exp(u0[ids[jj]] + rng.random(grp.size) * du[ids[jj]])
        return E

    def sample(self, b, phi_cv, n, k, rng, seed):
        """b [ncell, nclass, nm]: the control's relative coefficients; the
        add-back's incident density per lane is phi_k/4pi (sqrt(4pi) sum_a
        b_a Y_a - 1). About n incident samples. Returns dict s, f of banks
        and info."""
        t0 = time.time()
        h = self.h
        nm = b.shape[2]
        cls = h['lane_class']
        NC = h['nclass']
        if not hasattr(self, '_Phi'):
            self._Phi = np.zeros((len(phi_cv), NC))
            for c in range(NC):
                self._Phi[:, c] = phi_cv[:, cls == c].sum(1)
            self._lanes = [np.flatnonzero(cls == c) for c in range(NC)]
        # relative deviation coefficients: sqrt(4pi) b_a Y_a - 1 = sum_a e_a Y_a
        e = np.sqrt(4 * np.pi) * b
        e[:, :, 0] -= 1.0 / Y00
        bound = (np.abs(e) * YMAX[:nm]).sum(2)
        mass = h['vol'][:, None] * self._Phi[h['region']] / (4 * np.pi) * bound
        M = mass.sum()
        out, info = {}, {}
        if not M > 0:
            return {t: None for t in 'sf'}, dict(time=0.0)
        expect = n * mass.ravel() / M
        nb = np.floor(expect + rng.random(expect.size)).astype(np.int64)
        live = np.flatnonzero(nb > 0)
        cc = np.repeat(live, nb[live])
        inv = np.repeat(1.0 / expect[live], nb[live])
        cell, klass = cc // NC, cc % NC
        m = cell.size
        reg = h['region'][cell]
        # lane within the class by phi_k of the region
        lane = np.empty(m, np.int64)
        key = reg * NC + klass
        order = np.argsort(key, kind='stable')
        ks = key[order]
        for grp in np.split(order, np.flatnonzero(np.diff(ks)) + 1):
            r0, c0 = divmod(int(key[grp[0]]), NC)
            ln = self._lanes[c0]
            pw = phi_cv[r0, ln]
            cw = np.cumsum(pw)
            jj = np.minimum(np.searchsorted(cw, rng.random(grp.size) * cw[-1], side='right'), ln.size - 1)
            lane[grp] = ln[jj]
        # lane probability within the class
        plane = phi_cv[reg, lane] / self._Phi[reg, klass]
        x = np.empty((m, 3))
        todo = np.arange(m)
        while todo.size:
            c = cell[todo]
            cand = h['lo'][c] + (h['hi'][c] - h['lo'][c]) * rng.random((todo.size, 3))
            r = self.rmc.field_locate(cand)
            ix = np.clip(((cand[:, 0] - h['box_lo'][0]) / h['pitch']).astype(int), 0, h['ngx'] - 1)
            iy = np.clip(((cand[:, 1] - h['box_lo'][1]) / h['pitch']).astype(int), 0, h['ngy'] - 1)
            ok = (r >= 0) & (h['map'][np.maximum(r, 0), ix, iy] == c)
            x[todo[ok]] = cand[ok]
            todo = todo[~ok]
        mu = 2 * rng.random(m) - 1
        ph = 2 * np.pi * rng.random(m)
        st = np.sqrt(np.maximum(0.0, 1 - mu ** 2))
        u = np.column_stack([st * np.cos(ph), st * np.sin(ph), mu])
        E = self._energies(lane, rng)
        ok = np.isfinite(E)
        D = (e[cell, klass] * sh(int(round(np.sqrt(nm))) - 1, u)).sum(1)
        # incident density phi_k/4pi D(Omega) per unit volume; Omega drawn
        # isotropically (1/4pi), lane with plane, cell-class with expect
        base = np.where(ok, h['vol'][cell] * phi_cv[reg, lane] * D * inv / plane, 0.0)
        for ti, t in enumerate('sf'):
            prod, Eo, uo = self.rmc.collide_states(x, np.where(ok, E, 1.0), u, np.full(m, ti), k=k,
                                                   seed=seed + 31 * ti)
            w = base * prod
            keep = (prod > 0.0) & (w != 0.0)
            out[t] = dict(r=x[keep], u=uo[keep], E=Eo[keep], w=w[keep],
                          tag=np.full(int(keep.sum()), ti, dtype=np.int32))
            info[f'{t}_abs'] = float(np.abs(w[keep]).sum())
            info[f'{t}_net'] = float(w[keep].sum())
        info['n_incident'] = int(m)
        info['time'] = time.time() - t0
        return out, info
