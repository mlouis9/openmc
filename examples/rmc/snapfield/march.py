"""The pin's fixed-source transport problem solved by one pass from high to low energy on resolved energy bins.

With targets at rest there is no upscatter, so the elastic emission at E needs the flux above E only. The bins follow the
total cross sections (no bin holds more than dlog of their variation); blocks of bins are solved in order, a few sweeps each
for the scattering inside the block. The angular flux has no approximation in energy beyond the bins: this is a reference
for the low order on snapshots (snap_field.py) and, condensed onto the field's bands, a collision-consistent field at the
level of its regions (resolve_cc.py --flux).

    python3 march.py --field CC_DIR --xs XS_NEUTRON_DIR --out march.npz [--rays 256] [--dlog 0.05]
"""
import argparse
import ctypes as C
import os
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp

import snap_field as sf
from snap_field import NM, ORD


class Tracks:
    """Stored tracks. A ray's point lies where scoring begins, dead upstream of it (or 14 optical depths, if
    that is less) the track starts with the cell's mean flux:
    quasi-random points then converge as such (snapfield/first_flight.py). Rays [n, 4]: point in the periodic cell, azimuth,
    cosine. Sweeps hold the representatives of the regions alone."""

    def __init__(self, cell, rays, dead=40.0, act=20.0):
        self.c, self.dead = cell, dead
        rays, s = np.array(rays), np.sqrt(1 - rays[:, 3] ** 2)
        for i, f in ((0, np.cos), (1, np.sin)):
            rays[:, i] = (rays[:, i] - dead * s * f(rays[:, 2]) + 0.5 * cell.L[i]) % cell.L[i] - 0.5 * cell.L[i]
        L = self.lib = cell.lib
        d, i = np.ctypeslib.ndpointer(float, flags='C'), np.ctypeslib.ndpointer(np.int32, flags='C')
        L.tracks_new.restype = C.c_void_p
        L.tracks_new.argtypes = [C.c_double, C.c_double, C.c_int, C.c_int, C.c_int, C.c_int, d, i, i, C.c_int64, d, C.c_double]
        L.tracks_sweep.argtypes = [C.c_void_p, C.c_int, i, i, i, C.c_int, d, d, d, C.c_double, C.c_double, d, d, d]
        L.tracks_free.argtypes = [C.c_void_p]
        self.t = L.tracks_new(*cell.L, *cell.N, cell.nl, cell.rr.size, cell.rr, cell.mod, cell.fuel.ravel(), len(rays), np.ascontiguousarray(rays).ravel(), dead + act)
        rep, op = cell.representatives()
        self.u, at = np.unique(rep, return_inverse=True)
        self.at, self.mat, self.V = at.astype(np.int32), cell.mat[self.u].astype(np.int32), np.bincount(at, cell.V)
        self.op = np.array([4 * sw + 2 * (fx < 0) + (fy < 0) for _, sw, fx, fy in cell.maps], np.int32)[op]
        self.n = 0

    def __del__(self):
        self.lib.tracks_free(self.t)

    def sweep(self, st, q):
        """Moments [representatives, NM, nE] of 4 pi psi from the emission of the representatives; every energy conserves neutrons exactly."""
        R, nE = self.u.size, st.shape[1]
        I, ln, A = np.zeros(R * NM * nE), np.zeros(R), np.zeros(R * NM)
        S = st[self.mat]
        self.lib.tracks_sweep(self.t, R, self.at, self.op, self.mat, nE, np.ascontiguousarray(st).ravel(), np.ascontiguousarray(q).ravel(), (self.V @ q[:, 0]) / (self.V @ S), self.dead, max(0.0, self.dead - 14.0 / st.min()), I, ln, A)
        I = I.reshape(R, NM, nE)
        if not hasattr(self, 'ln'):
            self.A, self.ln = A.reshape(R, NM), ln
            # a sliver of a ring that no ray crosses takes the flux of the other pieces of its ring
            c, u = self.c, self.u
            self.empty = [(r, np.flatnonzero((c.pin[u] == c.pin[u[r]]) & (c.ring[u] == c.ring[u[r]]) & (ln > 0))) for r in np.flatnonzero(ln <= 0)]
            for r, _ in self.empty:
                self.ln[r] = 1.0
        out = I / self.ln[:, None, None]
        for r, o in self.empty:
            out[r] = np.tensordot(self.ln[o] / self.ln[o].sum(), out[o], 1)
        out[:, 1:] -= (self.A[:, 1:] / self.ln[:, None])[:, :, None] * out[:, :1]
        out[:, 0] += (self.V @ (q[:, 0] - S * out[:, 0])) / (self.V @ S)
        self.n += nE
        return out



class Scatter:
    """Elastic emission of one material from bin fluxes; X[l] [bins, columns] = E I of the moments of order l.

    The emission is evaluated at the bins' midpoints. Each incident bin's kernel is scaled so that its outgoing bins receive
    its scatters exactly (less what falls below the lowest edge): a quadrature error of 0.1 % per collision would otherwise
    accumulate over the slowing down."""

    def __init__(self, mix, e, lmax, iso_below=2e4):
        self.e, self.ue, self.Em, self.du = e, np.log(e), np.sqrt(e[1:] * e[:-1]), np.diff(np.log(e))
        self.lmax = lmax
        self.parts, self.miss = [], []
        dE, um = np.diff(e), np.log(self.Em)
        kind = lambda d: 0 if d.A > 60 else 1 if d.A > 1.5 else 2             # heavy, light, hydrogen: one average mass each
        for c in range(3):
            it = [(d, N) for d, N in mix.items if kind(d) == c]
            if not it:
                continue
            A = sum(N * d.A for d, N in it) / sum(N for _, N in it)
            al = ((A - 1) / (A + 1)) ** 2
            v = sum(N * d.on(2, self.Em) for d, N in it) * self.du / self.Em / (1 - al)
            ni = int(np.searchsorted(self.Em / al, iso_below)) if c < 2 else self.Em.size      # bins below ni: the whole window is isotropic
            # (hydrogen: everywhere, its window reaches all energies above)
            M = self._law(max(it, key=lambda x: x[1])[0], A, al, ni)
            # weight received by the outgoing bins per unit of v: isotropic rows by a cumulative sum, the others directly
            def G(u):
                k, h = um[:ni], dE[:ni]
                c0, c1 = np.r_[0, np.cumsum(h)], np.r_[0, np.cumsum(h * k)]
                w = -np.log(al)
                i, j = np.searchsorted(k, u), np.searchsorted(k + w, u)
                return (u * c0[i] - c1[i]) - ((u - w) * c0[j] - c1[j])
            p = (G(self.ue[1:]) - G(self.ue[:-1])) / self.du + dE[ni:] @ M[0]
            want = np.clip((self.Em - e[0]) / ((1 - al) * self.Em), 0, 1) * (1 - al) * self.Em
            f = np.where(p > 0, want / np.maximum(p, 1e-300), 1.0)
            f[:4] = 1.0
            self.miss.append(float(np.abs(f[4:] - 1).max()))
            v = v * f
            D = sp.diags(v)
            self.parts.append((A, al, v, ni, [sp.csr_matrix(m @ D) for m in M]))
        self.above = {}                                   # sums over the bins that are done (below)

    def done(self, X, b0, b1):
        """Bins b0:b1 are final: extends the sums over all bins above for hydrogen, whose window has no upper end that matters (a neutron reaches
        1.6e-7 of its energy in one collision)."""
        for i, (A, al, v, ni, M) in enumerate(self.parts):
            if al < 1e-3:
                for l, p in ((0, 0), (1, 1), (1, -1), (2, 2), (2, 0), (2, -2)):
                    if l <= self.lmax:
                        self.above[i, l, p] = self.above.get((i, l, p), 0.0) + (v[b0:b1] * self.Em[b0:b1] ** (-0.5 * p)) @ X[l][b0:b1]

    def down(self, X, b0, b1):
        """q per unit energy at the midpoints of bins b0:b1 from the bins above them, which are done."""
        out = [np.zeros((b1 - b0, x.shape[1])) for x in X]
        for i, (A, al, v, ni, M) in enumerate(self.parts):
            m = min(max(ni, b0), b1)
            if m > b0 and b1 < self.du.size:
                Eo = self.Em[b0:m]
                if al < 1e-3:
                    y = self._orders(A, lambda l, p: self.above[i, l, p] * (Eo ** (0.5 * p))[:, None])
                else:
                    t1 = min(np.searchsorted(self.e, Eo[-1] / al, side='left') + 1, self.du.size)
                    y = self._iso(A, al, v, X, Eo, b1, t1) if t1 > b1 else ()
                for l, z in enumerate(y):
                    out[l][:m - b0] += z
            if m < b1:
                t1 = min(np.searchsorted(self.e, self.Em[b1 - 1] / al, side='left') + 1, self.du.size)
                if t1 > b1:
                    for l in range(self.lmax + 1):
                        out[l][m - b0:] += M[l][m - ni:b1 - ni, b1:t1] @ X[l][b1:t1]
        return out

    def inside(self, b0, b1):
        """[l]: matrices [b1 - b0, b1 - b0] of the emission in a block from its own flux."""
        n = b1 - b0
        out = [np.zeros((n, n)) for _ in range(self.lmax + 1)]
        I = np.eye(n)
        for A, al, v, ni, M in self.parts:
            m = min(max(ni, b0), b1)
            if m > b0:
                for l, y in enumerate(self._iso(A, al, v, [I] * (self.lmax + 1), self.Em[b0:m], b0, b1, b0)):
                    out[l][:m - b0] += y
            if m < b1:
                for l in range(self.lmax + 1):
                    out[l][m - b0:] += M[l][m - ni:b1 - ni, b0:b1].toarray()
        return out

    def __call__(self, X, b0, b1, s0, s1):
        """q per unit energy at the midpoints of bins b0:b1 from the flux in bins s0:s1 (s0 >= b0): list over l [b1 - b0, columns]."""
        out = [np.zeros((b1 - b0, x.shape[1])) for x in X]
        for A, al, v, ni, M in self.parts:
            m = min(max(ni, b0), b1)
            if m > b0:
                Eo = self.Em[b0:m]
                t0, t1 = max(s0, b0), min(s1, np.searchsorted(self.e, Eo[-1] / al, side='left') + 1, self.du.size)
                if t1 > t0:
                    for l, y in enumerate(self._iso(A, al, v, X, Eo, t0, t1)):
                        out[l][:m - b0] += y
            if m < b1:
                t0, t1 = max(s0, b0), min(s1, np.searchsorted(self.e, self.Em[b1 - 1] / al, side='left') + 1, self.du.size)
                if t1 > t0:
                    for l in range(self.lmax + 1):
                        out[l][m - b0:] += M[l][m - ni:b1 - ni, t0:t1] @ X[l][t0:t1]
        return out

    def _iso(self, A, al, v, X, Eo, t0, t1, x0=0):
        """Emission at Eo from the bins t0:t1, whose fluxes are X[l][t0 - x0:t1 - x0]."""
        ue, Em, du = self.ue[t0:t1 + 1], self.Em[t0:t1], self.du[t0:t1]
        uo = np.log(Eo)
        ut, ub = np.clip(uo - np.log(al), ue[0], ue[-1]), np.clip(uo, ue[0], ue[-1])
        kt, kb = (np.clip(np.searchsorted(ue, u, side='right') - 1, 0, du.size - 1) for u in (ut, ub))
        tt, tb = ((ut - ue[kt]) / du[kt])[:, None], ((ub - ue[kb]) / du[kb])[:, None]
        k0 = kb[0]

        def S(l, p):
            x = X[l][t0 + k0 - x0:t1 - x0] * (v[t0 + k0:t1] * Em[k0:] ** (-0.5 * p))[:, None]
            P = np.concatenate([np.zeros((1, x.shape[1])), np.cumsum(x, 0)])
            return (P[kt - k0] + tt * x[kt - k0] - P[kb - k0] - tb * x[kb - k0]) * (Eo ** (0.5 * p))[:, None]
        return self._orders(A, S)

    def _orders(self, A, S):
        yield S(0, 0)
        if self.lmax >= 1:
            yield 0.5 * ((A + 1) * S(1, 1) - (A - 1) * S(1, -1))
        if self.lmax >= 2:
            yield 0.375 * ((A + 1) ** 2 * S(2, 2) - 2 * (A * A - 1) * S(2, 0) + (A - 1) ** 2 * S(2, -2)) - 0.5 * S(2, 0)

    def _law(self, lead, A, al, ni):
        """[l]: sparse [outgoing bins from ni, incident bins] with the tabulated angular law, per unit of v."""
        e, Em, du = self.e, self.Em, self.du
        Eo = Em[ni:]
        shape = (Eo.size, Em.size)
        if Eo.size == 0:
            return [sp.csr_matrix(shape) for _ in range(self.lmax + 1)]
        out = []
        top, lo = np.minimum(Eo / al, e[-1]), Eo
        k0, k1 = np.arange(ni, Em.size), np.clip(np.searchsorted(e, top, side='left') - 1, 0, Em.size - 1)
        n = k1 - k0 + 1
        nl = lead.lmax + 1
        rows, cols, vals = [], [], [[] for _ in range(self.lmax + 1)]
        c = np.r_[0, np.cumsum(n)]
        law = lead.legendre(Em[ni:])                 # at the incident bin: the law varies over resonances inside a window
        q0 = 0
        while q0 < Eo.size:                         # in pieces of two million entries
            q1 = max(q0 + 1, int(np.searchsorted(c, c[q0] + 2_000_000, side='right')) - 1)
            s_ = slice(q0, q1)
            own = np.repeat(np.arange(q0, q1), n[s_])
            j = np.arange(own.size) - np.repeat(c[s_] - c[q0], n[s_]) + k0[own]
            a, b = np.maximum(e[j], lo[own]), np.minimum(e[j + 1], top[own])
            Ep = np.sqrt(a * b)
            r = np.clip(Eo[own] / Ep, al, 1.0)
            mc = np.clip((2 * r - 1 - al) / (1 - al), -1, 1)
            f = np.zeros(own.size)
            p0, p1 = np.ones_like(mc), mc
            for l in range(nl):
                f += (2 * l + 1) * p0 * law[j - ni, l]
                p0, p1 = p1, ((2 * l + 3) * mc * p1 - (l + 1) * p0) / (l + 2)
            w = np.log(b / a) / du[j] * np.maximum(f, 0.0)
            ml = np.clip(0.5 * ((A + 1) * np.sqrt(r) - (A - 1) / np.sqrt(r)), -1, 1)
            rows.append(own); cols.append(j)
            for l, pl in enumerate((1.0, ml, 1.5 * ml * ml - 0.5)[:self.lmax + 1]):
                vals[l].append(w * pl)
            q0 = q1
        rows, cols = np.concatenate(rows), np.concatenate(cols)
        return [sp.csr_matrix((np.concatenate(x), (rows, cols)), shape=shape) for x in vals]


def run(cell, mixes, e, fission, tracks, lmax=2, width=0.01, tol=1e-6, maxit=12, minbins=8, verbose=True):
    """(E, F, stats): F [bins, representatives, NM] = E I of the region moments (float32), highest energies last.
    fission(E) [representatives, nE]: the isotropic source."""
    Em, du = np.sqrt(e[1:] * e[:-1]), np.diff(np.log(e))
    u = tracks.u
    st = np.array([m.total(Em) for m in mixes])
    K = [Scatter(m, e, lmax) for m in mixes]
    if verbose:
        print('  kernel quadrature, largest correction per incident bin:', [f'{x:.1e}' for k in K for x in k.miss], flush=True)
    cols = [np.flatnonzero(cell.mat[u] == m) for m in range(len(mixes))]
    ms = [np.flatnonzero(ORD == l) for l in range(lmax + 1)]
    # F by material and order: [bins, columns = representatives x moments of the order]
    F = [[np.zeros((Em.size, c.size * k.size), np.float64) for k in ms] for c in cols]
    biggest = max(64, min(512, int(1.2e9 / (8 * NM * u.size * max(1, int(os.environ.get('OMP_NUM_THREADS', 1)))))))       # bins of a block: the sweep's memory

    def emission(y, b0, b1):
        q = np.zeros((u.size, NM, b1 - b0))
        for m, c in enumerate(cols):
            for l in range(lmax + 1):
                q[at[m][l]] = y(m)[l].reshape(b1 - b0, c.size, -1).transpose(1, 2, 0)
        return q
    at = [[np.ix_(c, k) for k in ms] for c in cols]
    b1, t0, its, nb, nxt = Em.size, time.perf_counter(), 0, 0, 0.1
    last = None
    while b1 > 0:
        b0 = min(np.searchsorted(np.log(e), np.log(e[b1]) - width), b1 - minbins)
        b0 = max(int(b0), 0, b1 - biggest)
        above = [K[m].down(F[m], b0, b1) for m in range(len(cols))]
        up = emission(lambda m: above[m], b0, b1)
        W = [k.inside(b0, b1) for k in K]
        up[:, 0] += fission(Em[b0:b1])
        if last is not None:                        # first guess: E Sigma-free flux of the block above
            for m, c in enumerate(cols):
                for l, k in enumerate(ms):
                    F[m][l][b0:b1] = last[np.ix_(c, k)].reshape(1, -1)
        old = None
        for it in range(maxit):
            I = tracks.sweep(st[:, b0:b1], up + emission(lambda m: [w @ f[b0:b1] for w, f in zip(W[m], F[m])], b0, b1)) * Em[b0:b1]
            for m, c in enumerate(cols):
                for l, k in enumerate(ms):
                    F[m][l][b0:b1] = I[at[m][l]].transpose(2, 0, 1).reshape(b1 - b0, -1)
            its += b1 - b0
            if old is not None and np.abs(I[:, 0] - old).max() < tol * np.abs(old).max():
                break
            old = I[:, 0].copy()
        last = I.mean(2)
        for m in range(len(cols)):
            K[m].done(F[m], b0, b1)
        nb += 1
        b1 = b0
        done = 1 - np.log(e[b0] / e[0]) / np.log(e[-1] / e[0])
        if verbose and done >= nxt:
            print(f'    down to {e[b0]:.3g} eV: {Em.size - b0} of {Em.size} bins, {nb} blocks, {its / (Em.size - b0):.1f} sweeps per bin, {time.perf_counter() - t0:.0f} s', flush=True)
            nxt += 0.1
    out = np.zeros((Em.size, u.size, NM), np.float32)
    for m, c in enumerate(cols):
        for l, k in enumerate(ms):
            out[np.ix_(np.arange(Em.size), c, k)] = F[m][l].reshape(Em.size, c.size, k.size)
    return Em, out, dict(blocks=nb, sweeps=its / Em.size, time=time.perf_counter() - t0, reps=u)


def summary(cell, mixes, e, F, reps, births, dens, data):
    """k and rates of the whole cell per neutron produced, with midpoint cross sections. dens: the materials' atom densities."""
    Em, du = np.sqrt(e[1:] * e[:-1]), np.diff(np.log(e))
    rep, _ = cell.representatives()
    W = np.bincount(np.searchsorted(reps, rep), cell.V, reps.size)
    fl = [(F[:, cell.mat[reps] == m, 0] @ W[cell.mat[reps] == m]) * du for m in range(len(mixes))]     # volume and bin integrated flux
    P = sum(f @ m.nufission(Em) for f, m in zip(fl[1:], mixes[1:]))
    A = sum(f @ m.absorption(Em) for f, m in zip(fl, mixes))
    cut = 0.0                                               # scattered below the lowest edge
    for f, m in zip(fl, mixes):
        for d, N in m.items:
            al = ((d.A - 1) / (d.A + 1)) ** 2
            cut += f @ (N * d.on(2, Em) * np.clip((e[0] - al * Em) / ((1 - al) * Em), 0, 1))
    rate = lambda n, k: sum(f @ (c.get(n, 0.0) * getattr(data[n], k)(Em)) for f, c in zip(fl[1:], dens[1:])) / P
    return dict(k=P / births, absorption=A / births, cutoff=cut / births, U238c=rate('U238', 'capture'), U238f=rate('U238', 'fission'), U235f=rate('U235', 'fission'))


class Solution:
    """A stored solution as a function of energy: region integrals of the flux moments, summed over the fuel's rings."""

    def __init__(self, path, field):
        d = np.load(path)
        self.e, self.F, self.reps = d['e'], d['F'], d['reps']
        self.cell = sf.cell(field, rings=tuple(d['rings']))
        self.x = 0.5 * (np.log(self.e[1:]) + np.log(self.e[:-1]))
        self.births = float(d['births'])

    def __call__(self, E, moments=3):
        """[field regions, moments, nE]: int dV of E times the scalar flux, the current (x, y), ..."""
        c, lx = self.cell, np.log(E)
        j = np.clip(np.searchsorted(self.x, lx) - 1, 0, self.x.size - 2)
        w = np.clip((lx - self.x[j]) / (self.x[j + 1] - self.x[j]), 0, 1).astype(np.float32)[:, None, None]
        Y = (self.F[j] * (1 - w) + self.F[j + 1] * w).transpose(1, 2, 0)            # [representatives, NM, nE]
        rep, op = c.representatives()
        at = np.searchsorted(self.reps, rep)
        out = np.zeros((c.R0, moments, E.size))
        for o, (p, sw, fx, fy) in enumerate(c.maps):
            r = np.flatnonzero(op == o)
            if r.size:
                a, b = (2, 1) if sw else (1, 2)
                sx, sy = (fy, fx) if sw else (fx, fy)
                V = c.V[r][:, None]
                c_, d_ = (4, 3) if sw else (3, 4)
                for m, y in ((0, Y[at[r], 0]), (1, sx * Y[at[r], a]), (2, sy * Y[at[r], b]), (3, Y[at[r], c_]), (4, Y[at[r], d_]),
                             (5, fx * fy * Y[at[r], 5]))[:moments]:
                    np.add.at(out[:, m], c.parent[r], V * y)
        return out


    def emission(self, mixes, edges, lmax=2, chunk=1500):
        """[1 + 3 + 5, field regions, bins of edges]: scattering emission of the stored flux integrated over energy bins and
        region volumes, its first moment (x, y, z) and its traceless second moment (xx, yy, xy, xz, yz), from the exact kernels
        at the solution's own midpoints."""
        c = self.cell
        Em = np.sqrt(self.e[1:] * self.e[:-1])
        q = np.zeros((Em.size, self.reps.size, NM), np.float32)
        ms = [np.flatnonzero(ORD == l) for l in range(lmax + 1)]
        for m, mix in enumerate(mixes):
            K = Scatter(mix, self.e, lmax)
            r = np.flatnonzero(c.mat[self.reps] == m)
            X = [self.F[np.ix_(np.arange(Em.size), r, k)].reshape(Em.size, -1).astype(float) for k in ms]
            for b0 in range(0, Em.size, chunk):
                b1 = min(b0 + chunk, Em.size)
                for l, y in enumerate(K(X, b0, b1, b0, Em.size)):
                    q[np.ix_(np.arange(b0, b1), r, ms[l])] = y.reshape(b1 - b0, r.size, -1)
        # E q linear in lethargy between midpoints, integrated with four Gauss points per bin
        x, w = np.polynomial.legendre.leggauss(4)
        a, b = np.maximum(edges[:-1], self.e[0]), np.maximum(edges[1:], self.e[0] * (1 + 1e-12))
        E = (0.5 * (a + b)[:, None] + 0.5 * (b - a)[:, None] * x).ravel()
        W = (0.5 * (b - a)[:, None] * w).ravel()
        F0, self.F = self.F, q * Em[:, None, None].astype(np.float32)
        out = np.zeros((9, c.R0, edges.size - 1))
        for j0 in range(0, edges.size - 1, 1000):
            s_ = slice(4 * j0, min(4 * (j0 + 1000), E.size))
            Y = self(E[s_], NM) / E[s_] * W[s_]
            Y = Y.reshape(c.R0, NM, -1, 4).sum(3)
            out[[0, 1, 2, 4, 5, 6], :, j0:j0 + Y.shape[2]] = Y.transpose(1, 0, 2)
        self.F = F0
        return out / self.births


def condense(path, field, grids, info, off, region_mat, chunk=4000):
    """Band fluxes [R, bands] and currents [3, R, bands] of a stored solution, on the bands of band_field.py."""
    S = Solution(path, field)
    R = S.cell.R0
    phi, J = np.zeros((R, off[-1])), np.zeros((3, R, off[-1]))
    for g, e in grids.items():
        Em, du = np.sqrt(e[:-1] * e[1:]), np.diff(np.log(e))
        for a in range(0, Em.size, chunk):
            s_ = slice(a, min(Em.size, a + chunk))
            Y = S(Em[s_]) * du[s_]
            for mi in np.unique(region_mat[region_mat >= 0]):
                r = np.flatnonzero(region_mat == mi)
                b = np.asarray(info[(mi, g)]['band'])[s_]
                B = sp.csr_matrix((np.ones(b.size), (np.arange(b.size), b)), shape=(b.size, off[g + 1] - off[g]))
                phi[r, off[g]:off[g + 1]] += Y[r, 0] @ B
                for d in range(2):
                    J[d][r, off[g]:off[g + 1]] += Y[r, 1 + d] @ B
    return phi / S.births, J / S.births


DENS = dict(U234=6.508226934948718e-06, U235=7.281410195595094e-4, U238=2.246308438167699e-2, U236=3.335235607366536e-06, O16=4.638455131735888e-2, O17=1.758641019874434e-05)
DENS_C = 0.085305875397228      # 1.7 g/cm3 with the mass of the data file, as OpenMC converts it (the natural mass is 8.3e-4 off)


def library(xs, comp=None):
    """Nuclides and the mixtures [moderator, fuel]. comp: atom densities {nuclide: 1/(b cm)} of the two, by default the fresh
    pin in graphite; gates/cone_law.py writes those of a production run."""
    comp = comp or [dict(C0=DENS_C), DENS]
    names = sorted({n for c in comp for n in c})
    if str(xs).endswith('.xml'):                        # a cross_sections.xml
        import xml.etree.ElementTree as ET
        root = ET.parse(xs).getroot()
        base = Path(root.findtext('directory') or Path(xs).parent)
        at = {n: base / e.get('path') for e in root.iter('library') if e.get('type') == 'neutron' for n in e.get('materials').split()}
    else:
        at = {n: f'{xs}/{n}.h5' for n in names}
    data = {n: sf.Nuclide(at[n], n) for n in names}
    return data, [sf.Mixture(c, data) for c in comp]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--field', required=True)
    ap.add_argument('--xs', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--rays', type=int, default=256, help='rays per pin')
    ap.add_argument('--seed', type=int, default=11)
    ap.add_argument('--dlog', type=float, default=0.2, help='variation of a total cross section inside a bin; 0.05 for a reference solution')
    ap.add_argument('--wmax', type=float, nargs=3, default=[1e-2, 4e-3, 2e-3], help='largest bin width in lethargy below 1 eV, below 20 keV, above (5e-3 2e-3 1e-3 for a reference)')
    ap.add_argument('--width', type=float, default=0.02)
    ap.add_argument('--tol', type=float, default=1e-2, help='of the sweeps inside a block (1e-5 for a reference); constants.py balances every band exactly')
    ap.add_argument('--rings', default='0.3596,0.3946,0.4056,0.4086,0.4096', help='outer radii of the fuel rings: thin at the surface, where the flux falls within microns at resonances')
    ap.add_argument('--emin', type=float, default=1e-5)
    ap.add_argument('--fuel-comp', default=os.environ.get('RMC_FUEL_COMP'), help='json {nuclide: atoms / b cm} of the fuel')
    a = ap.parse_args()
    if a.fuel_comp:
        os.environ['RMC_FUEL_COMP'] = str(Path(a.fuel_comp).resolve())
    sys.path[:0] = [str(Path(__file__).resolve().parents[1] / 'fastres')]
    import geometry
    comp = geometry.compositions()
    data, mixes = library(a.xs, comp)
    cell = sf.cell(a.field, rings=tuple(float(v) for v in a.rings.split(',')))
    src = sf.FieldSource(a.field, cell)
    ed, pts = [a.emin, 1.0, 2e4, src.ge[-1]], [d.E for d in data.values()]
    e = np.concatenate([sf.fine_bins(np.array(ed[i:i + 2]), mixes, pts, a.dlog, w)[:-1] for i, w in enumerate(a.wmax)] + [ed[-1:]])
    print(f'{cell.R} regions, {e.size - 1} bins', flush=True)
    births = (cell.V[:, None] * src.f / np.exp(src.x) * src.dE).sum()
    rays = sf.sobol(a.rays * cell.npins, 1.0, a.seed)
    rays[:, :2] *= cell.L
    tr = Tracks(cell, rays)
    src.f = src.f[tr.u]
    Em, F, info = run(cell, mixes, e, lambda E: src.at(E, 'f'), tr, width=a.width, tol=a.tol)
    s = summary(cell, mixes, e, F, info['reps'], births, comp, data)
    print(info['blocks'], 'blocks,', round(info['sweeps'], 2), 'sweeps per bin,', round(info['time']), 's;', {k: float(np.round(v, 7)) for k, v in s.items()}, flush=True)
    np.savez(a.out, e=e, F=F, reps=info['reps'], births=births, rings=cell.rr, seed=a.seed, rays=a.rays, **s)


if __name__ == '__main__':
    main()
