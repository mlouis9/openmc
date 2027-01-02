"""A continuous-energy low order on snapshot energies: the collision-consistent field from a small transport solve.

The angular flux of the frozen problem at any energy is interpolated from its values at L chosen energies E_j,
    psi(x, u, E) = sum_j c_j(E) psi(x, u, E_j),
because along every ray it is a smooth function of the materials' total cross sections. The elastic emission in a region is
then a fixed matrix per material and Legendre order acting on the region's flux moments at the E_j,
    q_lm(r, E) = sum_j W_l(E, j) phi_lm,j(r),   W_l(E, j) = sum_n int Sigma_s,n(E') f_n(E' -> E) P_l(mu_lab) c_j(E') dE',
exact in energy and in the correlation of energy and angle. Taken at E = E_i it closes a transport problem with L
pseudo-groups (continuous-energy cross sections, one scattering matrix per material and order), which is solved by
characteristics; taken at any other energy it is the field's emission. Nothing depends on the number of pin types.

    python3 snap_field.py --field DIR(cc) --out DIR [--rings r1,r2,...] [--tol 2e-4] [--rays 4096]
"""
import argparse
import ctypes as C
import json
import os
import subprocess
import time
from pathlib import Path

import h5py
import numpy as np

NM = 6                                   # 1; x, y; xx - 1/3, yy - 1/3, xy
ORD = np.array([0, 1, 1, 2, 2, 2])       # Legendre order of each moment
HERE = Path(__file__).resolve().parent


def library():
    # named by the source's content and the machine: several checkouts and kinds of node may share /tmp
    import hashlib
    key = hashlib.md5((HERE / 'sweep.c').read_bytes()).hexdigest()[:10]
    so = Path(os.environ.get('SNAP_SO', '/tmp/snap_sweep_%d_%s_%s.so' % (os.getuid(), key, os.uname().nodename)))
    if not so.exists():
        tmp = str(so) + f'.{os.getpid()}'
        subprocess.check_call([os.environ.get('CC', 'gcc'), '-O3', '-march=native', '-mprefer-vector-width=512', '-ffast-math', '-fopenmp', '-shared', '-fPIC', '-w', str(HERE / 'sweep.c'), '-o', tmp, '-lm'])
        os.replace(tmp, so)
    lib = C.CDLL(str(so))
    d = np.ctypeslib.ndpointer(float, flags='C')
    i = np.ctypeslib.ndpointer(np.int32, flags='C')
    lib.sweep.argtypes = [C.c_double, C.c_int, C.c_int, d, i, i, C.c_int, i, C.c_int, d, d, C.c_int64, d, C.c_double, C.c_double, d, d, d]
    lib.train.argtypes = [C.c_double, C.c_int, C.c_int, d, i, i, C.c_int, i, C.c_int, d, d, C.c_int64, d, C.c_double, C.c_double, C.c_int, i, d]
    lib.train_multi.argtypes = lib.train.argtypes[:-1] + [C.c_int, i, d, d]
    return lib


# ---------------------------------------------------------------- nuclear data
class Nuclide:
    """Pointwise 294 K data of one nuclide with its elastic angular law as centre-of-mass Legendre moments."""

    def __init__(self, path, name, lmax=24):
        self.path, self.name = str(path), name
        with h5py.File(path) as f:
            g = f[name]
            self.A = float(g.attrs['atomic_weight_ratio'])
            self.E = g['energy/294K'][()]
            self.xs = {}
            for k in g['reactions']:
                mt = int(k.split('_')[1])
                x = g['reactions'][k]['294K']['xs']
                y = np.zeros(self.E.size)
                y[int(x.attrs.get('threshold_idx', 0)):] = x[()]
                self.xs[mt] = y
            nu = g.get('total_nu')
            self.nu = None
            if nu is not None:
                y = nu['yield']
                self.nu = (y[()], y.attrs.get('type'))
            a = g['reactions/reaction_002/product_0/distribution_0/angle']
            Ea, mu = a['energy'][()], a['mu'][()]
            off = np.append(a['mu'].attrs['offsets'], mu.shape[1]).astype(int)
        self.Ea, self.al = Ea, np.zeros((Ea.size, lmax + 1))
        xg, wg = np.polynomial.legendre.leggauss(16)      # exact for a linear density times P_24
        for i in range(Ea.size):
            x, p = mu[0, off[i]:off[i + 1]], mu[1, off[i]:off[i + 1]]
            h = np.diff(x)
            xm = 0.5 * (x[1:] + x[:-1])[:, None] + 0.5 * h[:, None] * xg
            pm = p[:-1, None] + (p[1:] - p[:-1])[:, None] * (xm - x[:-1, None]) / np.where(h > 0, h, 1)[:, None]
            w = (0.5 * h[:, None] * wg * pm).ravel()
            self.al[i] = np.polynomial.legendre.legvander(xm.ravel(), lmax).T @ w
            self.al[i] /= self.al[i, 0]
        self.lmax = lmax

    def on(self, mt, E):
        y = self.xs.get(mt)
        return np.zeros_like(E) if y is None else np.interp(E, self.E, y)

    def capture(self, E):
        return self.on(102, E) + sum(self.on(m, E) for m in self.xs if 103 <= m <= 117)

    def fission(self, E):
        return self.on(18, E)

    def nubar(self, E):
        if self.nu is None:
            return np.zeros_like(E)
        y, t = self.nu
        if t is not None and b'olynomial' in bytes(t):
            return np.polynomial.polynomial.polyval(E, y)
        return np.interp(E, y[0], y[1])

    def legendre(self, E):
        """Centre-of-mass Legendre moments a_l at energies E, [n, lmax + 1]."""
        i = np.clip(np.searchsorted(self.Ea, E, side='right') - 1, 0, self.Ea.size - 2)
        r = np.clip((E - self.Ea[i]) / (self.Ea[i + 1] - self.Ea[i]), 0, 1)[:, None]
        return (1 - r) * self.al[i] + r * self.al[i + 1]


class Mixture:
    def __init__(self, dens, data):
        self.items = [(data[n], N) for n, N in dens.items()]

    def scatter(self, E):
        return sum(N * d.on(2, E) for d, N in self.items)

    def total(self, E):
        return sum(N * (d.on(2, E) + d.capture(E) + d.fission(E)) for d, N in self.items)

    def nufission(self, E):
        return sum(N * d.nubar(E) * d.fission(E) for d, N in self.items)

    def absorption(self, E):
        return sum(N * (d.capture(E) + d.fission(E)) for d, N in self.items)

    def capture_of(self, name, dens, data, E):
        return dens[name] * data[name].capture(E)


# ---------------------------------------------------------------- snapshot basis
class Basis:
    """Lane energies E [NL], per-bin coefficients: c_j(E') = coef[bin, j] / E' on edges e (all groups concatenated)."""

    def __init__(self, edges, coef, off_bins, off_lanes, E):
        self.e, self.C, self.ob, self.ol, self.E = edges, coef, off_bins, off_lanes, E

    def groups(self):
        return range(len(self.ob) - 1)


class Kernel:
    """Elastic emission of one material from the interpolated flux: K(Eout) -> W [lmax + 1, nout, NL], per unit energy.

    Heavy nuclides are lumped at the mean mass (their windows differ by 1e-4 of lethargy), light ones likewise; a light
    target's kernel is smooth over 2e-3 of lethargy, so its incident bins are merged to that width."""

    def __init__(self, mix, basis, lmax=2, iso_below=2e4, smooth=4000):
        self.b, self.lmax, self.iso_below, self.smooth = basis, lmax, iso_below, smooth
        self.parts = []
        for heavy in (True, False):
            it = [(d, N) for d, N in mix.items if (d.A > 60) == heavy]
            if not it:
                continue
            lead = max(it, key=lambda x: x[1])[0]
            A = sum(N * d.A for d, N in it) / sum(N for _, N in it)
            al = ((A - 1) / (A + 1)) ** 2
            gs = []
            for g in basis.groups():
                e = basis.e[g]
                Em, du = np.sqrt(e[:-1] * e[1:]), np.diff(np.log(e))
                v = (sum(N * d.on(2, Em) for d, N in it) * du / Em / (1 - al))[:, None] * basis.C[g]
                if not heavy and du.size > 3000:
                    le = np.log(e)
                    m = np.unique(np.searchsorted(le, np.arange(le[0], le[-1], 2e-3)))
                    m = m[m < du.size]
                    v = np.add.reduceat(v, m)
                    e = np.append(e[m], e[-1])
                    Em, du = np.sqrt(e[:-1] * e[1:]), np.diff(np.log(e))
                gs.append((e, np.log(e), Em, du, v))
            self.parts.append((lead, A, al, gs))

    def __call__(self, Eout):
        Eout = np.asarray(Eout, float)
        W = np.zeros((self.lmax + 1, Eout.size, self.b.E.size))
        o = np.argsort(Eout)
        Es = Eout[o]
        # above iso_below the emission is formed on at most `smooth` energies per group and interpolated in lethargy
        for part in self.parts:
            for g in self.b.groups():
                e = part[3][g][0]
                lo, hi = np.searchsorted(Es, part[2] * e[0], side='right'), np.searchsorted(Es, e[-1], side='left')
                if hi <= lo or self.b.C[g].shape[1] == 0:
                    continue
                s_ = slice(self.b.ol[g], self.b.ol[g + 1])
                Eo = Es[lo:hi]
                if e[-1] <= self.iso_below:
                    W[:, o[lo:hi], s_] += self._iso(part, g, Eo)
                elif hi - lo > self.smooth:
                    x = np.linspace(np.log(Eo[0]), np.log(Eo[-1]), self.smooth)
                    w = self._general(part, g, np.exp(x)) * np.exp(x)[None, :, None]
                    u = np.log(Eo)
                    j = np.clip(((u - x[0]) / (x[1] - x[0])).astype(int), 0, x.size - 2)
                    t = ((u - x[j]) / (x[1] - x[0]))[None, :, None]
                    W[:, o[lo:hi], s_] += (w[:, j] * (1 - t) + w[:, j + 1] * t) / Eo[None, :, None]
                else:
                    W[:, o[lo:hi], s_] += self._general(part, g, Eo)
        return W

    def _iso(self, part, g, Eo):
        """Isotropic in the centre of mass: P_l(mu_lab) is a polynomial in (E / E')^(1/2), so prefix sums do it."""
        _, A, al, gs = part
        e, ue, Em, du, v = gs[g]
        i0 = max(np.searchsorted(e, Eo[0], side='right') - 1, 0)
        i1 = min(np.searchsorted(e, Eo[-1] / al, side='left') + 1, du.size)
        ue, Em, du, v = ue[i0:i1 + 1], Em[i0:i1], du[i0:i1], v[i0:i1]
        uo = np.log(Eo)
        ut, ub = np.minimum(uo - np.log(al), ue[-1]), np.maximum(uo, ue[0])
        S = {}
        kt, kb = (np.clip(np.searchsorted(ue, u, side='right') - 1, 0, du.size - 1) for u in (ut, ub))
        tt, tb = ((ut - ue[kt]) / du[kt])[:, None], ((ub - ue[kb]) / du[kb])[:, None]
        for p in ((0,), (0, 1, -1), (0, 1, -1, 2, -2))[self.lmax]:
            x = v * (Em ** (-0.5 * p))[:, None] if p else v
            P = np.concatenate([np.zeros((1, x.shape[1])), np.cumsum(x, 0)])
            S[p] = (P[kt] + tt * x[kt] - P[kb] - tb * x[kb]) * (Eo ** (0.5 * p))[:, None]
        out = [S[0]]
        if self.lmax >= 1:
            out.append(0.5 * ((A + 1) * S[1] - (A - 1) * S[-1]))
        if self.lmax >= 2:
            out.append(1.5 * 0.25 * ((A + 1) ** 2 * S[2] - 2 * (A * A - 1) * S[0] + (A - 1) ** 2 * S[-2]) - 0.5 * S[0])
        return np.array(out)

    def _general(self, part, g, Eo):
        """Direct sums over the incident bins of each outgoing energy's window, with the tabulated angular law."""
        d, A, al, gs = part
        e, ue, Em, du, v = gs[g]
        nl = d.lmax + 1
        fac = 2 * np.arange(nl) + 1
        out = np.zeros((self.lmax + 1, Eo.size, v.shape[1]))
        k0 = np.clip(np.searchsorted(e, Eo, side='right') - 1, 0, du.size - 1)
        k1 = np.clip(np.searchsorted(e, np.minimum(Eo / al, e[-1]), side='left') - 1, 0, du.size - 1)
        # the angular law varies slowly with the incident energy: moments on a coarse grid of the window
        for q in range(Eo.size):
            b0, b1 = k0[q], k1[q] + 1
            top = min(Eo[q] / al, e[-1])
            Ep, w = Em[b0:b1].copy(), np.ones(b1 - b0)
            l_ = max(Eo[q], e[b0])
            if b1 - b0 == 1:
                w[0] = max(np.log(top / l_), 0.0) / du[b0]; Ep[0] = np.sqrt(l_ * top)
            else:
                w[0] = np.log(e[b0 + 1] / l_) / du[b0]; Ep[0] = np.sqrt(l_ * e[b0 + 1])
                w[-1] = np.log(top / e[b1 - 1]) / du[b1 - 1]; Ep[-1] = np.sqrt(top * e[b1 - 1])
            r = np.clip(Eo[q] / Ep, al, 1.0)
            mc = np.clip((2 * r - 1 - al) / (1 - al), -1, 1)
            a_ = d.legendre(np.array([l_, top]))
            t = ((Ep - l_) / max(top - l_, 1e-300))[:, None]
            f = np.maximum((np.polynomial.legendre.legvander(mc, d.lmax) * ((1 - t) * a_[0] + t * a_[1]) * fac).sum(1), 0.0)      # 2 f(mu_cm)
            w = w * f
            x = v[b0:b1]
            out[0, q] = w @ x
            if self.lmax >= 1:
                ml = np.clip(0.5 * ((A + 1) * np.sqrt(r) - (A - 1) / np.sqrt(r)), -1, 1)
                out[1, q] = (w * ml) @ x
            if self.lmax >= 2:
                out[2, q] = (w * (1.5 * ml * ml - 0.5)) @ x
        return out


class Emission:
    """The field's emission as a function of energy: q(E) [R, NM, nE] = W_l(E) phi_lm + fission(E)."""

    def __init__(self, cell, kernels, I, fission):
        self.cell, self.K, self.I, self.fission = cell, kernels, I, fission

    def scatter(self, E):
        c = self.cell
        rep, op = c.representatives()
        u = np.unique(rep)
        q = np.zeros((u.size, NM, len(E)))
        for m, K in enumerate(self.K):
            W = K(E)
            r = np.flatnonzero(c.mat[u] == m)
            for k in range(NM):
                if ORD[k] <= K.lmax:
                    q[r, k] = self.I[u[r], k] @ W[ORD[k]].T
        # the other regions by symmetry
        j = np.searchsorted(u, rep)
        out = np.empty((c.R, NM, len(E)))
        for o, (p, sw, fx, fy) in enumerate(c.maps):
            r = np.flatnonzero(op == o)
            if r.size:
                Y = q[j[r]]
                a, b_ = (2, 1) if sw else (1, 2)
                sx, sy = (fy, fx) if sw else (fx, fy)
                out[r, 0], out[r, 1], out[r, 2] = Y[:, 0], sx * Y[:, a], sy * Y[:, b_]
                out[r, 3], out[r, 4] = (Y[:, 4], Y[:, 3]) if sw else (Y[:, 3], Y[:, 4])
                out[r, 5] = fx * fy * Y[:, 5]
        return out

    def __call__(self, E):
        q = self.scatter(E)
        q[:, 0] += self.fission(E)
        return q


def sobol(n, P, seed):
    from scipy.stats import qmc
    u = qmc.Sobol(4, seed=seed).random(n)
    return np.ascontiguousarray(np.c_[(u[:, 0] - 0.5) * P, (u[:, 1] - 0.5) * P, 2 * np.pi * u[:, 2], 2 * u[:, 3] - 1])


class Cell:
    """The pin cell: the field's own regions (one fuel part per mesh cell), optionally with the fuel cut into rings."""

    def __init__(self, field, P=3.0, n=28, rings=(0.4096,), H=2.0):
        with h5py.File(Path(field) / 'rmc_field.h5') as f:
            mb, mid = f['regions/mesh_bin'][()], f['regions/material_id'][()]
            if 'pitch' in f.attrs:                       # fastres/geometry.py
                P, n, H = float(f.attrs['pitch']), int(f.attrs['mesh']), float(f.attrs['height'])
                if abs(rings[-1] - float(f.attrs['radius'])) > 1e-9:
                    raise ValueError('the outermost ring is not the fuel radius')
        with h5py.File(Path(field) / 'rmc_volumes.h5') as f:
            self.V0 = f['V_A'][()]
        fm = 1 if (mid == 1).sum() < (mid == 2).sum() or 'pitch' in h5py.File(Path(field) / 'rmc_field.h5').attrs else 2
        self.fuel_id = fm
        rr = np.asarray(rings, float)
        mod, fu = np.full(n * n, -1, np.int32), np.full((n * n, rr.size), -1, np.int32)
        parent = list(range(mid.size))                    # region -> the field's region
        self.R0 = mid.size
        for r, (b, m) in enumerate(zip(mb % (n * n), mid)):
            if m != fm:
                mod[b] = r
        k = 0
        lab = np.arange(mid.size)
        regs, par = [], []
        # moderator regions keep their order; fuel regions are split by ring
        new = {}
        for r in range(mid.size):
            if mid[r] != fm:
                new[(r, 0)] = len(par); par.append(r)
        h = P / n
        for r in range(mid.size):
            if mid[r] == fm:
                b = mb[r] % (n * n)
                ix, iy = b % n, b // n
                xs, ys = np.array([ix, ix + 1]) * h - P / 2, np.array([iy, iy + 1]) * h - P / 2
                cx, cy = np.clip(0, *xs), np.clip(0, *ys)
                near, far = np.hypot(cx, cy), np.hypot(np.abs(xs).max(), np.abs(ys).max())
                for q in range(rr.size):
                    if near < rr[q] and far > (rr[q - 1] if q else 0.0):
                        new[(r, q)] = len(par); par.append(r)
                        fu[b, q] = new[(r, q)]
        for b in range(n * n):
            if mod[b] >= 0:
                mod[b] = new[(mod[b], 0)]
        self.P, self.n, self.rr, self.mod, self.fuel = P, n, rr, mod, np.ascontiguousarray(fu)
        self.parent = np.array(par)
        self.R = len(par)
        self.mat = (mid[self.parent] == fm).astype(np.int32)
        self.lib = library()
        self._one_pin(P, n)
        self.V = self._volumes(H)
        # symmetries of the square: region maps with the moments' signs and swaps
        ij = np.arange(n * n).reshape(n, n)               # [iy, ix]
        self.maps = []
        for sw in (0, 1):
            for fx in (1, -1):
                for fy in (1, -1):
                    m = ij[::fy, ::fx]
                    if sw:
                        m = m.T
                    m = m.ravel()                         # cell b takes the value of cell m[b]
                    p = np.arange(self.R)
                    ok = mod >= 0
                    p[mod[ok]] = mod[m[ok]]
                    ok2 = self.fuel >= 0
                    p[self.fuel[ok2]] = self.fuel[m][ok2]
                    self.maps.append((p, sw, fx, fy))

    def _one_pin(self, P, n):
        """What a lattice has in general (class Lattice): box sides, mesh cells, pitch, mesh cells per pin, the material of every
        pin's cylinder, and the pin and the ring (-1 outside the cylinder) of every region."""
        self.L, self.N, self.p, self.nl, self.pins, self.ptype = (P, P), (n, n), P, n, (1, 1), np.ones(1, np.int32)
        self.pin, self.ring = np.zeros(self.R, np.int32), np.full(self.R, -1, np.int32)
        for q in range(self.rr.size):
            f = self.fuel[:, q]
            self.ring[f[f >= 0]] = q
        self.npins = 1                                   # of the problem itself
        self._classes()

    def _classes(self):
        """Pins that the cell's symmetries map onto each other are one orbit; a class is an orbit's moderator or its fuel."""
        n = self.npins
        orb = np.arange(n)
        first = np.unique(self.pin, return_index=True)[1]                # a region of every pin
        for p, *_ in getattr(self, 'maps', []):
            orb = np.minimum(orb, self.pin[p[first]])
        for _ in range(3):
            orb = orb[orb]
        u, self.orbit = np.unique(orb, return_inverse=True)              # [pins]
        self.orbits, self.mult = u.size, np.bincount(self.orbit)
        key = 2 * self.orbit[self.pin] + (self.mat > 0)
        k, c = np.unique(key, return_inverse=True)
        self.cls, self.cls_orbit, self.cls_mat = c.astype(np.int32), k // 2, np.zeros(k.size, int)
        self.cls_mat[c] = self.mat                       # the material of every class

    def centre(self, b):
        """Centre of the pin of the mesh cells b."""
        i, j = np.asarray(b) % self.N[0], np.asarray(b) // self.N[0]
        return (i // self.nl + 0.5) * self.p - 0.5 * self.L[0], (j // self.nl + 0.5) * self.p - 0.5 * self.L[1]

    def _volumes(self, H):
        """Region volumes: the mesh cell's overlap with each disc, by fine quadrature in one coordinate, scaled to the field's."""
        n, h, P = self.n, self.P / self.n, self.P
        def disc(r):
            m = 400
            x = ((np.arange(n * m) + 0.5) / m) * h - P / 2
            y = np.sqrt(np.maximum(r * r - x * x, 0.0))
            e = np.arange(n + 1) * h - P / 2
            c = np.clip(np.minimum(y[:, None], e[None, 1:]) - np.maximum(-y[:, None], e[None, :-1]), 0, None)     # [x, iy]
            return c.reshape(n, m, n).mean(1).T.ravel() * h                       # [iy * n + ix]
        A = np.array([disc(r) for r in self.rr])
        V = np.zeros(self.R)
        for b in range(n * n):
            if self.mod[b] >= 0:
                V[self.mod[b]] = h * h - A[-1][b]
            for q in range(self.rr.size):
                if self.fuel[b, q] >= 0:
                    V[self.fuel[b, q]] = A[q][b] - (A[q - 1][b] if q else 0.0)
        V = np.maximum(V, 1e-12) * H
        s = np.bincount(self.parent, V, self.R0)
        return V * (self.V0 / s)[self.parent]

    def representatives(self):
        """(rep, op): region r takes its moments from region rep[r] through symmetry op[r]."""
        if not hasattr(self, '_rep'):
            P = np.array([p for p, *_ in self.maps])
            self._op = P.argmin(0)
            self._rep = P.min(0)
        return self._rep, self._op

    def symmetrize(self, X):
        """Average region moments [R, NM, ...] over the eight symmetries."""
        out = np.zeros_like(X)
        for p, sw, fx, fy in self.maps:
            Y = X[p]
            if sw:
                out[:, 0] += Y[:, 0]; out[:, 1] += fy * Y[:, 2]; out[:, 2] += fx * Y[:, 1]      # (x, y) <- (fx y, fy x)
                out[:, 3] += Y[:, 4]; out[:, 4] += Y[:, 3]; out[:, 5] += fx * fy * Y[:, 5]
            else:
                out[:, 0] += Y[:, 0]; out[:, 1] += fx * Y[:, 1]; out[:, 2] += fy * Y[:, 2]
                out[:, 3] += Y[:, 3]; out[:, 4] += Y[:, 4]; out[:, 5] += fx * fy * Y[:, 5]
        return out / len(self.maps)

    def sweep(self, st, q, rays, dead=40.0, act=60.0):
        """Flux moments per region and energy [R, NM, nE] (4 pi psi averaged over the region and direction)."""
        nE = st.shape[1]
        I, ln, A = np.zeros(self.R * NM * nE), np.zeros(self.R), np.zeros(self.R * NM)
        self.lib.sweep(self.P, self.n, self.rr.size, self.rr, self.mod, self.fuel.ravel(), self.R, self.mat, nE, np.ascontiguousarray(st).ravel(),
                       np.ascontiguousarray(q).ravel(), len(rays), rays.ravel(), dead, act, I, ln, A)
        I, A = self.symmetrize(I.reshape(self.R, NM, nE)), self.symmetrize(A.reshape(self.R, NM))
        ln = self.symmetrize(np.repeat(ln[:, None], NM, 1) * np.eye(1, NM))[:, 0]
        out = I / ln[:, None, None]
        out[:, 1:] -= (A[:, 1:] / ln[:, None])[:, :, None] * out[:, :1]       # the isotropic part has no higher moment
        self.length = ln
        return out

    def train(self, st, q, rays, groups, ng, dead=40.0, act=60.0):
        nE = st.shape[1]
        T = np.zeros(len(rays) * ng * nE)
        self.lib.train(self.P, self.n, self.rr.size, self.rr, self.mod, self.fuel.ravel(), self.R, self.mat, nE, np.ascontiguousarray(st).ravel(),
                       np.ascontiguousarray(q).ravel(), len(rays), rays.ravel(), dead, act, ng, groups.ravel(), T)
        return T.reshape(-1, nE)


    def train_multi(self, st, q, rays, groups, ng, masks, f, dead=40.0, act=60.0):
        """Training integrals [sources, rays * ng, nE] of the sources q masks_s f_s(E)."""
        nE, ns = st.shape[1], len(masks)
        T = np.zeros(ns * len(rays) * ng * nE)
        self.lib.train_multi(self.P, self.n, self.rr.size, self.rr, self.mod, self.fuel.ravel(), self.R, self.mat, nE, np.ascontiguousarray(st).ravel(),
                             np.ascontiguousarray(q).ravel(), len(rays), rays.ravel(), dead, act, ng, groups.ravel(), ns,
                             np.ascontiguousarray(masks, np.int32).ravel(), np.ascontiguousarray(f, float).ravel(), T)
        return T.reshape(ns * len(rays) * ng, nE)


class Lattice(Cell):
    """A reflective box of mx x my pins as the quarter x, y > 0 of a periodic cell twice as large in both directions, which is
    its own mirror image in the two axes: every region outside the quarter takes the emission and the flux of its image through
    one of the cell's symmetries, and the sweeps need no reflection. Region keys from fastres/geometry.py."""

    def __init__(self, field, rings=(0.4096,)):
        with h5py.File(Path(field) / 'rmc_field.h5') as f:
            a = dict(f.attrs)
            mb, mid = f['regions/mesh_bin'][()], f['regions/material_id'][()]
        with h5py.File(Path(field) / 'rmc_volumes.h5') as f:
            self.V0 = f['V_A'][()]
        p, n, H = float(a['pitch']), int(a['mesh']), float(a['height'])
        pins = np.asarray(a['pins'], int)                # [my, mx]: the fuel of every pin, -1 for none
        my, mx = pins.shape
        rr = np.asarray(rings, float)
        if abs(rr[-1] - float(a['radius'])) > 1e-9:
            raise ValueError('the outermost ring is not the fuel radius')
        mod_id = int(a['moderator'])
        self.R0 = mid.size
        nx, ny = mx * n, my * n                          # the problem's own mesh
        at = np.full((2, nx * ny), -1, np.int64)         # the field's region of every mesh cell, moderator and fuel
        at[(mid != mod_id).astype(int), mb] = np.arange(mid.size)
        # one pin's pieces: areas of the rings in its mesh cells
        self.P, self.n, self.rr = p, n, rr
        h = p / n
        A = self._discs(p, n, rr)                        # [rings, cells] cumulative
        part = np.diff(np.r_[np.zeros((1, n * n)), A], axis=0)
        part[part < 1e-13 * h * h] = 0.0
        Nx, Ny = 2 * nx, 2 * ny
        iy, ix = np.divmod(np.arange(Nx * Ny), Nx)
        x0, y0 = np.where(ix >= nx, ix - nx, nx - 1 - ix), np.where(iy >= ny, iy - ny, ny - 1 - iy)
        own = y0 * nx + x0                               # the problem's mesh cell whose image this is
        quarter = (ix < nx).astype(int) + 2 * (iy < ny)
        t = pins[y0 // n, x0 // n]                       # fuel of its pin
        loc = (y0 % n) * n + x0 % n
        rec = []                                         # quarter, mesh cell, ring (-1 moderator), area
        am = np.where(t >= 0, h * h - A[-1][loc], h * h)
        k = np.flatnonzero((am > 0) & (at[0][own] >= 0))
        rec.append(np.c_[quarter[k], k, np.full(k.size, -1), am[k]])
        for q in range(rr.size):
            k = np.flatnonzero((t >= 0) & (part[q][loc] > 0) & (at[1][own] >= 0))
            rec.append(np.c_[quarter[k], k, np.full(k.size, q), part[q][loc[k]]])
        rec = np.concatenate(rec)
        rec = rec[np.lexsort((rec[:, 2], rec[:, 1], rec[:, 0]))]
        b, self.ring = rec[:, 1].astype(int), rec[:, 2].astype(np.int32)
        self.R = len(b)
        self.mod, self.fuel = np.full(Nx * Ny, -1, np.int32), np.full((Nx * Ny, rr.size), -1, np.int32)
        m = self.ring < 0
        self.mod[b[m]] = np.flatnonzero(m)
        self.fuel[b[~m], self.ring[~m]] = np.flatnonzero(~m)
        self.parent = at[(~m).astype(int), own[b]]
        if (np.bincount(self.parent, minlength=self.R0) == 0).any():
            raise ValueError('a region of the field without a part of the cell')
        self.mat = np.where(m, 0, t[b] + 1).astype(np.int32)
        self.L, self.N, self.p, self.nl, self.pins = (2 * mx * p, 2 * my * p), (Nx, Ny), p, n, (2 * mx, 2 * my)
        self.npins, self.layout = mx * my, pins
        jy, jx = np.divmod(np.arange(4 * mx * my), 2 * mx)
        fold = lambda j, m_: np.where(j >= m_, j - m_, m_ - 1 - j)
        self.ptype = (pins[fold(jy, my), fold(jx, mx)] + 1).astype(np.int32)
        self.pin = ((y0 // n) * mx + x0 // n)[b].astype(np.int32)        # of the problem
        V = rec[:, 3] * H
        self.V = V * (self.V0 / np.bincount(self.parent, V, self.R0))[self.parent]     # the four images share the region's volume
        self.lib = library()
        ij = np.arange(Nx * Ny).reshape(Ny, Nx)
        self.maps = []
        for sw in (0, 1) if mx == my else (0,):
            for fx in (1, -1):
                for fy in (1, -1):
                    g = ij[::fy, ::fx]
                    g = (g.T if sw else g).ravel()
                    q = np.full(self.R, -1)
                    ok = (self.mod >= 0) & (self.mod[g] >= 0)
                    q[self.mod[ok]] = self.mod[g][ok]
                    ok = (self.fuel >= 0) & (self.fuel[g] >= 0)
                    q[self.fuel[ok]] = self.fuel[g][ok]
                    if (q >= 0).all() and (self.mat[q] == self.mat).all():
                        self.maps.append((q, sw, fx, fy))
        self._classes()

    @staticmethod
    def _discs(P, n, rr):
        h, m = P / n, 400
        x = ((np.arange(n * m) + 0.5) / m) * h - P / 2
        e = np.arange(n + 1) * h - P / 2
        out = []
        for r in rr:
            y = np.sqrt(np.maximum(r * r - x * x, 0.0))
            c = np.clip(np.minimum(y[:, None], e[None, 1:]) - np.maximum(-y[:, None], e[None, :-1]), 0, None)
            out.append(c.reshape(n, m, n).mean(1).T.ravel() * h)
        return np.array(out)

    def sweep(self, *a, **k):
        raise NotImplementedError('the snapshot low order takes one pin')

    train = train_multi = sweep


def cell(field, rings=(0.4096,)):
    """The pin cell or the lattice of a field directory."""
    with h5py.File(Path(field) / 'rmc_field.h5') as f:
        lat = 'pins' in f.attrs
    return Lattice(field, rings) if lat else Cell(field, rings=rings)


def deim(V):
    p = [int(np.argmax(np.abs(V[:, 0])))]
    for j in range(1, V.shape[1]):
        c = np.linalg.solve(V[p][:, :j], V[p, j])
        p.append(int(np.argmax(np.abs(V[:, j] - V[:, :j] @ c))))
    return np.array(p)


def fine_bins(edges, mixes, extra, dlog=3e-3, wmax=4e-3, merge=True):
    """Incident bins of one group: the nuclides' data points, split where a total cross section changes by more than dlog
    between two of them and, with merge, joined up to a total variation of dlog or a width of wmax in lethargy."""
    e = np.unique(np.concatenate([edges] + extra))
    e = e[(e >= edges[0]) & (e <= edges[-1])]
    keep = np.r_[True, np.diff(np.log(e)) > 1e-9]
    e = e[keep]
    e[-1] = edges[-1]
    le = np.log(e)
    k = np.ceil(np.diff(le) / wmax)
    for m in mixes:
        k = np.maximum(k, np.ceil(np.abs(np.diff(np.log(m.total(e)))) / dlog))
    k = np.clip(k, 1, 400).astype(int)
    f = np.repeat(np.arange(k.size), k)
    j = np.arange(f.size) - np.repeat(np.cumsum(k) - k, k)
    e = np.append(np.exp(le[f] + j / k[f] * (le[f + 1] - le[f])), e[-1])
    if merge:
        tv = np.diff(np.log(e)) / wmax
        for m in mixes:
            tv = np.maximum(tv, np.abs(np.diff(np.log(m.total(e)))) / dlog)
        tv = np.concatenate([[0.0], np.cumsum(tv)])
        i = np.unique(np.concatenate([[0], np.searchsorted(tv, np.arange(1.0, tv[-1])), [e.size - 1]]))
        e = e[i]
    return e


def classes(cell, radii=(0.7,), fuel_radii=(0.36,)):
    """Region masks whose emissions vary independently of each other: the fuel's interior and rim (by ring), the moderator
    near the fuel and far from it. Returns (masks, number of fuel classes)."""
    n, h = cell.n, cell.P / cell.n
    x = (np.arange(n) + 0.5) * h - cell.P / 2
    rho = np.hypot(*np.meshgrid(x, x)).ravel()
    r = np.zeros(cell.R)
    ok = cell.mod >= 0
    r[cell.mod[ok]] = rho[ok]
    fu = cell.mat == 1
    outer = np.zeros(cell.R)
    for q in range(cell.rr.size):
        k = cell.fuel[:, q]
        outer[k[k >= 0]] = cell.rr[q]
    out, lo = [], 0.0
    for hi in [v for v in fuel_radii if (cell.rr <= v + 1e-9).any() and (cell.rr > v + 1e-9).any()] + [np.inf]:
        out.append(fu & (outer > lo + 1e-9) & (outer <= hi + 1e-9))
        lo = hi
    nf, lo = len(out), 0.0
    for hi in list(radii) + [np.inf]:
        out.append(~fu & (r >= lo) & (r < hi))
        lo = hi
    return out, nf


def build_basis(cell, mixes, groups, source, tol, extra, sizes=(8, 12, 16, 20, 24, 28, 32, 40, 48, 56, 64, 80), nray=48, ng=10, ncand=2500, seed=3,
                chunk=2000, dlog=2e-2, wmax=5e-3, shapes=2, rough=2, ntest=48, rcond=1e-9, verbose=True):
    """source(E) -> q [R, NM, nE] per unit energy. One set of coefficients has to serve every source the solution can form,
    so the training rows stack independent ones: each region class alone, times powers of the lethargy (shapes) and, in the
    fuel, times functions of its cross section (rough). Rows are scaled to unit rms of E I: errors are relative. The
    number of lanes is chosen by the error on rays that took no part in the fit."""
    rng = np.random.default_rng(seed)
    fu = np.flatnonzero(cell.mat == 1)
    nfg = 4

    def rayset(n, sd):
        grp = np.empty((n, cell.R), np.int32)
        for i in range(n):
            grp[i] = rng.integers(nfg, ng, cell.R)
            grp[i, fu] = rng.integers(0, nfg, fu.size)
        return sobol(n, cell.P, sd), grp
    fit, tst = rayset(nray, seed), rayset(ntest, seed + 1000)
    cl, ncf = classes(cell)
    masks = np.array([m for c, m in enumerate(cl) for _ in range(shapes + (rough if c < ncf else 0))], np.int32)
    E_, C_, ed, ob, ol, info = [], [], [], [0], [0], []
    for g in range(len(groups) - 1):
        e = fine_bins(np.array([groups[g], groups[g + 1]]), mixes, extra, dlog, wmax)
        mid = np.sqrt(e[:-1] * e[1:])
        n = mid.size
        du = np.diff(np.log(e))
        u0, u1 = np.log(e[0]), np.log(e[-1])

        def T(E, rs):
            st = np.array([m.total(E) for m in mixes])
            x = 2 * (np.log(E) - u0) / (u1 - u0) - 1
            lf = np.log(st[1])
            f = []
            for c in range(len(cl)):
                f += [np.ones_like(E), x, 2 * x * x - 1][:shapes]
                if c < ncf:
                    f += [1 / (1 + np.exp(-(lf - v))) for v in (1.0, 2.5)][:rough]
            return cell.train_multi(st, source(E), rs[0], rs[1], ng, masks, np.array(f)) * E
        pr = 0.5 * du / du.sum() + 0.5 / n
        cand = np.unique(rng.choice(n, min(ncand, n), p=pr)) if n > ncand else np.arange(n)
        chk = np.unique(rng.choice(n, min(800, n), p=pr))
        X, Z = T(mid[cand], fit), T(mid[chk], tst)
        rows, rz = np.abs(X).max(1) > 0, np.abs(Z).max(1) > 0
        sc, sz = 1 / np.sqrt((X[rows] ** 2).mean(1))[:, None], 1 / np.sqrt((Z[rz] ** 2).mean(1))[:, None]
        isf = (np.arange(Z.shape[0]) % ng < nfg)[rz]
        X, Z = X[rows] * sc, Z[rz] * sz
        w, V = np.linalg.eigh(X.T @ X)
        V = V[:, ::-1]
        best = None
        for L in [v for v in sizes if v <= min(X.shape)]:
            p = cand[deim(V[:, :L])]
            B = T(mid[p], fit)[rows] * sc
            P = np.linalg.pinv(B, rcond=rcond)
            r = Z - (T(mid[p], tst)[rz] * sz) @ (P @ (T(mid[chk], fit)[rows] * sc))
            ef, em = np.sqrt((r[isf] ** 2).mean()), np.sqrt((r[~isf] ** 2).mean())
            if best is None or max(ef, em) < best[0]:
                best = (max(ef, em), L, p, P, ef, em)
            if max(ef, em) < tol:
                break
        _, L, p, P, ef, em = best
        C_g = np.empty((n, L))
        for a in range(0, n, chunk):
            s_ = slice(a, min(n, a + chunk))
            C_g[s_] = (P @ (T(mid[s_], fit)[rows] * sc)).T
        nrm = float(np.abs(C_g).sum(1).max())
        C_g *= mid[p]                       # E' I(E') = sum C E_j I(E_j): c_j(E') = C[bin, j] / E'
        E_.append(mid[p]); C_.append(C_g); ed.append(e)
        ob.append(ob[-1] + n); ol.append(ol[-1] + L)
        info.append(dict(group=g, bins=n, lanes=L, fuel=float(ef), moderator=float(em), norm=nrm))
        if verbose:
            print(f'  basis group {g}: {n} bins, {L} lanes, error on independent rays fuel {ef:.1e} moderator {em:.1e}, largest coefficient sum {nrm:.1f}', flush=True)
    b = Basis(ed, C_, ob, ol, np.concatenate(E_))
    b.info = info
    return b


# ---------------------------------------------------------------- the present field as a first source
class FieldSource:
    """The stored field's isotropic emission as a smooth function of energy: E q linear in lethargy between bin centres."""

    def __init__(self, field, cell, volumes=None):
        fd = Path(field)
        with h5py.File(fd / 'rmc_lifts.h5') as f:
            fe, ge = f['fine_edges'][()], f['group_edges'][()]
            hs, hf = (f[k][()].reshape(-1, fe.size - 1) for k in ('h_s', 'h_f'))
            rows = f['region_rows'][()]
        with h5py.File(fd / 'rmc_field.h5') as f:
            Qs, Qf = (f['regions/' + k][()].reshape(cell.R0, -1) for k in ('Q_s', 'Q_f'))
            self.k = float(f.attrs['k_mg'])
        with h5py.File(fd / 'rmc_volumes.h5') as f:
            sc = float(f.attrs['scale'])
        gof = np.clip(np.searchsorted(ge, np.sqrt(np.maximum(fe[:-1], 1e-6) * fe[1:]), side='right') - 1, 0, ge.size - 2)
        self.x = 0.5 * (np.log(fe[1:]) + np.log(np.maximum(fe[:-1], 1e-5)))
        self.fe, self.ge = fe, ge
        E = np.exp(self.x)
        self.s = (hs[rows] * Qs[:, gof] * sc * E)[cell.parent]           # E q(E) per unit volume
        self.f = (hf[rows] * Qf[:, gof] * sc * E)[cell.parent]
        self.dE = np.diff(fe)

    def at(self, E, which):
        t = self.s if which == 's' else self.f
        x = np.log(E)
        j = np.clip(np.searchsorted(self.x, x) - 1, 0, self.x.size - 2)
        w = np.clip((x - self.x[j]) / (self.x[j + 1] - self.x[j]), 0, 1)
        return (t[:, j] * (1 - w) + t[:, j + 1] * w) / E

    def __call__(self, E):
        q = np.zeros((self.s.shape[0], NM, E.size))
        q[:, 0] = self.at(E, 's') + self.at(E, 'f')
        return q


def group_transfer(mix, basis):
    """[G, NL]: probability-weighted scattering from each lane's flux into each outgoing group (elastic, exact in the angular law
    up to the Legendre order kept); what falls below the lowest edge is lost to the cutoff."""
    G, NL = len(basis.ob) - 1, basis.E.size
    lo = np.array([basis.e[g][0] for g in range(G)] + [basis.e[-1][-1]])
    out = np.zeros((G, NL))
    for d, N in mix.items:
        A = d.A
        al = ((A - 1) / (A + 1)) ** 2
        for g in basis.groups():
            e = basis.e[g]
            Em, du = np.sqrt(e[:-1] * e[1:]), np.diff(np.log(e))
            w = N * d.on(2, Em) * du
            a_ = None
            for h in range(g + 1):
                # P(E' -> [lo_h, lo_h+1]) from the cumulative of the centre-of-mass law
                def cdf(Ex):
                    nonlocal a_
                    mc = np.clip((2 * Ex / Em - 1 - al) / (1 - al), -1, 1)
                    F = 0.5 * (mc + 1)
                    hit = (mc > -1) & (mc < 1)
                    if e[-1] > 2e4 and hit.any():
                        a_ = d.legendre(Em[hit])
                        Pn = np.polynomial.legendre.legvander(mc[hit], d.lmax + 1)
                        F[hit] += 0.5 * (a_[:, 1:] * (Pn[:, 2:] - Pn[:, :-2])).sum(1)     # int (2l+1)/2 a_l P_l = a_l (P_l+1 - P_l-1) / 2
                    return F
                p = cdf(lo[h + 1]) - cdf(lo[h])
                if np.any(p != 0):
                    out[h, basis.ol[g]:basis.ol[g + 1]] += (w * p) @ basis.C[g]
    return out


class LowOrder:
    def __init__(self, cell, mixes, basis, fission, rays, lmax=2, dead=40.0, act=60.0):
        """fission(E) -> isotropic fission emission [R, nE] normalized to one birth over the cell."""
        self.cell, self.mixes, self.b, self.rays, self.lmax = cell, mixes, basis, rays, lmax
        self.dead, self.act = dead, act
        E = basis.E
        self.st = np.array([m.total(E) for m in mixes])
        t0 = time.perf_counter()
        self.K = [Kernel(m, basis, lmax) for m in mixes]
        self.W = [K(E) for K in self.K]
        self.fission = fission
        self.qf = fission(E)
        self.S = {}
        self.t_W = time.perf_counter() - t0
        self.n = 0

    def emission(self, I, W=None):
        """q_lm [R, NM, nE] = W_l phi_lm with the region's material."""
        W = self.W if W is None else W
        out = np.zeros((self.cell.R, NM, W[0].shape[1]))
        for m in range(len(W)):
            r = np.flatnonzero(self.cell.mat == m)
            for k in range(NM):
                if ORD[k] <= self.lmax:
                    out[r, k] = I[r, k] @ W[m][ORD[k]].T
        return out

    def flux(self, qs):
        q = qs.copy()
        q[:, 0] += self.qf
        self.n += 1
        I = self.cell.sweep(self.st, q, self.rays, self.dead, self.act)
        # the lattice does not leak: collisions = emission at every lane energy (the sweep's ray noise removed); linear in q
        V, vt = self.V, self.V @ self.st[self.cell.mat]
        I[:, 0] += (V @ (q[:, 0] - self.st[self.cell.mat] * I[:, 0])) / vt
        return I

    def group_balance(self, I, Qg):
        """The same per group with the interpolated flux: collisions of group g = its emission Qg [G]."""
        ol, E = self.b.ol, self.b.E
        if not hasattr(self, 'St'):
            self.St = self.weights(lambda m, E: m.total(E))
        col = np.einsum('r,rj,rj->j', self.V, self.St[self.cell.mat], I[:, 0])
        den = (self.V @ self.St[self.cell.mat]) / E
        for g in self.b.groups():
            s_ = slice(ol[g], ol[g + 1])
            I[:, 0, s_] += (Qg[g] - col[s_].sum()) / den[s_].sum() / E[s_]
        return I

    def group_emission(self, I):
        """Scattering emission per group, volume integrated: exact outgoing integrals of the interpolated flux."""
        if not hasattr(self, 'Wg'):
            self.Wg = [group_transfer(m, self.b) for m in self.mixes]       # [G, NL]
        M = np.array([self.V[self.cell.mat == m] @ I[self.cell.mat == m, 0] for m in range(len(self.mixes))])
        return sum(self.Wg[m] @ M[m] for m in range(len(self.mixes)))

    def weights(self, fn):
        """S [materials, NL] = int Sigma(E) c_j(E) dE of a macroscopic cross section fn(mix, E)."""
        b, out = self.b, []
        for m in self.mixes:
            out.append(np.concatenate([(fn(m, np.sqrt(b.e[g][:-1] * b.e[g][1:])) * np.diff(np.log(b.e[g]))) @ b.C[g] for g in b.groups()]))
        return np.array(out)

    def rate(self, I, fn):
        """Volume-integrated rate per region."""
        S = self.weights(fn)
        V = self.V
        return V * np.einsum('rj,rj->r', S[self.cell.mat], I[:, 0])

    def step(self, I):
        """One collision and flight: the flux moments of the emission of I and the fixed births."""
        J = self.flux(self.emission(I))
        return self.group_balance(J, self.group_emission(I) + self.Qfg)

    def solve(self, I0, tol=2e-5, maxit=80, verbose=True):
        """Scattering emission at the lanes for the fixed fission source, by GMRES on the sweep."""
        from scipy.sparse.linalg import LinearOperator, gmres
        D = np.broadcast_to(self.b.E, I0.shape)          # unknowns scaled by E: comparable sizes over the energy range
        b = self.step(np.zeros_like(I0))
        n = I0.size
        A = LinearOperator((n, n), matvec=lambda x: x - ((self.step(x.reshape(I0.shape) / D) - b) * D).ravel())
        rhs = (b * D).ravel()
        hist = []
        def cb(r):
            hist.append(r)
            if verbose and len(hist) % 20 == 0:
                print(f'    iteration {len(hist)}: residual {r:.2e}, {self.n} sweeps', flush=True)
        x, info = gmres(A, rhs, x0=(I0 * D).ravel(), rtol=tol, atol=0, restart=40, maxiter=maxit, callback=cb, callback_type='pr_norm')
        return x.reshape(I0.shape) / D, hist
