"""RMC against analog on the 2D g30 pincell (lab2d physics, fixed fission source, U-238 capture by ring).

RMC here is the lean fixed-source form: R_j = L_j + delta_j, L_j = <Sigma_c8 1_j, psi~> by deterministic
line quadrature (the field's own capture), delta_j from one correction history per residual state
(depth-first, expected-value track-length tallies, no bank, no cancellation). The residual at a state is
the production estimator with M kernel samples, plain or with the flux table as an exact-mean control.
States are drawn from a pilot table of |r| times the whole-fuel capture importance (with a defensive part).
Analog: histories from the fission source with the same physics and tallies. Costs are measured in the same
C code (one thread)."""
import ctypes, json, os, sys, time
import numpy as np
import lab2d as l2

HERE = os.path.dirname(os.path.abspath(__file__))
_SO = os.path.join(HERE, 'liblabmc.so')
if not os.path.exists(_SO) or os.path.getmtime(_SO) < os.path.getmtime(os.path.join(HERE, 'labmc.c')):
    os.system(f'gcc -O3 -march=native -shared -fPIC -o {_SO} {os.path.join(HERE, "labmc.c")} -lm')
MC = ctypes.CDLL(_SO)
dp = np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS')
ip = np.ctypeslib.ndpointer(dtype=np.int32, flags='C_CONTIGUOUS')
MC.mc_setup.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_int, dp, ctypes.c_int, dp, dp, dp, dp, dp,
                        ctypes.c_int, dp, dp, dp]
MC.analog_run.argtypes = [ctypes.c_long, ctypes.c_uint64, dp, dp]
MC.correction_run.argtypes = [ctypes.c_long, dp, dp, dp, ip, ctypes.c_uint64, dp]
NT = 8


class Bench:
    def __init__(self, L):
        self.L = L
        ne = L.grid.n
        self.rt = L.RF * np.sqrt(np.arange(1, NT + 1) / NT)
        fuel_shell = int(np.nonzero(L.mat == 0)[0][0]); mod_shell = int(np.nonzero(L.mat == 1)[0][0])
        self.gsig = np.ascontiguousarray(np.stack([np.stack([L.gsigs[g, fuel_shell], L.gsigs[g, mod_shell]])
                                                   for g in range(len(L.ga))]))
        self.siga = np.ascontiguousarray(L.sigt - self.gsig.sum(0))
        self.chicdf = np.ascontiguousarray(np.cumsum(L.chi) / L.chi.sum())
        self.sigc8 = np.ascontiguousarray(L.sigc8.astype(float))
        self._keep = [self.rt, self.gsig, self.siga, self.chicdf, self.sigc8]
        MC.mc_setup(L.P, L.RF, NT, self.rt, ne, np.ascontiguousarray(L.grid.u_edges), np.ascontiguousarray(L.grid.du),
                    np.ascontiguousarray(L.sigt), self.siga, self.sigc8, len(L.ga), self.gsig,
                    np.ascontiguousarray(L.ga), self.chicdf)
        self.ring_area = np.pi * np.diff(np.concatenate([[0], self.rt]) ** 2)
        self.mix = (0.6, 0.2, 0.2)

    def analog(self, n, seed=1):
        s = np.zeros(NT + 1); q = np.zeros(NT + 1)
        t = time.perf_counter()
        MC.analog_run(n, seed, s, q)
        dt = (time.perf_counter() - t) / n
        mean = s / n
        var = q / n - mean ** 2                       # per history
        return dict(mean=mean, var=var, t=dt, n=n)

    def field_capture(self, field, nr=3, nph=4, npol=16, naz=48):
        """<Sigma_c8 1_ring, psi~> per ring, by line quadrature (deterministic)."""
        L = self.L
        L._bind(L.field_table([field]))
        a, b, c, wd = L.local_dirs(npol, naz)
        out = np.zeros(NT)
        X, Y, W, RG = [], [], [], []
        edges = np.concatenate([[0], self.rt])
        gx, gw = np.polynomial.legendre.leggauss(nr)
        for t in range(NT):
            a2, b2 = edges[t] ** 2, edges[t + 1] ** 2
            for xi, wi in zip(gx, gw):
                r = np.sqrt(0.5 * (a2 + b2) + 0.5 * (b2 - a2) * xi)
                for j in range(nph):
                    ph = (j + 0.5) / nph * np.pi / 4
                    X.append(r * np.cos(ph)); Y.append(r * np.sin(ph)); W.append(0.5 * wi * self.ring_area[t] / nph); RG.append(t)
        X, Y, W, RG = map(np.array, (X, Y, W, RG))
        r = np.hypot(X, Y); erx, ery = X / r, Y / r
        nd = len(a)
        om = np.stack([a[None] * erx[:, None] - b[None] * ery[:, None], a[None] * ery[:, None] + b[None] * erx[:, None],
                       np.broadcast_to(c[None], (len(X), nd))], -1).reshape(-1, 3)
        xs, ys = np.repeat(X, nd), np.repeat(Y, nd)
        for e in range(L.grid.n):
            if self.sigc8[e] <= 0:
                continue
            v = L.trace(xs, ys, om, np.full(len(xs), e, np.int32))[:, 0].reshape(len(X), nd)
            phi = v @ wd
            out += self.sigc8[e] * np.bincount(RG, weights=W * phi, minlength=NT)
        return out

    def proposal(self, field, ctrl, imp, n_pilot=40000, block=4, seed=91):
        """(shell, bin) table: pilot mean |r^| times importance, 80%, plus 20% |r^| alone."""
        L = self.L
        ne, ns = L.grid.n, L.NS
        q0 = np.abs(field['qs'][:, :, 0]) * L.area[:, None] + 1e-30
        P0 = (q0 / q0.sum()).ravel()
        st = self.states_from_table(P0, n_pilot, seed)
        R = L.residuals([field], st, 16, ctrl, seed=seed + 1)
        rr = np.abs(R['ctrl'][:, 0])
        acc = np.zeros(ns * ne); cnt = np.zeros(ns * ne)
        np.add.at(acc, st['cell'], rr); np.add.at(cnt, st['cell'], 1)
        acc = acc.reshape(ns, ne); cnt = cnt.reshape(ns, ne)
        nb = (ne + block - 1) // block
        A = np.add.reduceat(acc, np.arange(0, ne, block), axis=1); C = np.add.reduceat(cnt, np.arange(0, ne, block), axis=1)
        mean_r = np.repeat(np.where(C > 0, A / np.maximum(C, 1), 0), block, axis=1)[:, :ne]
        dens = mean_r * L.area[:, None]                # |r| integrated over the shell (per sr, per bin), up to 4 pi
        dens = dens + 1e-6 * dens.max()
        p1 = dens * imp; p1 /= p1.sum()
        p2 = dens / dens.sum()
        p3 = q0 * imp; p3 /= p3.sum()                  # defensive: the field's emission times importance
        return (self.mix[0] * p1 + self.mix[1] * p2 + self.mix[2] * p3).ravel()

    def states_from_table(self, P, n, seed):
        L = self.L
        rng = np.random.default_rng(seed)
        ns, ne = L.NS, L.grid.n
        cell = rng.choice(ns * ne, n, p=P)
        s, e = cell // ne, cell % ne
        h = L.P / 2
        x = np.zeros(n); y = np.zeros(n)
        todo = np.arange(n)
        while len(todo):
            ss = s[todo]
            r0 = L.rin[ss]; r1 = np.minimum(L.rs[ss], h * np.sqrt(2))
            r = np.sqrt(r0 ** 2 + (r1 ** 2 - r0 ** 2) * rng.random(len(todo)))
            ph = rng.random(len(todo)) * np.pi / 4
            px, py = r * np.cos(ph), r * np.sin(ph)
            ok = px <= h
            x[todo[ok]], y[todo[ok]] = px[ok], py[ok]
            todo = todo[~ok]
        mu = 2 * rng.random(n) - 1; az = 2 * np.pi * rng.random(n); sn = np.sqrt(1 - mu * mu)
        om = np.stack([sn * np.cos(az), sn * np.sin(az), mu], -1)
        dens = P[cell] / (L.area[s] * 4 * np.pi)       # probability density per unit area, sr and bin
        return dict(x=x, y=y, om=om, e=e.astype(np.int32), cell=cell, dens=dens, fuel=np.hypot(x, y) < L.RF)

    def corrections(self, st, seed):
        n = len(st['x'])
        out = np.zeros((n, NT))
        t = time.perf_counter()
        MC.correction_run(n, np.ascontiguousarray(st['x']), np.ascontiguousarray(st['y']), np.ascontiguousarray(st['om']),
                          np.ascontiguousarray(st['e'], np.int32), seed, out)
        return out, (time.perf_counter() - t) / n
