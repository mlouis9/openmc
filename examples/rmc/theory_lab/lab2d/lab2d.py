"""lab2d: the add-back residual of candidate base fields on the 2D g30 pincell (production geometry).

Physics (the rmc_lab v2 model, now in the real pin geometry): fine lethargy bins with bin-mean cross
sections (SLBW U-238 at 900 K, U-235, O-16, graphite), stationary-target elastic scattering with the exact
energy-angle correlation at every energy down to the 1e-5 eV cutoff, a fixed flat fission source in the
fuel with the Watt spectrum. Geometry: square cell of pitch 3.0 cm, fuel radius 0.4096 cm, reflective
(unfolded periodic lattice), z-invariant, 3D directions.

A field is an emission table per radial shell, bin and CYL harmonic (lab2d.c). Its residual at a state
z = (x, Om, e) is r(z) = (K psi~)(z) - q~_s(z), psi~ the backward-line transport of the field's own
emission and K the CE scattering kernel; the add-back's injected weight is the integral of |r|.

Fields:
  march(L)   the collision-consistent shell field: by one sweep down in energy, the shell flux moments
             psi_s (harmonics up to degree L) are the area-averaged moments of the lines' flux of the field
             itself, and its emission is defined as q~_s = K psi_s (exact kernel moments), so that
             r = K(psi~ - psi_s). psi_s is also a control with an exact mean for the residual estimator.
  lowmg(G)   production-like: the isotropic emission of march(0) collapsed to coarse groups per shell and
             spread over each group by the material's lift (the material-averaged fine shape); optionally the
             first moment per shell and group with the same lift (production's current-carrying field).
"""
import ctypes
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
from rmc_lab.angular import Grid2, nuclides2, watt_chi2, CASMO8, mu_lab_of_mu_cm   # noqa: E402

LIB = ctypes.CDLL(os.path.join(HERE, 'liblab2d.so'))
dp = np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS')
ip = np.ctypeslib.ndpointer(dtype=np.int32, flags='C_CONTIGUOUS')
LIB.setup.argtypes = [ctypes.c_double, ctypes.c_int, dp, ip, ctypes.c_int, dp, ctypes.c_int, ctypes.c_int, dp,
                      ctypes.c_double, ctypes.c_double]
LIB.setup_kernel.argtypes = [ctypes.c_int, dp, dp, dp, dp, ctypes.c_void_p, ctypes.c_int]
LIB.trace_batch.argtypes = [ctypes.c_int, dp, dp, dp, ip, dp]
if hasattr(LIB, 'set_strat'):
    LIB.set_strat.argtypes = [ctypes.c_int]
LIB.eval_states.argtypes = [ctypes.c_int, dp, dp, dp, ip, ctypes.c_int, ctypes.c_uint64, dp, dp, dp, dp]

LDEG = np.array([0, 1, 2, 2, 3, 3, 4, 4, 4])
NK_OF_L = {0: 1, 1: 2, 2: 4, 3: 6, 4: 9}
YC = np.array([0.28209479177387814, 0.4886025119029199, 0.31539156525252005, 0.5462742152960396,
               0.4570457994644658, 0.5900435899266435, 0.10578554691520431, 0.47308734787878004,
               0.6258357354491761])
PROD_GE = [1e-5, 0.058, 0.625, 4.0, 5530.0, 821000.0, 2e7]
PROD_LAB = ['th', 'ep1', 'ep2', 'epi', 'mid', 'fast']


def harm(a, b, c, nk=9):
    out = [np.full_like(a, YC[0]), YC[1] * a, YC[2] * (3 * c * c - 1), YC[3] * (a * a - b * b),
           YC[4] * a * (5 * c * c - 1), YC[5] * a * (a * a - 3 * b * b), YC[6] * (35 * c ** 4 - 30 * c * c + 3),
           YC[7] * (a * a - b * b) * (7 * c * c - 1), YC[8] * (a ** 4 - 6 * a * a * b * b + b ** 4)]
    return np.stack(out[:nk], -1)


def disk_square_area(R, h):
    if R <= h:
        return np.pi * R * R
    if R >= h * np.sqrt(2):
        return 4 * h * h
    return np.pi * R * R - 4 * (R * R * np.arccos(h / R) - h * np.sqrt(R * R - h * h))


def kernel_moments(grid, A, lmax=4, nsub=16, nq=8):
    """T[e', w, l] = (1/du_e') int_{u' in e'} int_{u in e'+w} p(u - u') P_l(mu0(u - u')) du du'."""
    alpha = ((A - 1) / (A + 1)) ** 2
    eps = -np.log(alpha)
    ue, n = grid.u_edges, grid.n
    W = min(int(np.ceil(eps / grid.du.min())) + 2, n)
    T = np.zeros((n, W, lmax + 1))
    gx, gw = np.polynomial.legendre.leggauss(nq)
    for i in range(nsub):
        up = ue[:-1] + (i + 0.5) / nsub * grid.du                   # (n,)
        for w in range(W):
            e = np.arange(n) + w
            ok = e < n
            eo = np.minimum(e, n - 1)
            a = np.maximum(ue[eo], up)
            b = np.minimum(ue[eo + 1], up + eps)
            L = np.where(ok & (b > a), b - a, 0.0)
            uq = 0.5 * (a + b)[:, None] + 0.5 * L[:, None] * gx[None, :]
            d = uq - up[:, None]
            p = np.exp(-d) / (1 - alpha)
            ratio = np.exp(-d)
            muc = np.clip((2 * ratio - 1 - alpha) / (1 - alpha), -1, 1)
            mu0 = mu_lab_of_mu_cm(muc, A)
            Pl = np.polynomial.legendre.legvander(mu0, lmax)       # (n, nq, l)
            T[:, w, :] += (0.5 * L[:, None] * np.einsum('q,nq,nql->nl', gw, p, Pl)) / nsub
    return T


class Lab2D:
    def __init__(self, pitch=3.0, rf=0.4096, nfs=8, nms=16, grid=None, enrich=0.03, T_fuel=900.0, rim=0.03,
                 taumax=14.0, segmax=0.4, moderator='graphite', pu240=0.0):
        self.grid = g = grid or Grid2(segments=((1e5, 0.05), (300.0, 0.02), (0.625, 0.01), (1e-5, 0.05)))
        self.P, self.RF = pitch, rf
        h = pitch / 2
        # shells: fuel radii with a refined rim (equal-volume inner, geometric toward the surface); moderator
        # radii geometric from the fuel surface to the corner
        wf = np.geomspace(1.0, rim, nfs)                              # widths, coarse at the centre
        rfe = np.cumsum(wf / wf.sum()) * rf
        rme = rf + (h * np.sqrt(2) - rf) * (np.geomspace(1, 12, nms).cumsum() / np.geomspace(1, 12, nms).sum())
        self.rs = np.concatenate([rfe, rme])
        self.rs[-1] = h * np.sqrt(2) + 1e-9
        self.NS = len(self.rs)
        self.mat = np.array([0] * nfs + [1] * nms, dtype=np.int32)
        rin = np.concatenate([[0], self.rs[:-1]])
        self.area = np.array([disk_square_area(min(self.rs[s], h * np.sqrt(2)), h) - disk_square_area(rin[s], h)
                              for s in range(self.NS)])
        self.rin = rin
        # materials (as rmc_lab.angular.AngularSlab, g30)
        nuc = nuclides2(g, T_fuel)
        NA = 0.6022
        n_u = 10.4 * NA / (238.0 * (1 - enrich) + 235.0 * enrich + 32.0)
        N = {'fuel': {'U235': n_u * enrich, 'U238': n_u * (1 - enrich), 'O16': 2 * n_u},
             'mod': {'C12': 1.70 * NA / 12.011} if moderator == 'graphite' else {'Na23': 0.85 * NA / 22.99}}
        if pu240 > 0:
            N['fuel']['Pu240_trace'] = pu240 * n_u
        self.N, self.nuc = N, nuc
        ne = g.n
        sigt = np.zeros((2, ne))
        for m, mat in enumerate(('fuel', 'mod')):
            for k, d in N[mat].items():
                sigt[m] += d * (nuc[k][1] + nuc[k][2] + nuc[k][3])
        self.sigt = sigt
        self.sigc8 = N['fuel']['U238'] * nuc['U238'][2]
        self.nusigf = N['fuel']['U235'] * nuc['U235'][3] * nuc['U235'][4] + N['fuel']['U238'] * nuc['U238'][3] * nuc['U238'][4]
        groups = [('heavy', 238.0, [('fuel', 'U238'), ('fuel', 'U235')]), ('O16', 15.86, [('fuel', 'O16')]),
                  ('C12', 11.9, [('mod', 'C12')]) if moderator == 'graphite' else ('Na23', 22.8, [('mod', 'Na23')])]
        self.groups = groups
        self.gsigs = np.zeros((len(groups), self.NS, ne))
        for gi, (_, A, mem) in enumerate(groups):
            for mat, k in mem:
                m = 0 if mat == 'fuel' else 1
                self.gsigs[gi, self.mat == m, :] += N[mat][k] * nuc[k][1][None, :]
        self.ga = np.array([A for _, A, _ in groups])
        t0 = time.time()
        self.T = [kernel_moments(g, A) for _, A, _ in groups]
        self.chi = watt_chi2(g)
        self.Afuel = self.area[self.mat == 0].sum()
        self.Acell = pitch * pitch
        self.taumax, self.segmax = taumax, segmax
        self._ctrl = None
        print(f'lab2d: {self.NS} shells, {ne} bins, kernels {time.time() - t0:.1f} s', flush=True)

    # ------------------------------------------------------------------ C bindings
    def _bind(self, Qtab):
        Qtab = np.ascontiguousarray(Qtab, dtype=np.float64)
        self._Q = Qtab
        nf, ns, ne, nk = Qtab.shape
        LIB.setup(self.P, ns, self.rs, self.mat, ne, np.ascontiguousarray(self.sigt), nf, nk, Qtab,
                  self.taumax, self.segmax)

    def trace(self, x, y, om, e):
        n = len(x)
        out = np.zeros((n, self._Q.shape[0]))
        LIB.trace_batch(n, np.ascontiguousarray(x, float), np.ascontiguousarray(y, float),
                        np.ascontiguousarray(om, float), np.ascontiguousarray(e, np.int32), out)
        return out

    # ------------------------------------------------------------------ quadratures
    def shell_points(self, nr=2, nph=3):
        """Area quadrature of each shell restricted to the 1/8 sector: (x, y, weight, shell)."""
        h = self.P / 2
        X, Y, Wt, S = [], [], [], []
        for s in range(self.NS):
            a2, b2 = self.rin[s] ** 2, min(self.rs[s], h * np.sqrt(2)) ** 2
            gx, gw = np.polynomial.legendre.leggauss(nr)
            for xi, wi in zip(gx, gw):
                r = np.sqrt(0.5 * (a2 + b2) + 0.5 * (b2 - a2) * xi)
                lo = np.arccos(min(1.0, h / r)) if r > h else 0.0
                hi = np.pi / 4
                if hi <= lo:
                    continue
                for j in range(nph):
                    ph = lo + (j + 0.5) / nph * (hi - lo)
                    X.append(r * np.cos(ph)); Y.append(r * np.sin(ph))
                    Wt.append(0.25 * (b2 - a2) * wi * (hi - lo) / nph)
                    S.append(s)
        W = np.array(Wt)
        S = np.array(S)
        for s in range(self.NS):                                      # normalize to the 1/8 shell area
            m = S == s
            W[m] *= (self.area[s] / 8) / W[m].sum()
        return np.array(X), np.array(Y), W, S

    @staticmethod
    def local_dirs(npol=8, naz=16):
        """Local-frame directions (a, b, c) with c > 0 (z symmetry), weights summing to 4 pi."""
        cx, cw = np.polynomial.legendre.leggauss(npol)
        keep = cx > 0
        cx, cw = cx[keep], 2 * cw[keep]
        ph = (np.arange(naz) + 0.5) / naz * 2 * np.pi
        c = np.repeat(cx, naz)
        w = np.repeat(cw, naz) * (2 * np.pi / naz)
        s = np.sqrt(1 - c * c)
        a = s * np.tile(np.cos(ph), len(cx))
        b = s * np.tile(np.sin(ph), len(cx))
        return a, b, c, w

    # ------------------------------------------------------------------ the collision-consistent march
    def march(self, L, nr=2, nph=2, npol=6, naz=12, iters=6, tol=2e-4, verbose=True):
        nk = NK_OF_L[L]
        ns, ne = self.NS, self.grid.n
        X, Y, Wp, Sp = self.shell_points(nr, nph)
        a, b, c, wd = self.local_dirs(npol, naz)
        npnt, nd = len(X), len(a)
        # global directions at each point: Om = a er + b et + c ez
        r = np.hypot(X, Y)
        erx, ery = X / r, Y / r
        om = np.stack([a[None] * erx[:, None] - b[None] * ery[:, None],
                       a[None] * ery[:, None] + b[None] * erx[:, None],
                       np.broadcast_to(c[None], (npnt, nd))], -1).reshape(-1, 3)
        xs = np.repeat(X, nd)
        ys = np.repeat(Y, nd)
        Yk = harm(a, b, c, nk)                                        # (nd, nk)
        proj = (wd[:, None] * Yk)                                    # moment weights
        Wsh = np.zeros((ns, npnt))
        Wsh[Sp, np.arange(npnt)] = Wp / (self.area[Sp] / 8)          # area-average per shell
        Qtab = np.zeros((1, ns, ne, nk))
        psi = np.zeros((ns, ne, nk))
        acc = np.zeros((ns, ne, nk))
        qf = np.zeros((ns, ne))
        qf[self.mat == 0, :] = self.chi[None, :] / self.Afuel / np.sqrt(4 * np.pi)
        acc[:, :, 0] += qf
        self._bind(Qtab)
        lk = LDEG[:nk]
        t0 = time.time()
        nit = 0
        for e in range(ne):
            self_l = sum(self.gsigs[g][:, e, None] * self.T[g][e][0][lk][None, :] for g in range(len(self.T)))  # (ns, nk)
            pe = psi[:, e - 1, :] * (self.grid.du[e] / self.grid.du[e - 1]) if e > 0 else np.zeros((ns, nk))
            for it in range(iters):
                q = acc[:, e, :] + self_l * pe
                Qtab[0, :, e, :] = q
                vals = self.trace(xs, ys, om, np.full(len(xs), e, np.int32))[:, 0].reshape(npnt, nd)
                mom = vals @ proj                                     # (npnt, nk)
                new = Wsh @ mom                                       # (ns, nk)
                nit += 1
                d = np.abs(new - pe).max() / max(np.abs(new).max(), 1e-300)
                pe = new
                if d < tol:
                    break
            psi[:, e, :] = pe
            # emit to this and lower bins: q_k(e+w) += sum_g Sig_s,g(e) T_g[e, w, l_k] psi_k(e)
            for g in range(len(self.T)):
                Tg = self.T[g]
                W = Tg.shape[1]
                hi = min(e + W, ne)
                contrib = self.gsigs[g][:, e, None, None] * Tg[e][:hi - e][:, lk][None, :, :] * pe[:, None, :]
                acc[:, e + 1:hi, :] += contrib[:, 1:, :]
            if verbose and (e % 200 == 0 or e == ne - 1):
                print(f'  march L={L}: bin {e}/{ne} E={self.grid.E[e]:.3g} eV, {nit} sweeps, {time.time() - t0:.0f} s', flush=True)
        # the field: emission = fission + K psi_s (scattering of the stored flux, self-scatter included)
        qs = self.emission(psi)
        return dict(L=L, psi=psi, qs=qs, qf=qf, nk=nk)

    def emission(self, psi):
        """Scattering emission K psi of shell flux moments psi (ns, ne, nk), exact kernel moments."""
        ns, ne, nk = psi.shape
        lk = LDEG[:nk]
        out = np.zeros_like(psi)
        for g in range(len(self.T)):
            Tg = self.T[g]
            W = Tg.shape[1]
            for w in range(W):
                src = self.gsigs[g][:, :ne - w, None] * Tg[None, :ne - w, w, :][..., lk] * psi[:, :ne - w, :]
                out[:, w:, :] += src
        return out

    # ------------------------------------------------------------------ production-like low order
    def lowmg(self, base, edges=CASMO8, p1=None):
        """Isotropic emission of base['qs'] per shell collapsed to the groups of `edges` and spread by the
        material lift; with p1 (a march with L >= 1) also its first moment per shell and group, same lift."""
        gi = self.grid.group_index(edges)
        q0 = base['qs'][:, :, 0]
        ns, ne = q0.shape
        out = np.zeros((ns, ne, 2 if p1 is not None else 1))
        for m in (0, 1):
            sh = self.mat == m
            lift = (q0[sh] * self.area[sh, None]).sum(0)
            for G in np.unique(gi):
                sel = gi == G
                lg = lift[sel] / max(lift[sel].sum(), 1e-300)
                out[np.ix_(sh, sel, [0])] = (q0[np.ix_(sh, sel)].sum(1)[:, None] * lg[None, :])[..., None]
                if p1 is not None:
                    q1 = p1['qs'][:, :, 1]
                    out[np.ix_(sh, sel, [1])] = (q1[np.ix_(sh, sel)].sum(1)[:, None] * lg[None, :])[..., None]
        return dict(L=1 if p1 is not None else 0, qs=out, qf=base['qf'], nk=out.shape[2], psi=None)

    # ------------------------------------------------------------------ residual evaluation
    def field_table(self, fields):
        nk = max(f['nk'] for f in fields)
        ns, ne = self.NS, self.grid.n
        Qt = np.zeros((len(fields), ns, ne, nk))
        for i, f in enumerate(fields):
            Qt[i, :, :, :f['nk']] = f['qs']
            Qt[i, :, :, 0] += f['qf']
        return Qt

    def sample_states(self, n, seed=1, p_e=None):
        rng = np.random.default_rng(seed)
        h = self.P / 2
        # uniform in the 1/8 sector triangle 0 <= y <= x <= h, with half the states in the fuel (weights fix it)
        nf = n // 2
        rf = self.RF * np.sqrt(rng.random(nf)); phf = rng.random(nf) * np.pi / 4
        xf, yf = rf * np.cos(phf), rf * np.sin(phf)
        xm, ym = [], []
        while len(xm) < n - nf:
            u = rng.random((4 * n, 2)) * h
            x, y = np.maximum(u[:, 0], u[:, 1]), np.minimum(u[:, 0], u[:, 1])
            ok = np.hypot(x, y) >= self.RF
            xm.extend(x[ok]); ym.extend(y[ok])
        xm, ym = np.array(xm[:n - nf]), np.array(ym[:n - nf])
        x = np.concatenate([xf, xm]); y = np.concatenate([yf, ym])
        # area weight: fuel states represent A_fuel, moderator states A_mod (per state)
        Am = self.Acell - self.Afuel
        wx = np.concatenate([np.full(nf, self.Afuel / nf), np.full(n - nf, Am / (n - nf))])
        mu = 2 * rng.random(n) - 1
        ph = 2 * np.pi * rng.random(n)
        s = np.sqrt(1 - mu * mu)
        om = np.stack([s * np.cos(ph), s * np.sin(ph), mu], -1)
        ne = self.grid.n
        if p_e is None:
            p_e = np.ones(ne) / ne
        e = rng.choice(ne, n, p=p_e).astype(np.int32)
        w = wx * 4 * np.pi / p_e[e]
        return dict(x=x, y=y, om=om, e=e, w=w, fuel=np.hypot(x, y) < self.RF)

    def local_value(self, tab, st):
        """Evaluate a (ns, ne, nk) harmonic table at the states' (x, Om, e)."""
        x, y, om, e = st['x'], st['y'], st['om'], st['e']
        r = np.hypot(x, y)
        s = np.searchsorted(self.rs, r)
        erx, ery = x / r, y / r
        a = om[:, 0] * erx + om[:, 1] * ery
        b = -om[:, 0] * ery + om[:, 1] * erx
        nk = tab.shape[2]
        Yk = harm(a, b, om[:, 2], nk)
        return (tab[s, e, :] * Yk).sum(-1)

    def residuals(self, fields, st, M, ctrl, seed=7):
        """Per state and field: plain and controlled residual estimates (M kernel samples each)."""
        Qt = self.field_table(fields)
        self._bind(Qt)
        psis = np.ascontiguousarray(ctrl['psi'], float)
        self._ctrl = psis
        LIB.setup_kernel(len(self.ga), self.ga, np.ascontiguousarray(self.gsigs), np.ascontiguousarray(self.grid.du),
                         np.ascontiguousarray(self.grid.u_edges), psis.ctypes.data, psis.shape[2])
        n, nf = len(st['x']), len(fields)
        outs = [np.zeros((n, nf)) for _ in range(4)]
        LIB.eval_states(n, np.ascontiguousarray(st['x']), np.ascontiguousarray(st['y']), np.ascontiguousarray(st['om']),
                        np.ascontiguousarray(st['e'], np.int32), M, seed, *outs)
        pl, pc, sqp, sqc = outs
        Kps = self.local_value(self.emission(psis), st)
        qs = np.stack([self.local_value(f['qs'], st) for f in fields], -1)
        r_plain = pl - qs
        r_ctrl = pc + Kps[:, None] - qs
        var_plain = np.maximum(sqp - pl ** 2, 0)
        var_ctrl = np.maximum(sqc - pc ** 2, 0)
        return dict(plain=r_plain, ctrl=r_ctrl, var_plain=var_plain, var_ctrl=var_ctrl)


def _march_setup(self, L, nr, nph, npol, naz):
    nk = NK_OF_L[L]
    X, Y, Wp, Sp = self.shell_points(nr, nph)
    a, b, c, wd = self.local_dirs(npol, naz)
    npnt, nd = len(X), len(a)
    r = np.hypot(X, Y)
    erx, ery = X / r, Y / r
    om = np.stack([a[None] * erx[:, None] - b[None] * ery[:, None],
                   a[None] * ery[:, None] + b[None] * erx[:, None],
                   np.broadcast_to(c[None], (npnt, nd))], -1).reshape(-1, 3)
    Wsh = np.zeros((self.NS, npnt))
    Wsh[Sp, np.arange(npnt)] = Wp / (self.area[Sp] / 8)
    return dict(nk=nk, xs=np.repeat(X, nd), ys=np.repeat(Y, nd), om=om, proj=wd[:, None] * harm(a, b, c, nk),
                Wsh=Wsh, npnt=npnt, nd=nd)


def march_blocks(self, L, fbin, shape, nr=2, nph=3, npol=12, naz=24, iters=8, tol=2e-4, verbose=False):
    """Collision-consistent field on a coarser energy grid: within field bin B the stored flux moments are
    Psi(s, B, k) spread over the truth bins e of B by shape(s, e) / sum_B shape (same shape for every k).
    The emission is K of that represented flux (exact kernel on the truth grid); Psi is the sum over the
    block of the lines' flux moments of the field itself (block Jacobi iteration)."""
    S = _march_setup(self, L, nr, nph, npol, naz)
    nk = S['nk']
    ns, ne = self.NS, self.grid.n
    lk = LDEG[:nk]
    Qtab = np.zeros((1, ns, ne, nk))
    self._bind(Qtab)
    acc = np.zeros((ns, ne, nk))
    qf = np.zeros((ns, ne))
    qf[self.mat == 0, :] = self.chi[None, :] / self.Afuel / np.sqrt(4 * np.pi)
    acc[:, :, 0] += qf
    psi_rep = np.zeros((ns, ne, nk))
    blocks = [np.nonzero(fbin == B)[0] for B in np.unique(fbin)]
    nsw = 0
    t0 = time.time()
    for bi, eb in enumerate(blocks):
        sh = shape[:, eb] / shape[:, eb].sum(1, keepdims=True)              # (ns, nb)
        if bi > 0:
            prev = blocks[bi - 1]
            Psi = psi_rep[:, prev, :].sum(1) * (self.grid.du[eb].sum() / self.grid.du[prev].sum())
        else:
            Psi = np.zeros((ns, nk))
        for it in range(iters):
            rep = sh[:, :, None] * Psi[:, None, :]                          # (ns, nb, nk)
            selfem = np.zeros((ns, len(eb), nk))
            for g in range(len(self.T)):
                Tg = self.T[g]
                for i, e in enumerate(eb):
                    for j in range(i, len(eb)):
                        w = eb[j] - e
                        if w < Tg.shape[1]:
                            selfem[:, j, :] += self.gsigs[g][:, e, None] * Tg[e][w][lk][None, :] * rep[:, i, :]
            new = np.zeros((ns, nk))
            for i, e in enumerate(eb):
                Qtab[0, :, e, :] = acc[:, e, :] + selfem[:, i, :]
                vals = self.trace(S['xs'], S['ys'], S['om'], np.full(len(S['xs']), e, np.int32))[:, 0].reshape(S['npnt'], S['nd'])
                new += S['Wsh'] @ (vals @ S['proj'])
                nsw += 1
            d = np.abs(new - Psi).max() / max(np.abs(new).max(), 1e-300)
            Psi = new
            if d < tol:
                break
        rep = sh[:, :, None] * Psi[:, None, :]
        psi_rep[:, eb, :] = rep
        # emission from this block to bins below it
        last = eb[-1]
        for g in range(len(self.T)):
            Tg = self.T[g]
            W = Tg.shape[1]
            for i, e in enumerate(eb):
                hi = min(e + W, ne)
                if hi <= last + 1:
                    continue
                lo = last + 1
                contrib = self.gsigs[g][:, e, None, None] * Tg[e][lo - e:hi - e][:, lk][None, :, :] * rep[:, i, None, :]
                acc[:, lo:hi, :] += contrib
        if verbose and bi % 100 == 0:
            print(f'  block {bi}/{len(blocks)} {nsw} sweeps {time.time() - t0:.0f} s', flush=True)
    qs = self.emission(psi_rep)
    return dict(L=L, psi=psi_rep, qs=qs, qf=qf, nk=nk, sweeps=nsw)


Lab2D.march_blocks = march_blocks


def adjoint_march(self, response, nr=2, nph=2, npol=6, naz=12, iters=8, tol=2e-4):
    """Isotropic (L=0) importance of a neutron at (x, Om, e) for a collision response with macroscopic
    cross section response[ns, ne] (per collision site): one sweep up in energy, the flights traced along
    +Om (the tracer called with -Om), scattering importance from the shell- and angle-averaged importance at
    lower energies. Returns imp[ns, ne], the shell- and angle-averaged importance."""
    S = _march_setup(self, 0, nr, nph, npol, naz)
    ns, ne = self.NS, self.grid.n
    Qtab = np.zeros((1, ns, ne, 1))
    self._bind(Qtab)
    imp = np.zeros((ns, ne))
    om_rev = -S['om']
    wavg = S['proj'][:, 0] / l2_YC0 / (4 * np.pi)                       # direction weights / 4 pi
    for e in range(ne - 1, -1, -1):
        base = response[:, e].copy()
        down = np.zeros(ns)
        for g in range(len(self.T)):
            Tg = self.T[g]
            W = Tg.shape[1]
            hi = min(e + W, ne)
            down += self.gsigs[g][:, e] * (Tg[e][1:hi - e, 0][None, :] * imp[:, e + 1:hi]).sum(1)
        selfT = sum(self.gsigs[g][:, e] * self.T[g][e][0][0] for g in range(len(self.T)))
        cur = imp[:, e + 1].copy() if e + 1 < ne else np.zeros(ns)
        for it in range(iters):
            q = base + down + selfT * cur
            Qtab[0, :, e, 0] = q / l2_YC0
            vals = self.trace(S['xs'], S['ys'], om_rev, np.full(len(S['xs']), e, np.int32))[:, 0].reshape(S['npnt'], S['nd'])
            new = S['Wsh'] @ (vals @ wavg)
            d = np.abs(new - cur).max() / max(np.abs(new).max(), 1e-300)
            cur = new
            if d < tol:
                break
        imp[:, e] = cur
    return imp


l2_YC0 = YC[0]
Lab2D.adjoint_march = adjoint_march
