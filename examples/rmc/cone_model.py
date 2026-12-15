"""Analytic in-fuel model of the low-order scattering emission (laboratory).

Inside the fuel cylinder the low-order angular flux is modelled as the
transport of the fuel's flat isotropic emission q(E) / 4 pi plus an isotropic
inflow psi_b(E) from the moderator,
    psi_m(x, W, E) = psi_b exp(-S l) + q (1 - exp(-S l)) / S,
l the backward chord from x to the fuel surface along -W and S the fuel's CE
total cross section. The model emission at an outgoing state (x, u, E') is
the elastic collision of psi_m (U-238, U-235, O-16, isotropic CM, stationary
targets), an integral over the incident energies of the kinematic window and
the azimuth of the cone W.u = mu_L(E, E'):
    K psi_m(x, u, E') = sum_n int dE N_n s_n(E) / ((1 - a_n) E) <psi_m(W, E)>_phi.
The control's correction is C = lam [K psi_m - A(E')], with A the fuel average
of K psi_m over positions and directions at E', so that C has no fuel-average
part, and C = 0 outside the fuel and outside [E_lo, E_hi].
"""
import os
import h5py
import numpy as np
import openmc.data

R_FUEL = 0.4096
NUC = {'U238': 0.02246308438167699, 'U235': 0.0007281410195595094, 'O16': 0.04638455131735888}


class ConeModel:
    def __init__(self, field_dir, xs_xml=os.environ.get('OPENMC_CROSS_SECTIONS', '/home/claude/xs_noinel/cross_sections.xml'), nE=(800, 120, 120),
                 nphi=12, E_lo=1.0, E_hi=1.0e5, lam=1.0, n_avg=16, seed=7):
        lib = openmc.data.DataLibrary.from_xml(xs_xml)
        self.xs = {}
        for n in NUC:
            d = openmc.data.IncidentNeutron.from_hdf5(lib.get_by_material(n)['path'])
            el = d.reactions[2].xs['294K']
            ab = [r.xs['294K'] for mt, r in d.reactions.items() if 18 <= mt < 200]
            self.xs[n] = (el, ab, d.atomic_weight_ratio)
        with h5py.File(field_dir + '/rmc_field.h5') as f:
            ge = f['group_edges'][()]
            G = ge.size - 1
            Qs = f['regions/Q_s'][()].reshape(-1, G)
            phi = f['regions/phi'][()].reshape(-1, G)
            mat = f['regions/material_id'][()]
            vol = f['regions/volume_rr'][()]
        with h5py.File(field_dir + '/rmc_lifts.h5') as f:
            fe = f['fine_edges'][()]
            rows = f['region_rows'][()]
            nf = fe.size - 1
            hs = f['h_s'][()].reshape(-1, nf)
            hp = f['h_phi'][()].reshape(-1, nf)
        gidx = np.clip(np.searchsorted(ge, np.sqrt(fe[1:] * np.maximum(fe[:-1], 1e-6)), side='right') - 1, 0, G - 1)
        fu, md = mat == 1, mat != 1
        wf = vol[fu] / vol[fu].sum()
        wm = vol[md] / vol[md].sum()
        # fuel-average emission and moderator-average flux on the fine bins (per sr)
        self.qf = (wf[:, None] * Qs[fu][:, gidx] * hs[rows[fu]]).sum(0) / (4 * np.pi)
        self.pb = (wm[:, None] * phi[md][:, gidx] * hp[rows[md]]).sum(0) / (4 * np.pi)
        self.fe, self.nf = fe, nf
        self.nE, self.nphi = nE, nphi
        self.E_lo, self.E_hi, self.lam, self.n_avg = E_lo, E_hi, lam, n_avg
        self.rng = np.random.default_rng(seed)

    def fine(self, a, E):
        b = np.clip(np.searchsorted(self.fe, E, side='right') - 1, 0, self.nf - 1)
        return a[b]

    def sig_t(self, E):
        st = np.zeros_like(E)
        for n, (el, ab, A) in self.xs.items():
            st += NUC[n] * (el(E) + sum(a(E) for a in ab))
        return st

    @staticmethod
    def chord(x, W):
        bx, by = -W[..., 0], -W[..., 1]
        a = np.maximum(bx ** 2 + by ** 2, 1e-14)
        b = x[..., 0] * bx + x[..., 1] * by
        c = x[..., 0] ** 2 + x[..., 1] ** 2 - R_FUEL ** 2
        return (-b + np.sqrt(np.maximum(b * b - a * c, 0.0))) / a

    def kpsi(self, x, u, Ep, chunk=1500):
        """K psi_m at points x [m,3] (in the fuel), directions u [m,3], energies Ep [m]."""
        if len(Ep) > chunk:
            return np.concatenate([self.kpsi(x[i:i + chunk], u[i:i + chunk], Ep[i:i + chunk], chunk)
                                   for i in range(0, len(Ep), chunk)])
        m = len(Ep)
        out = np.zeros(m)
        t1 = np.cross(u, np.where(np.abs(u[:, 2:3]) < 0.9, np.array([0, 0, 1.0]), np.array([1.0, 0, 0])))
        t1 /= np.linalg.norm(t1, axis=1, keepdims=True)
        t2 = np.cross(u, t1)
        ph = (np.arange(self.nphi) + self.rng.random()) * 2 * np.pi / self.nphi
        for (n, (el, ab, A)), nE in zip(self.xs.items(), self.nE):
            al = ((A - 1) / (A + 1)) ** 2
            g = np.linspace(0, -np.log(al), nE + 1)
            Ei = Ep[:, None] * np.exp(g)[None, :]
            Ec = np.sqrt(Ei[:, 1:] * Ei[:, :-1])
            dE = np.diff(Ei, axis=1)
            flat = Ec.ravel()
            St = self.sig_t(flat).reshape(Ec.shape)
            Ss = NUC[n] * el(flat).reshape(Ec.shape)
            mucm = np.clip((2 * Ep[:, None] / Ec - 1 - al) / (1 - al), -1, 1)
            muL = (1 + A * mucm) / np.sqrt(A * A + 1 + 2 * A * mucm)
            sL = np.sqrt(np.maximum(1 - muL ** 2, 0))
            q = self.fine(self.qf, flat).reshape(Ec.shape)
            pb = self.fine(self.pb, flat).reshape(Ec.shape)
            kern = Ss / ((1 - al) * Ec) * dE
            acc = np.zeros(Ec.shape)
            for p in ph:
                W = (muL[..., None] * u[:, None, :] +
                     sL[..., None] * (np.cos(p) * t1[:, None, :] + np.sin(p) * t2[:, None, :]))
                l = self.chord(x[:, None, :], W)
                e = np.exp(-St * l)
                acc += pb * e + q * (1 - e) / St
            out += (kern * acc).sum(1) / self.nphi
        return out

    def correction(self, x, u, E):
        """C at arbitrary points: zero outside the fuel and the energy range."""
        x, u, E = np.atleast_2d(x), np.atleast_2d(u), np.atleast_1d(E)
        C = np.zeros(len(E))
        ok = (np.hypot(x[:, 0], x[:, 1]) < R_FUEL) & (E >= self.E_lo) & (E < self.E_hi)
        if not ok.any():
            return C
        idx = np.flatnonzero(ok)
        k = self.kpsi(x[idx], u[idx], E[idx])
        # fuel average at each energy from n_avg random (position, direction) samples
        na = self.n_avg
        r = R_FUEL * np.sqrt(self.rng.random(len(idx) * na))
        th = 2 * np.pi * self.rng.random(len(idx) * na)
        xa = np.column_stack([r * np.cos(th), r * np.sin(th), np.zeros_like(r)])
        mu = 2 * self.rng.random(len(r)) - 1
        pp = 2 * np.pi * self.rng.random(len(r))
        ua = np.column_stack([np.sqrt(1 - mu * mu) * np.cos(pp), np.sqrt(1 - mu * mu) * np.sin(pp), mu])
        A = self.kpsi(xa, ua, np.repeat(E[idx], na)).reshape(len(idx), na).mean(1)
        C[idx] = self.lam * (k - A)
        return C
