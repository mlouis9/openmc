"""How much of the field's defect in the fuel an analytic in-fuel model removes.

For the defect values D(z) saved by gates/defect_split.py (rawJ at the J
samples rawxJ, rawuJ, energy E of each state), evaluates in the fuel
    C(z) = K psi_m(z) - Q_s(r, E') / 4 pi,
with psi_m the transport of the state region's flat isotropic emission
inside an isolated fuel cylinder plus an isotropic inflow equal to the
moderator's lifted scalar flux / 4 pi,
    psi_m(x, W, E) = psi_b(E) exp(-S(E) l) + q(E) (1 - exp(-S(E) l)) / S(E),
l the backward chord from x to the fuel surface along -W, S the fuel's CE
total cross section, and K the elastic kernel of U-238, U-235 and O-16 with
isotropic centre-of-mass scattering (stationary targets): for outgoing
(u, E') the incident direction lies on the cone W.u = mu_L(E, E'), so
    K psi(u, E') = sum_n int dE S_n(E) / ((1 - a_n) E) <psi(W(mu_L, phi), E)>_phi.
A single scale lam (units) is fitted globally, and the defect left,
sum f |D - lam C|, is compared with sum f |D| per energy band, alongside the
point-energy P1 fit of defect_split for reference.

Usage: python gates/fuel_cone_lab.py LAB.npz [LAB2.npz ...]
"""
import sys

import h5py
import numpy as np
import openmc.data

R_FUEL = 0.4096
FIELD = '/home/claude/vwork/res/cc3'
NUC = {'U238': 0.02246308438167699, 'U235': 0.0007281410195595094, 'O16': 0.04638455131735888}


def load_xs():
    lib = openmc.data.DataLibrary.from_xml('/home/claude/xs_noinel/cross_sections.xml')
    out = {}
    for n in NUC:
        d = openmc.data.IncidentNeutron.from_hdf5(lib.get_by_material(n)['path'])
        el = d.reactions[2].xs['294K']
        ab = [r.xs['294K'] for mt, r in d.reactions.items() if 18 <= mt < 200 and '294K' in getattr(r, 'xs', {})]
        out[n] = (el, ab, d.atomic_weight_ratio)
    return out


def main():
    files = sys.argv[1:]
    xs = load_xs()

    def sig(E):
        st = np.zeros_like(E)
        ss = {}
        for n, (el, ab, A) in xs.items():
            s_el = el(E)
            s_ab = sum(a(E) for a in ab)
            st += NUC[n] * (s_el + s_ab)
            ss[n] = NUC[n] * s_el
        return st, ss

    with h5py.File(FIELD + '/rmc_field.h5') as f:
        ge = f['group_edges'][()]
        Qs = f['regions/Q_s'][()]
        phi = f['regions/phi'][()]
        mat = f['regions/material_id'][()]
        vol = f['regions/volume_rr'][()]
    with h5py.File(FIELD + '/rmc_lifts.h5') as f:
        fe = f['fine_edges'][()]
        rows = f['region_rows'][()]
        nf = fe.size - 1
        hs = f['h_s'][()].reshape(-1, nf)
        hp = f['h_phi'][()].reshape(-1, nf)
    G = ge.size - 1
    Qs = Qs.reshape(-1, G)
    phi = phi.reshape(-1, G)

    def fine_val(Q, h, r, E):
        b = np.clip(np.searchsorted(fe, E, side='right') - 1, 0, nf - 1)
        g = np.clip(np.searchsorted(ge, E, side='right') - 1, 0, G - 1)
        return Q[r, g] * h[rows[r], b]

    mod = np.flatnonzero(mat != 1)
    wv = vol[mod] / vol[mod].sum()

    def psi_b(E):
        return sum(w * fine_val(phi, hp, r, E) for r, w in zip(mod, wv)) / (4 * np.pi)

    def chord(x, W):
        # backward distance from x (inside the cylinder) to the surface along -W
        bx, by = -W[..., 0], -W[..., 1]
        a = bx ** 2 + by ** 2
        b = x[..., 0] * bx + x[..., 1] * by
        c = x[..., 0] ** 2 + x[..., 1] ** 2 - R_FUEL ** 2
        a = np.maximum(a, 1e-14)
        return (-b + np.sqrt(np.maximum(b * b - a * c, 0.0))) / a

    nphi = 24
    ph = (np.arange(nphi) + 0.5) * 2 * np.pi / nphi

    def Kpsi(x, u, Ep, reg):
        """K psi_m at the points x [m,3], directions u [m,3], energy Ep."""
        tot = np.zeros(len(x))
        # orthonormal frames around each u
        t1 = np.cross(u, np.where(np.abs(u[:, 2:3]) < 0.9, [0, 0, 1.0], [1.0, 0, 0]))
        t1 /= np.linalg.norm(t1, axis=1, keepdims=True)
        t2 = np.cross(u, t1)
        for n, (el, ab, A) in xs.items():
            al = ((A - 1) / (A + 1)) ** 2
            # incident energies: log grid resolving the window [E', E'/al]
            nE = 3000 if n == 'U238' else 400
            Ei = Ep * np.exp(np.linspace(0, -np.log(al), nE + 1))
            Ec = np.sqrt(Ei[1:] * Ei[:-1])
            dE = np.diff(Ei)
            St, Ss = sig(Ec)
            mucm = (2 * Ep / Ec - 1 - al) / (1 - al)
            mucm = np.clip(mucm, -1, 1)
            muL = (1 + A * mucm) / np.sqrt(A * A + 1 + 2 * A * mucm)
            q = fine_val(Qs, hs, reg, Ec) / (4 * np.pi)
            pb = psi_b(Ec)
            kern = Ss[n] / ((1 - al) * Ec) * dE           # [nE]
            st = np.sqrt(np.maximum(1 - muL ** 2, 0))
            for k in range(nE):
                W = (muL[k] * u[:, None, :] + st[k] * (np.cos(ph)[None, :, None] * t1[:, None, :] +
                                                        np.sin(ph)[None, :, None] * t2[:, None, :]))
                l = chord(x[:, None, :], W)
                e = np.exp(-St[k] * l)
                ps = pb[k] * e + q[k] * (1 - e) / St[k]
                tot += kern[k] * ps.mean(1)
        return tot

    res = []
    for fn in files:
        z = np.load(fn)
        for j in range(len(z['E'])):
            if z['rad'][j] >= R_FUEL or z['E'][j] < 1.0:
                continue
            x, u, D = z['rawxJ'][j], z['rawuJ'][j], z['rawJ'][j]
            Ep, reg, f = z['E'][j], int(z['reg'][j]), z['fac'][j]
            C = Kpsi(x, u, Ep, reg) - fine_val(Qs, hs, reg, np.array([Ep]))[0] / (4 * np.pi)
            res.append((Ep, f, D, C, z['pointP1'][j], z['floor'][j], z['noise'][j]))
            print('state E %10.3g  |D| %.3g  |C| %.3g  corr %.3f' % (Ep, np.abs(D).mean(), np.abs(C).mean(),
                  np.corrcoef(D, C)[0, 1] if C.std() > 0 else 0), flush=True)
    Dall = np.concatenate([r[2] * r[1] for r in res])
    Call = np.concatenate([r[3] * r[1] for r in res])
    lam = (Dall @ Call) / (Call @ Call)
    lams = np.linspace(0.2 * lam, 2 * lam, 50)
    l1 = [np.abs(Dall - l_ * Call).sum() for l_ in lams]
    lam1 = lams[int(np.argmin(l1))]
    print('global scale: L2 %.4g  L1 %.4g' % (lam, lam1))
    for lo, hi in ((1, 1e3), (1e3, 1e5), (1e5, 2e7), (1, 2e7)):
        s = [r for r in res if lo <= r[0] < hi]
        if not s:
            continue
        fl = sum(r[5] for r in s)
        left = sum(np.abs(r[2] - lam1 * r[3]).mean() * r[1] for r in s)
        p1 = sum(r[4] for r in s)
        nz = sum(r[6] for r in s)
        print('fuel %8g-%-8g n %3d  left %.3f   P1 point %.3f   line noise %.3f' % (lo, hi, len(s), left / fl, p1 / fl, nz / fl))
    np.savez(files[0].replace('.npz', '_cone.npz'), res=np.array(res, dtype=object), lam=lam1)


if __name__ == '__main__':
    main()
