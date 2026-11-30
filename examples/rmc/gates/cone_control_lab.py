"""How much of the defect does the analytic in-fuel cone correction C remove?

(Derived from collided_defect.py.) New defect of the control Q_F + C:
  D' = D + B C - C,  B C(z) = int dOmega sum_j kappa_j psi[C](x, Omega, E_j),
with psi[C] estimated as in collided_defect by one CE collision distance per
line, and the inner value given by the model (cone_model.py) instead of a
nested add-back.

Original notes:

Runs gates/field_lab.py unchanged and intercepts its first hybrid call of
rmc.backward_residual_s (--not1: the add-back is the defect D of the stored
field with respect to its continuous low-order operator). At n0 of the
call's states z = (x, u, E) it evaluates, with the proposal's weight factor,
  D(z)   : the add-back with M lines (as in production, larger M),
  BD(z)  : the defect after one CE flight and elastic collision,
           BD(z) = int dOmega sum_j kappa_j(mu) psi[D](x, Omega, E_j(mu)),
           psi[D](x, Omega, E) = int_0^inf e^{-tau(s)} D(x - s Omega, Omega, E) ds,
estimated with M_out stratified incident directions, all elastic images j of
the material at x, one collision distance s ~ Sigma_t e^{-tau} per line on the
CE total cross section, and an inner add-back with M_in lines at (x - s Omega,
Omega, E_j), so psi^ = D^/Sigma_t at the sampled point.
Both are unbiased, so sum f |D^| and sum f |BD^| over the states compare the
injected weight of the present scheme with that of a scheme that injects
the collided defect (the first flight of D scored by expected value).

Usage: python gates/collided_defect.py OUT.npz [--n0 N --Mout M --Min M --Md M] -- <field_lab args>
"""
import sys

import numpy as np

argv = sys.argv[1:]
cut = argv.index('--')
own, rest = argv[:cut], argv[cut + 1:]
out = own[0]
opt = dict(n0=60, Mout=256, Min=0, Md=1024, seed=5)
for i in range(1, len(own), 2):
    opt[own[i].lstrip('-')] = int(own[i + 1])

import openmc.data  # noqa: E402
import openmc.lib  # noqa: E402
import openmc.lib.rmc as rmc  # noqa: E402

KB = 8.617333262e-5
KT = 294.0 * KB
_orig = rmc.backward_residual_s
_EL = {}


def sig_el(nuc, E):
    if nuc not in _EL:
        d = openmc.data.IncidentNeutron.from_hdf5('/home/claude/xs_noinel/neutron/%s.h5' % nuc)
        _EL[nuc] = d[2].xs['294K']
    return _EL[nuc](E)


BOX = np.array([[-0.63, 0.63], [-0.63, 0.63], [-1.0, 1.0]])


def fold(p, d):
    """A point of the straight (unfolded) backward line in the reflective box
    and the direction the reflected line has there."""
    p2, d2 = p.copy(), d.copy()
    for c in range(3):
        a, b = BOX[c]
        W = b - a
        t = np.mod(p[c] - a, 2 * W)
        if t <= W:
            p2[c] = a + t
        else:
            p2[c] = a + 2 * W - t
            d2[c] = -d[c]
    return p2, d2


def fib_dirs(n, rng):
    """n stratified directions (equal-area bands in mu, random azimuth offset)."""
    mu = -1 + (np.arange(n) + rng.random(n)) * 2.0 / n
    ph = 2 * np.pi * rng.random(n)
    st = np.sqrt(np.maximum(1 - mu ** 2, 0))
    return np.column_stack([st * np.cos(ph), st * np.sin(ph), mu])


def _wrap(x, u, E, phi_cv, M=16, J=64, a=(1.0, 1.0), b_s=1.0, rr_tau=2.0, rr_p=0.5,
          seed=1, slot=1, hybrid=False):
    if not hybrid:
        return _orig(x, u, E, phi_cv, M, J, a, b_s, rr_tau, rr_p, seed, slot, hybrid)
    fr = sys._getframe(1).f_locals
    lr = fr['self']
    Fs, Nz, Ns, Kf = fr['Fs'], fr['Nz'], fr['Ns'], fr.get('Kf', 1)
    reg_all = rmc.field_locate(x)
    dE = fr['pz']['pEhi'] - fr['pz']['pElo']
    n_exp = ((Nz - Ns) // Kf) / Fs.sum()
    ci = fr['cidx'](reg_all, E)
    fac = lr.V[reg_all] * dE * 4.0 * np.pi / (n_exp * Fs.ravel()[ci])

    mats = list(openmc.lib.materials.values())
    comp = [(m.id, list(m.nuclides), np.asarray(m.densities, float)) for m in mats]
    rng = np.random.default_rng(opt['seed'])
    sel = rng.choice(len(E), min(opt['n0'], len(E)), replace=False)
    Mo, Mi, Md = opt['Mout'], opt['Min'], opt['Md']
    call = lambda X, U, EE, MM, sd: _orig(X, U, EE, phi_cv, MM, J, a, b_s, rr_tau, rr_p, sd, slot, hybrid)[:, 0]
    import os
    if os.environ.get('COLLIDED_TEST') == '2':
        call = lambda X, U, EE, MM, sd: np.ones(len(EE))
    elif os.environ.get('COLLIDED_TEST'):
        # test: the field's own scattering emission in place of D (B Q_F ~ Q_F)
        def call(X, U, EE, MM, sd):
            rg = rmc.field_locate(X)
            v = np.zeros(len(EE))
            ok = rg >= 0
            v[ok] = rmc.field_evaluate(rg[ok], EE[ok], 's')
            return v
    sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))
    from cone_model import ConeModel
    model = ConeModel(os.environ.get('CONE_FIELD', '/home/claude/vwork/res/cc3'))
    def in_region(reg, n, rng_):
        pitch = 1.26 / 12
        out_ = np.zeros((n, 3))
        got = 0
        cx = np.array([0.0, 0.0])
        while got < n:
            c = np.column_stack([rng_.uniform(-0.63, 0.63, 4096), rng_.uniform(-0.63, 0.63, 4096), np.zeros(4096)])
            ok = rmc.field_locate(c) == reg
            k_ = min(n - got, ok.sum())
            out_[got:got + k_] = c[ok][:k_]
            got += k_
        return out_
    pool = {}
    def correction_region(X, U, EE):
        X, U, EE = np.atleast_2d(X), np.atleast_2d(U), np.atleast_1d(EE)
        Cv = np.zeros(len(EE))
        ok = (np.hypot(X[:, 0], X[:, 1]) < 0.4096) & (EE >= 1.0) & (EE < 1e5)
        if not ok.any():
            return Cv
        idx = np.flatnonzero(ok)
        k_ = model.kpsi(X[idx], U[idx], EE[idx])
        rg = rmc.field_locate(X[idx])
        na = 16
        XA = np.zeros((len(idx) * na, 3))
        for t, r_ in enumerate(rg):
            if r_ not in pool:
                pool[r_] = in_region(r_, 2048, rng)
            XA[t * na:(t + 1) * na] = pool[r_][rng.integers(0, 2048, na)]
        mu_ = 2 * rng.random(len(XA)) - 1
        pp_ = 2 * np.pi * rng.random(len(XA))
        UA = np.column_stack([np.sqrt(1 - mu_ ** 2) * np.cos(pp_), np.sqrt(1 - mu_ ** 2) * np.sin(pp_), mu_])
        A_ = model.kpsi(XA, UA, np.repeat(EE[idx], na)).reshape(len(idx), na).mean(1)
        Cv[idx] = k_ - A_
        return Cv
    call_in = lambda X, U, EE, MM, sd: correction_region(X, U, EE)
    D1 = call(x[sel], u[sel], E[sel], Md, seed + 11)
    D2 = call(x[sel], u[sel], E[sel], Md, seed + 13)
    # nested estimate of BD at each selected state (two independent ones)
    BD = np.zeros((2, len(sel)))
    for rep in range(2):
        Xi, Ui, Ei, wt, owner = [], [], [], [], []
        for j, i in enumerate(sel):
            tr0 = rmc.trace(x[i], u[i], max_segments=1)
            mi = int(tr0['material'][0])
            if mi < 0:
                continue
            mid, nucs, dens = comp[mi]
            for Om in fib_dirs(Mo, rng):
                mu = float(np.clip(Om @ u[i], -1, 1))
                tr = rmc.trace(x[i], -Om, max_segments=4000)
                L, mat = tr['length'], tr['material']
                cum = np.concatenate([[0.0], np.cumsum(L)])
                for nuc, N in zip(nucs, dens):
                    Ein, f = rmc.elastic_image(nuc, KT, np.array([E[i]]), np.array([mu]))
                    if not (f[0] > 0):
                        continue
                    kap = N * sig_el(nuc, Ein[0]) * f[0] / (2 * np.pi)
                    um = np.unique(mat)
                    sv = {int(m): (rmc.xs_total(comp[int(m)][0], np.array([Ein[0]]), KT)[0] if m >= 0 else 0.0)
                          for m in um}
                    st = np.vectorize(sv.get)(mat).astype(float)
                    tau = np.concatenate([[0.0], np.cumsum(st * L)])
                    ts = -np.log(1.0 - rng.random())
                    if ts >= tau[-1]:
                        continue
                    k = int(np.searchsorted(tau, ts, side='right') - 1)
                    s = cum[k] + (ts - tau[k]) / st[k]
                    pf, df = fold(x[i] - s * Om, Om)
                    Xi.append(pf); Ui.append(df); Ei.append(Ein[0])
                    wt.append(4 * np.pi / Mo * kap / st[k]); owner.append(j)
        Xi, Ui, Ei = np.array(Xi), np.array(Ui), np.array(Ei)
        Din = call_in(Xi, Ui, Ei, Mi, seed + 101 + rep)
        BD[rep] = np.bincount(np.array(owner), weights=np.array(wt) * Din, minlength=len(sel))
    f = fac[sel]
    rad = np.hypot(x[sel, 0], x[sel, 1])
    C = correction_region(x[sel], u[sel], E[sel])
    np.savez(out, E=E[sel], rad=rad, f=f, D1=D1, D2=D2, BC=BD, C=C)
    D = 0.5 * (D1 + D2)
    BCm = BD.mean(0)
    sc = 2000.0 / len(sel)
    lams = np.linspace(0, 1.5, 31)
    L1 = [np.abs(D - l * (C - BCm)) @ f for l in lams]
    lam = lams[int(np.argmin(L1))]
    L0 = [np.abs(D - l * C) @ f for l in lams]
    lam0 = lams[int(np.argmin(L0))]
    print('cone control: %d states, M_d %d, M_out %d  best lam (with BC) %.2f  (without BC) %.2f' % (len(sel), Md, Mo, lam, lam0))
    for nm, z in (('all', np.ones(len(sel), bool)), ('fuel 1-1e5', (rad < 0.4096) & (E[sel] >= 1) & (E[sel] < 1e5)),
                  ('fuel other', (rad < 0.4096) & ~((E[sel] >= 1) & (E[sel] < 1e5))), ('mod', rad >= 0.4096)):
        if not z.any():
            continue
        d0 = (np.abs(D)[z] * f[z]).sum()
        dn = (np.abs(D1 - D2)[z] / 2 * f[z]).sum()
        print('  %-12s n %3d  |D| %.4f  |D-C| %.3f  |D-C+BC| %.3f  |BC| %.3f  |C| %.3f  (D noise %.3f, BC noise %.3f)' % (
            nm, z.sum(), d0 * sc, (np.abs(D - lam * C)[z] * f[z]).sum() / d0,
            (np.abs(D - lam * (C - BCm))[z] * f[z]).sum() / d0, (np.abs(lam * BCm)[z] * f[z]).sum() / d0,
            (np.abs(lam * C)[z] * f[z]).sum() / d0, dn / d0,
            (np.abs(BD[0] - BD[1])[z] / 2 * lam * f[z]).sum() / d0), flush=True)
    raise SystemExit(0)
    if os.environ.get('COLLIDED_TEST'):
        for j in range(min(12, len(sel))):
            print('   state E %.4g rad %.3f  D %.4g  BD %.4g %.4g  ratio %.3f' % (E[sel][j], rad[j], D1[j], BD[0, j], BD[1, j], BD[:, j].mean() / D1[j] if D1[j] else 0))
    print('collided defect: %d states, M_d %d, M_out %d, M_in %d' % (len(sel), Md, Mo, Mi))
    groups = [('all', np.ones(len(sel), bool))]
    for nm, z in (('fuel', rad < 0.4096), ('mod', rad >= 0.4096)):
        for lo, hi in ((0, 1), (1, 1e5), (1e5, 2e7)):
            groups.append(('%s %g-%g' % (nm, lo, hi), z & (E[sel] >= lo) & (E[sel] < hi)))
    sc = 2000.0 / len(sel)
    for nm, s in groups:
        if not s.any():
            continue
        dn = np.abs(D1 - D2)[s] / np.sqrt(2)
        bn = np.abs(BD[0] - BD[1])[s] / np.sqrt(2)
        print('  %-16s n %3d  |D| %.4f (noise %.4f)  |BD| %.4f (noise %.4f)  |BD|/|D| %.3f' % (
            nm, s.sum(), (np.abs(D1)[s] * f[s]).sum() * sc, (dn * f[s]).sum() * sc,
            (np.abs(BD).mean(0)[s] * f[s]).sum() * sc, (bn * f[s]).sum() * sc,
            (np.abs(BD).mean(0)[s] * f[s]).sum() / max((np.abs(D1)[s] * f[s]).sum(), 1e-300)), flush=True)
    raise SystemExit(0)


rmc.backward_residual_s = _wrap
sys.argv = [sys.argv[0].replace('collided_defect', 'field_lab')] + rest
sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent))
import field_lab  # noqa: E402
field_lab.main()
