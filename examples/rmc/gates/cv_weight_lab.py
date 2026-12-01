"""Exactness gate of the cone correction in the hybrid add-back.

Runs gates/field_lab.py unchanged and intercepts its first hybrid call of
rmc.backward_residual_s. At n0 of the call's states z it evaluates the
add-back with the correction off and on, on the same seeds (the correction
has its own random stream, so the field part is identical), K times:
    Delta(z) = out_on - out_off = a_s [ sum_lines k psi_C dw / M - C(z) ],
whose expectation must equal a_s [ B C(z) - C(z) ], with
    B C(z) = sum_images int dOmega kappa(mu) psi_C(x, Omega, E_in(mu)),
    psi_C(x, Omega, E) = int_0^inf e^{-tau(s)} C(x - s Omega, Omega, E) ds,
evaluated here independently: 2048 stratified directions, elastic images
from rmc.elastic_image, the folded backward line from rmc.trace, CE totals
from rmc.xs_total, and 8-point Gauss quadrature of C on every fuel segment.

Usage: python gates/cone_addback_gate.py OUT.npz [--n0 N --K K --Ndir N] -- <field_lab args>
"""
import os
import sys

import numpy as np
import time

argv = sys.argv[1:]
cut = argv.index('--')
own, rest = argv[:cut], argv[cut + 1:]
out = own[0]
opt = dict(n0=12, K=40, Ndir=2048, seed=5, Mlab=64)
for i in range(1, len(own), 2):
    opt[own[i].lstrip('-')] = int(own[i + 1])

import openmc.data  # noqa: E402
import openmc.lib  # noqa: E402
import openmc.lib.rmc as rmc  # noqa: E402

sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))
import cone_setup  # noqa: E402

KB = 8.617333262e-5
KT = 294.0 * KB
_orig = rmc.backward_residual_s
BOX = np.array([[-0.63, 0.63], [-0.63, 0.63], [-1.0, 1.0]])
_EL = {}


def sig_el(nuc, E):
    if nuc not in _EL:
        d = openmc.data.IncidentNeutron.from_hdf5('/home/claude/xs_noinel/neutron/%s.h5' % nuc)
        _EL[nuc] = d[2].xs['294K']
    return _EL[nuc](E)


def fold(p, d):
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


def bc_indep(x, u, E, comp, Ndir, rng, cone_lo=1.0, cone_hi=1e5):
    tr0 = rmc.trace(x, u, max_segments=1)
    mi = int(tr0['material'][0])
    mid, nucs, dens = comp[mi]
    n = Ndir
    mu = -1 + (np.arange(n) + rng.random(n)) * 2.0 / n
    ph = 2 * np.pi * rng.random(n)
    st = np.sqrt(np.maximum(1 - mu ** 2, 0))
    # directions relative to u: build frame
    a = np.array([0, 0, 1.0]) if abs(u[2]) < 0.9 else np.array([1.0, 0, 0])
    t1 = np.cross(u, a); t1 /= np.linalg.norm(t1); t2 = np.cross(u, t1)
    gx, gw = np.polynomial.legendre.leggauss(8)
    tot = 0.0
    for j in range(n):
        Om = mu[j] * u + st[j] * (np.cos(ph[j]) * t1 + np.sin(ph[j]) * t2)
        imgs = []
        for nuc, N in zip(nucs, dens):
            Ein, f = rmc.elastic_image(nuc, KT, np.array([E]), np.array([mu[j]]))
            if f[0] > 0 and cone_lo <= Ein[0] < cone_hi:
                imgs.append((Ein[0], N * sig_el(nuc, Ein[0]) * f[0] / (2 * np.pi)))
        if not imgs:
            continue
        tr = rmc.trace(x, -Om, max_segments=4000)
        L, mat, reg = tr['length'], tr['material'], tr['region']
        cum = np.concatenate([[0.0], np.cumsum(L)])
        for Ein, kap in imgs:
            stv = {int(m): (rmc.xs_total(comp[int(m)][0], np.array([Ein]), KT)[0] if m >= 0 else 0.0) for m in np.unique(mat)}
            sg = np.array([stv[int(m)] for m in mat])
            tau = np.concatenate([[0.0], np.cumsum(sg * L)])
            psi = 0.0
            for k in range(len(L)):
                if tau[k] > 30:
                    break
                if mat[k] != mi_fuel or reg[k] < 0:
                    continue
                s_ = cum[k] + 0.5 * L[k] * (gx + 1)
                Y, D = [], []
                for sv in s_:
                    y, d = fold(x - sv * Om, Om)
                    Y.append(y); D.append(d)
                Cv = rmc.cone_eval(np.array(Y), np.array(D), np.full(len(s_), Ein))
                psi += 0.5 * L[k] * np.sum(gw * np.exp(-(tau[k] + sg[k] * (s_ - cum[k]))) * Cv)
            tot += 4 * np.pi / n * kap * psi
    return tot


mi_fuel = None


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
    cone_setup.build(rmc, os.environ.get('CONE_FIELD', '/home/claude/vwork/res/cc3'), lam=1.0,
                     NE=int(os.environ.get('CONE_NE', '4000')))
    cone_setup.build_lattice_model(rmc, os.environ.get('CONE_FIELD', '/home/claude/vwork/res/cc3'),
                                   Mg=int(os.environ.get('CV_MG', '64')), tau_cut=float(os.environ.get('CV_TAU', '4')))
    if os.environ.get('CONE_OFF'):
        rmc.cone_set(False)
    if os.environ.get('SHAPE_IMP'):
        # first-flight expected nu-fission of a unit-weight particle at every
        # state, by field region (EV along the flight)
        rmc.set_flight_path_tally(True, 2.0, 0.5)
        R_ = rmc.field_n_regions()
        V = np.zeros((len(E), R_))
        for i in range(len(E)):
            b_ = rmc.Bank(r=x[i:i + 1].copy(), u=u[i:i + 1].copy(), E=E[i:i + 1].copy(), w=np.ones(1),
                          tag=np.zeros(1, np.int32))
            acc = np.zeros(R_)
            for rep_ in range(4):
                o_, s_, a_ = rmc.propagate_aux(b_, 1, 0.711, seed=1000 * i + rep_, children=False)
                o_.free()
                acc += np.asarray(a_['region_nf_ev'], float)
            b_.free()
            V[i] = acc / 4
        # full single-generation response: histories through their scatterings
        # (collision estimator of nu-fission), nh per state
        nh = int(os.environ.get('SHAPE_NH', '32'))
        H = np.zeros((len(E), R_))
        for i in range(len(E)):
            b_ = rmc.Bank(r=np.repeat(x[i:i + 1], nh, 0), u=np.repeat(u[i:i + 1], nh, 0), E=np.full(nh, E[i]),
                          w=np.full(nh, 1.0 / nh), tag=np.zeros(nh, np.int32))
            o_, s_, a_ = rmc.propagate_aux(b_, nh, 0.711, seed=777 + i, children=False, history=True)
            o_.free(); b_.free()
            H[i] = np.asarray(a_['region_nu_fission'], float)
        np.savez(own[0].replace('.npz', '_imp.npz'), V=V, H=H, E=E, x=x, u=u)
        print('  shape importance done', flush=True)
        raise SystemExit(0)
    if os.environ.get('DSCAN'):
        # residual along a fine energy scan at fixed points, cone off and on
        lo, hi, n_e = [float(v) for v in os.environ['DSCAN'].split(',')]
        n_e = int(n_e)
        Es = np.exp(np.linspace(np.log(lo), np.log(hi), n_e))
        pts = [((0.05, 0.0, 0.0), (0.6, 0.0, 0.8)), ((0.25, 0.0, 0.0), (0.0, 1.0, 0.0)),
               ((0.39, 0.0, 0.0), (-0.8, 0.0, 0.6)), ((0.39, 0.0, 0.0), (0.8, 0.0, 0.6))]
        res = {}
        Mx = int(os.environ.get('DSCAN_M', '256'))
        for ip, (p0, u0) in enumerate(pts):
            xs_ = np.tile(np.array(p0, float), (n_e, 1)); us_ = np.tile(np.array(u0, float), (n_e, 1))
            us_ /= np.linalg.norm(us_, axis=1, keepdims=True)
            for cone_on in (0, 1):
                rmc.cone_set(bool(cone_on), 1.0)
                vals = [_orig(xs_, us_, Es, phi_cv, Mx, J, a, b_s, rr_tau, rr_p, seed + 77 * k, slot, hybrid)[:, 0]
                        for k in range(int(os.environ.get('DSCAN_K', '2')))]
                res['p%d_c%d' % (ip, cone_on)] = np.array(vals)
            res['p%d_C' % ip] = rmc.cone_eval(xs_, us_, Es)
            res['p%d_x' % ip] = xs_[0]; res['p%d_u' % ip] = us_[0]
        np.savez(own[0], E=Es, **res)
        print('  dscan done', flush=True)
        raise SystemExit(0)
    if os.environ.get('LAT_TEST'):
        # model collided emission at the states and its region mean at the
        # same energy (32 points uniform in the state's region, isotropic)
        rng = np.random.default_rng(5)
        reg0 = rmc.field_locate(x)
        rad0 = np.hypot(x[:, 0], x[:, 1])
        sel_ = np.flatnonzero((rad0 < 0.4096) & (E >= 1) & (E < 1e5)) if os.environ.get('LAT_TEST') == 'fuel' \
            else np.arange(len(E))
        Mg_t = int(os.environ.get('LAT_MG', '256'))
        G0 = rmc.lmodel_kpsi(x[sel_], u[sel_], E[sel_], Mg=Mg_t, seed=11)
        S = np.zeros(len(sel_))
        npt = 32
        for j, i in enumerate(sel_):
            pts = []
            while len(pts) < npt:
                c = x[i] + np.column_stack([rng.uniform(-0.17, 0.17, 400), rng.uniform(-0.17, 0.17, 400), np.zeros(400)])
                c[:, 2] = rng.uniform(-0.9, 0.9, 400)
                ok = rmc.field_locate(c) == reg0[i]
                pts.extend(c[ok][:npt - len(pts)])
            pts = np.array(pts)
            mu = rng.uniform(-1, 1, npt); ph = 2 * np.pi * rng.random(npt)
            uu = np.column_stack([np.sqrt(1 - mu * mu) * np.cos(ph), np.sqrt(1 - mu * mu) * np.sin(ph), mu])
            S[j] = rmc.lmodel_kpsi(pts, uu, np.full(npt, E[i]), Mg=Mg_t, seed=100 + j).mean()
        np.savez(own[0].replace('.npz', '_lat.npz'), sel=sel_, G0=G0, S=S)
        print('  lattice test: %d states' % len(sel_), flush=True)
    ps = rmc.lmodel_psi(x, u, E)
    print('  model psi: median %.3e, min %.3e, max %.3e, nonfinite %d' % (np.median(ps), ps.min(), ps.max(),
          (~np.isfinite(ps)).sum()), flush=True)
    rad = np.hypot(x[:, 0], x[:, 1])
    bands = (('all', np.ones(len(E), bool)), ('fuel 1-1e5', (rad < 0.4096) & (E >= 1) & (E < 1e5)),
             ('fuel other', (rad < 0.4096) & ~((E >= 1) & (E < 1e5))), ('mod', rad >= 0.4096))
    if os.environ.get('PROF_AB'):
        rmc.lmodel_set(True)
        rmc.prof_reset()
        t0 = time.perf_counter()
        _orig(x, u, E, phi_cv, int(os.environ.get('CV_M', '16')), J, a, b_s, rr_tau, rr_p, seed, slot, hybrid)
        tt = time.perf_counter() - t0
        P = rmc.prof_get()
        print('PROF_AB total %.2f s for %d states' % (tt, len(E)))
        for i_, nm_ in enumerate(['addback', 'trace', 'images', 'sweep', '', '', '', '', '', 'segments', 'xs_miss',
                                  'qce_eval', 'cone', 'cv', '']):
            if nm_:
                print('  %-10s t %.3f s  n %d' % (nm_, P[0][i_], P[1][i_]))
        raise SystemExit(0)
    for Mx in [int(v) for v in os.environ.get('CV_M', '64').split(',')]:
      offs, ons = [], []
      t_off = t_on = 0.0
      for rep in range(opt['K']):
        rmc.lmodel_set(False)
        t0 = time.perf_counter()
        offs.append(_orig(x, u, E, phi_cv, Mx, J, a, b_s, rr_tau, rr_p, seed + 1000 * rep, slot, hybrid)[:, 0])
        t_off += time.perf_counter() - t0
        rmc.lmodel_set(True)
        t0 = time.perf_counter()
        ons.append(_orig(x, u, E, phi_cv, Mx, J, a, b_s, rr_tau, rr_p, seed + 1000 * rep, slot, hybrid)[:, 0])
        t_on += time.perf_counter() - t0
      offs, ons = np.array(offs), np.array(ons)
      print('cv weight lab: %d states, M %d, %d reps, time off %.1f s on %.1f s' % (len(E), Mx, opt['K'], t_off, t_on))
      for nm, z in bands:
        w0 = (np.abs(offs[:, z]) * fac[z]).sum(1).mean()
        w1 = (np.abs(ons[:, z]) * fac[z]).sum(1).mean()
        v0 = ((offs[:, z] * fac[z]) ** 2).sum(1).mean()
        v1 = ((ons[:, z] * fac[z]) ** 2).sum(1).mean()
        dm = ((ons - offs)[:, z] * fac[z]).sum(1)
        print('  %-11s W off %.4f on %.4f | sum f2r2 off %.4e on %.4e | mean diff %+.3e sd %.3e' %
              (nm, w0, w1, v0, v1, dm.mean(), dm.std(ddof=1) / np.sqrt(len(dm))), flush=True)
      np.savez(own[0], offs=offs, ons=ons, fac=fac, E=E, x=x, u=u)
    raise SystemExit(0)


rmc.backward_residual_s = _wrap
sys.argv = [sys.argv[0].replace('cv_weight_lab', 'field_lab')] + rest
sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent))
import field_lab  # noqa: E402
field_lab.main()
