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
    cone_setup.build(rmc, os.environ.get('CONE_FIELD', '/home/claude/vwork/res/cc3'), lam=1.0)
    rad = np.hypot(x[:, 0], x[:, 1])
    for Mx in (64, 256, 1024):
      tot = {}
      M = Mx
      for rep in range(opt['K']):
        rmc.cone_set(False)
        off = _orig(x, u, E, phi_cv, M, J, a, b_s, rr_tau, rr_p, seed + 1000 * rep, slot, hybrid)[:, 0]
        rmc.cone_set(True, 1.0)
        on = _orig(x, u, E, phi_cv, M, J, a, b_s, rr_tau, rr_p, seed + 1000 * rep, slot, hybrid)[:, 0]
        d = on - off
        for lam in (0.0, 0.7, 1.0):
            v = np.abs(off + lam * d) * fac
            for nm, z in (('all', np.ones(len(E), bool)), ('fuel 1-1e5', (rad < 0.4096) & (E >= 1) & (E < 1e5)),
                          ('fuel other', (rad < 0.4096) & ~((E >= 1) & (E < 1e5))), ('mod', rad >= 0.4096)):
                tot[(nm, lam)] = tot.get((nm, lam), 0.0) + v[z].sum() / opt['K']
      print('cone weight lab: %d states, M %d, %d repetitions: injected weight (sum f|r|)' % (len(E), M, opt['K']))
      for nm in ('all', 'fuel 1-1e5', 'fuel other', 'mod'):
        print('  %-11s ' % nm + '  '.join('lam %.1f: %.4f' % (l, tot[(nm, l)]) for l in (0.0, 0.7, 1.0)), flush=True)
    raise SystemExit(0)


rmc.backward_residual_s = _wrap
sys.argv = [sys.argv[0].replace('cone_weight_lab', 'field_lab')] + rest
sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent))
import field_lab  # noqa: E402
field_lab.main()
