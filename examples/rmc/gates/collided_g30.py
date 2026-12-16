"""Collided-residual laboratory on the production g30 add-back (continuous-control ceiling).

At the production add-back's own states z = (x, u, E) (first hybrid call of the run, production
configuration: CE correction, cone, lattice control), compare the injected scattering residual
r(z) with the residual after one CE flight and elastic collision,

    (B r)(z) = int dOmega sum_j kappa_j(mu) int_0^inf e^{-tau(s)} r(x - s Omega, Omega, E_j(mu)) ds,

estimated with M_out stratified incident directions, every elastic image j of the material at x,
one collision distance per (direction, image) on the CE total cross section, and the production
add-back at the incident point (M_in lines). sum f|B r| / sum f|r| over the states (f = 1 / state
density, from the run's RMC_HYB_DUMP file) bounds what a control equal to the collided emission
of the present control, evaluated on the fly, can remove from the injected weight.

    PYTHON="python3 gates/collided_g30.py" COLL_OUT=out.npz RMC_HYB_DUMP=/tmp/hd \\
        bash production/run_g30.sh coll --inactive 1 --balance-reset 0 --active 1

Environment: COLL_N0 (states, 150), COLL_MO (incident directions, 32), COLL_MI (lines per inner
evaluation, 64), COLL_MD (lines for r itself, 256), COLL_SEED.
"""
import os
import runpy
import sys

import numpy as np

import openmc.data
import openmc.lib
import openmc.lib.rmc as rmc

KT = 294.0 * 8.617333262e-5
H = float(os.environ.get('RMC_PITCH', '3.0')) / 2
BOX = np.array([[-H, H], [-H, H], [-1.0, 1.0]])
opt = {k: int(os.environ.get('COLL_' + k.upper(), v)) for k, v in
       dict(n0=150, mo=32, mi=64, md=256, seed=5).items()}
OUT = os.environ['COLL_OUT']
XS = os.path.dirname(os.environ['OPENMC_CROSS_SECTIONS'])
_orig = rmc.backward_residual_s
_EL = {}
_done = [False]


def sig_el(nuc, E):
    if nuc not in _EL:
        d = openmc.data.IncidentNeutron.from_hdf5(os.path.join(XS, 'neutron', '%s.h5' % nuc))
        _EL[nuc] = d[2].xs['294K']
    return _EL[nuc](E)


def fold(p, d):
    """Point of the unfolded backward line in the reflective box, and its direction there."""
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
    mu = -1 + (np.arange(n) + rng.random(n)) * 2.0 / n
    ph = 2 * np.pi * rng.random(n)
    st = np.sqrt(np.maximum(1 - mu ** 2, 0))
    return np.column_stack([st * np.cos(ph), st * np.sin(ph), mu])


def _wrap(x, u, E, phi_cv, M=16, J=64, a=(1.0, 1.0), b_s=1.0, rr_tau=2.0, rr_p=0.5,
          seed=1, slot=1, hybrid=False):
    res = _orig(x, u, E, phi_cv, M, J, a, b_s, rr_tau, rr_p, seed, slot, hybrid)
    if not hybrid or _done[0]:
        return res
    _done[0] = True
    call = lambda X, U, EE, MM, sd: _orig(X, U, EE, phi_cv, MM, J, a, b_s, rr_tau, rr_p, sd, slot, True)[:, 0]
    mats = list(openmc.lib.materials.values())
    comp = [(m.id, list(m.nuclides), np.asarray(m.densities, float)) for m in mats]
    rng = np.random.default_rng(opt['seed'])
    sel = np.sort(rng.choice(len(E), min(opt['n0'], len(E)), replace=False))
    D1 = call(x[sel], u[sel], E[sel], opt['md'], seed + 11)
    D2 = call(x[sel], u[sel], E[sel], opt['md'], seed + 13)
    BD = np.zeros((2, len(sel)))
    for rep in range(2):
        Xi, Ui, Ei, wt, owner = [], [], [], [], []
        for j, i in enumerate(sel):
            tr0 = rmc.trace(x[i], u[i], max_segments=1)
            mi = int(tr0['material'][0])
            if mi < 0:
                continue
            _, nucs, dens = comp[mi]
            for Om in fib_dirs(opt['mo'], rng):
                mu = float(np.clip(Om @ u[i], -1, 1))
                tr = rmc.trace(x[i], -Om, max_segments=4000)
                L, mat = tr['length'], tr['material']
                cum = np.concatenate([[0.0], np.cumsum(L)])
                for nuc, N in zip(nucs, dens):
                    Ein, f = rmc.elastic_image(nuc, KT, np.array([E[i]]), np.array([mu]))
                    if not (f[0] > 0):
                        continue
                    kap = N * sig_el(nuc, Ein[0]) * f[0] / (2 * np.pi)
                    sv = {int(m): (rmc.xs_total(comp[int(m)][0], np.array([Ein[0]]), KT)[0] if m >= 0 else 0.0)
                          for m in np.unique(mat)}
                    st = np.array([sv[int(m)] for m in mat], float)
                    tau = np.concatenate([[0.0], np.cumsum(st * L)])
                    ts = -np.log(1.0 - rng.random())
                    if ts >= tau[-1]:
                        continue
                    k = int(np.searchsorted(tau, ts, side='right') - 1)
                    s = cum[k] + (ts - tau[k]) / st[k]
                    pf, df = fold(x[i] - s * Om, Om)
                    Xi.append(pf)
                    Ui.append(df)
                    Ei.append(Ein[0])
                    wt.append(4 * np.pi / opt['mo'] * kap / st[k])
                    owner.append(j)
        Din = call(np.array(Xi), np.array(Ui), np.array(Ei), opt['mi'], seed + 101 + rep)
        BD[rep] = np.bincount(np.array(owner), weights=np.array(wt) * Din, minlength=len(sel))
    np.savez(OUT, sel=sel, x=x[sel], u=u[sel], E=E[sel], D1=D1, D2=D2, BD=BD, n_states=len(E))
    print('collided_g30: %d of %d states, M_d %d, M_out %d, M_in %d, %d inner points'
          % (len(sel), len(E), opt['md'], opt['mo'], opt['mi'], len(Xi)), flush=True)
    return res


rmc.backward_residual_s = _wrap
script = sys.argv[1]
sys.argv = sys.argv[1:]
sys.path.insert(0, os.path.dirname(os.path.abspath(script)))
runpy.run_path(script, run_name='__main__')
