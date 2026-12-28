"""Collision-consistent base field, production ceiling: how well a shell (or region) table represents the
field's own flux, measured through the elastic kernel at the add-back's own states.

A collision-consistent field stores a flux psi_s on a representation U (radial shell or field region x
fine energy x local-frame direction) and defines its emission as the exact CE collision of that flux,
q~_s = K psi_s. Its residual is r = K(psi~ - psi_s) with psi_s = Pi_U psi~, the U-average of the field's
own transported flux (theory_lab/lab2d: x7 below a production-like field on the 2D g30 pincell). This
gate measures K(psi~ - Pi_U psi~) with production's geometry and CE data, using the production field's
psi~ as a stand-in for the new field's (both are close to the transport solution):

    (K psi~)(z)    = sum_d (4 pi / M) sum_n kappa_n(mu_d) psi~(x, Om_d, E_n(mu_d))
    (K Pi psi~)(z) = the same with psi~(x, Om_d, .) replaced by the mean of psi~(x_p, Om_d^p, .) over N_P
                     points x_p of x's shell (or field region), Om_d^p having the same local components
                     (Om.er, Om.et, Om.ez) at x_p as Om_d at x.
kappa_n = N_n sigma_el,n(E_n) f_n / (2 pi), (E_n, f_n) the stationary-target elastic image of nuclide n
(rmc.elastic_image), Om_d stratified incident directions, psi~ by rmc.backward_psi along -Om (roulette
tail). Pi has unlimited angular and energy resolution here (the angular order and the energy grid are
the laboratory's questions). Every quantity is evaluated twice with independent numbers, so that
products of the two give noise-free second moments, and the production residual at the same states
(backward_residual_s with COLL_MD lines, twice) is the reference. Join with the add-back dump of the same
run (RMC_HYB_DUMP, state densities) in gates/cc_shell_analyze.py.

    PYTHON="python3 gates/cc_shell_gate.py" CC_OUT=out.npz RMC_HYB_DUMP=/tmp/hd \\
        bash production/run_g30.sh cc --inactive 1 --balance-reset 0 --active 1

Environment: CC_N0 (states, 300), CC_M (incident directions, 48), CC_NP (points per average, 8),
CC_MD (lines for the production residual, 256), CC_SEED, CC_NSHELLS (fuel,moderator shell counts of the default
construction, 8,16), CC_SHELLS (comma-separated radii [cm];
default: 8 rim-refined fuel shells and 16 geometric moderator shells to the cell corner).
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
RF = 0.4096
opt = {k: int(os.environ.get('CC_' + k.upper(), v)) for k, v in
       dict(n0=300, m=48, np=8, md=256, seed=5).items()}
OUT = os.environ['CC_OUT']
XS = os.path.dirname(os.environ['OPENMC_CROSS_SECTIONS'])
_orig = rmc.backward_residual_s
_EL = {}
_done = [False]


def default_shells():
    # CC_NSHELLS="nf,nm" (round 23 resolution ladder): fuel and moderator shell counts (default 8, 16)
    nf, nm = (int(v) for v in os.environ.get('CC_NSHELLS', '8,16').split(','))
    wf = np.geomspace(1.0, 0.03, nf)
    rfe = np.cumsum(wf / wf.sum()) * RF
    g = np.geomspace(1, 12, nm)
    rme = RF + (H * np.sqrt(2) - RF) * np.cumsum(g) / g.sum()
    r = np.concatenate([rfe, rme])
    r[-1] = H * np.sqrt(2) + 1e-9
    return r


SHELLS = (np.array([float(v) for v in os.environ['CC_SHELLS'].split(',')]) if os.environ.get('CC_SHELLS')
          else default_shells())


def nuclide_file(nuc):
    """The nuclide's HDF5 file as cross_sections.xml lists it (the library layout differs between machines)."""
    import xml.etree.ElementTree as ET
    xml = os.environ['OPENMC_CROSS_SECTIONS']
    for lib in ET.parse(xml).getroot().findall('library'):
        if lib.get('materials') == nuc:
            p = lib.get('path')
            return p if os.path.isabs(p) else os.path.join(XS, p)
    raise KeyError(nuc)


def sig_el(nuc, E):
    if nuc not in _EL:
        d = openmc.data.IncidentNeutron.from_hdf5(nuclide_file(nuc))
        _EL[nuc] = d[2].xs['294K']
    return _EL[nuc](E)


def frame(x):
    rho = np.hypot(x[0], x[1])
    er = np.array([x[0] / rho, x[1] / rho, 0.0]) if rho > 1e-9 else np.array([1.0, 0.0, 0.0])
    ez = np.array([0.0, 0.0, 1.0])
    return er, np.cross(ez, er), ez


def strat_dirs(n, rng):
    mu = -1 + (np.arange(n) + rng.random(n)) * 2.0 / n
    ph = 2 * np.pi * (rng.permutation(n) + rng.random(n)) / n
    st = np.sqrt(np.maximum(1 - mu ** 2, 0))
    return np.column_stack([st * np.cos(ph), st * np.sin(ph), mu])


def shell_points(x, n, rng):
    """n points uniform in x's radial shell, inside the cell, at x's height."""
    r = np.hypot(x[0], x[1])
    s = int(np.searchsorted(SHELLS, r))
    r0 = SHELLS[s - 1] if s > 0 else 0.0
    r1 = SHELLS[s]
    got = []
    while len(got) < n:
        rr = np.sqrt(r0 ** 2 + (r1 ** 2 - r0 ** 2) * rng.random(8 * n))
        ph = 2 * np.pi * rng.random(8 * n)
        px, py = rr * np.cos(ph), rr * np.sin(ph)
        ok = (np.abs(px) < H) & (np.abs(py) < H)
        got.extend(np.column_stack([px[ok], py[ok], np.full(ok.sum(), x[2])]))
    return np.array(got[:n])


def region_points(x, n, rng):
    reg = rmc.field_locate(np.atleast_2d(x))[0]
    cell = 2 * H / int(os.environ.get('RMC_MESH_N', '28'))
    got = []
    for h in (cell, 2 * cell, 0.25 * cell):
        for _ in range(200):
            c = np.column_stack([x[0] + h * (2 * rng.random(8 * n) - 1), x[1] + h * (2 * rng.random(8 * n) - 1),
                                 np.full(8 * n, x[2])])
            got.extend(c[rmc.field_locate(c) == reg])
            if len(got) >= n:
                return np.array(got[:n])
    return np.repeat(np.atleast_2d(x), n, axis=0)


def psi(x, Om, E, rng):
    v, _ = rmc.backward_psi(x, -Om, E, tail='roulette', cutoff=np.exp(-8.0), seed=int(rng.integers(1, 2 ** 62)))
    return v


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
    n, Md, NP = len(sel), opt['m'], opt['np']
    KA = np.zeros((2, n)); KS = np.zeros((2, n)); KR = np.zeros((2, n))
    VA = np.zeros((2, n)); VS = np.zeros((2, n)); VR = np.zeros((2, n))
    for j, i in enumerate(sel):
        tr0 = rmc.trace(x[i], u[i], max_segments=1)
        mi = int(tr0['material'][0])
        if mi < 0:
            continue
        _, nucs, dens = comp[mi]
        er, et, ez = frame(x[i])
        for rep in range(2):
            Pshell = shell_points(x[i], NP, rng)
            Preg = region_points(x[i], NP, rng)
            sa = ss = sr = qa = qs = qr = 0.0
            for Om in strat_dirs(Md, rng):
                mu = float(np.clip(Om @ u[i], -1, 1))
                Ein, kap = [], []
                for nuc, N in zip(nucs, dens):
                    e_in, f = rmc.elastic_image(nuc, KT, np.array([E[i]]), np.array([mu]))
                    if f[0] > 0:
                        Ein.append(e_in[0]); kap.append(N * sig_el(nuc, e_in[0]) * f[0] / (2 * np.pi))
                if not Ein:
                    continue
                Ein, kap = np.array(Ein), np.array(kap)
                w = 4 * np.pi / Md
                loc = np.array([Om @ er, Om @ et, Om @ ez])
                vA = w * (kap * psi(x[i], Om, Ein, rng)).sum()
                vals = []
                for P in (Pshell, Preg):
                    acc = 0.0
                    for p in P:
                        e1, e2, e3 = frame(p)
                        Op = loc[0] * e1 + loc[1] * e2 + loc[2] * e3
                        acc += (kap * psi(p, Op, Ein, rng)).sum()
                    vals.append(w * acc / len(P))
                sa += vA; ss += vals[0]; sr += vals[1]
                qa += vA ** 2; qs += (vA - vals[0]) ** 2; qr += (vA - vals[1]) ** 2
            KA[rep, j], KS[rep, j], KR[rep, j] = sa, ss, sr
            VA[rep, j], VS[rep, j], VR[rep, j] = qa * Md, qs * Md, qr * Md     # per-direction second moments x M^2
        if j % 25 == 0:
            print(f'cc_shell_gate: state {j}/{n}', flush=True)
    np.savez(OUT, sel=sel, x=x[sel], u=u[sel], E=E[sel], D1=D1, D2=D2, KA=KA, KS=KS, KR=KR, VA=VA, VS=VS, VR=VR,
             shells=SHELLS, n_states=len(E), M=Md, NP=NP)
    print('cc_shell_gate: %d of %d states, M %d, N_P %d, M_D %d' % (n, len(E), Md, NP, opt['md']), flush=True)
    return res


rmc.backward_residual_s = _wrap
script = sys.argv[1]
sys.argv = sys.argv[1:]
sys.path.insert(0, os.path.dirname(os.path.abspath(script)))
runpy.run_path(script, run_name='__main__')
