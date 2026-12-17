"""Snapshots of the production residual for a reduced-basis (POD) representation laboratory.

At the first hybrid add-back call of a production g30 run (CE correction, cone, lattice control),
n0 of the call's states z_i = (x_i, u_i, E_i) are selected. Each defines a snapshot: the add-back's
residual r(x, Omega, E) evaluated on a design that is common to all snapshots of the same field group,
    energies   : NE log-uniform points across the field group (one random offset per group),
    directions : ND fixed directions in the local frame (outward radial, tangential, axial),
    positions  : NX points uniform in the state's field region,
so a snapshot is a vector of NX * ND * NE values (index order x, direction, energy). A duplicate
evaluation of every snapshot with independent line seeds gives the line noise. Together with each
state's proposal factor (from RMC_HYB_DUMP) these are the input of gates/pod_defect_analyze.py.

    PYTHON="python3 gates/pod_defect_g30.py" POD_OUT=out.npz RMC_HYB_DUMP=/tmp/hd \\
        bash production/run_g30.sh pod --inactive 1 --balance-reset 0 --active 1

Environment: POD_J, POD_RRTAU, POD_RRP (override the evaluator's inner energy draws and line roulette), POD_DESIGN_SEED (1, keep it common to every run that is pooled), POD_N0 (240), POD_NE (12), POD_ND (12), POD_NX (2), POD_M (64 lines), POD_SEED.
"""
import os
import runpy
import sys

import numpy as np

import openmc.lib.rmc as rmc

opt = {k: int(os.environ.get('POD_' + k.upper(), v)) for k, v in
       dict(n0=240, ne=12, nd=12, nx=2, m=64, seed=7).items()}
OUT = os.environ['POD_OUT']
PITCH = float(os.environ.get('RMC_PITCH', '3.0'))
CELL = PITCH / int(os.environ.get('RMC_MESH_N', '28'))
_orig = rmc.backward_residual_s
_done = [False]


def fib_local(n):
    """n quasi-uniform directions (a, b, c) in a local frame (golden-angle spiral)."""
    k = np.arange(n) + 0.5
    c = 1 - 2 * k / n
    ph = np.pi * (1 + 5 ** 0.5) * k
    s = np.sqrt(1 - c ** 2)
    return np.column_stack([s * np.cos(ph), s * np.sin(ph), c])


def in_region(reg, n, x0, rng):
    got = []
    for h in (CELL, 2 * CELL, 0.25 * CELL):
        lo = np.array([x0[0] - h, x0[1] - h, -1.0])
        hi = np.array([x0[0] + h, x0[1] + h, 1.0])
        for _ in range(200):
            c = lo + (hi - lo) * rng.random((8 * n, 3))
            ok = rmc.field_locate(c) == reg
            got.extend(c[ok])
            if len(got) >= n:
                return np.array(got[:n])
    return np.repeat(x0[None], n, axis=0)


def frame(x):
    rho = np.hypot(x[0], x[1])
    er = np.array([x[0] / rho, x[1] / rho, 0.0]) if rho > 1e-9 else np.array([1.0, 0.0, 0.0])
    ez = np.array([0.0, 0.0, 1.0])
    return er, np.cross(ez, er), ez


def _wrap(x, u, E, phi_cv, M=16, J=64, a=(1.0, 1.0), b_s=1.0, rr_tau=2.0, rr_p=0.5,
          seed=1, slot=1, hybrid=False):
    res = _orig(x, u, E, phi_cv, M, J, a, b_s, rr_tau, rr_p, seed, slot, hybrid)
    if not hybrid or _done[0]:
        return res
    _done[0] = True
    rng = np.random.default_rng(opt['seed'])
    GE = np.asarray(rmc.field_groups(), float)
    G = len(GE) - 1
    off = np.random.default_rng(int(os.environ.get('POD_DESIGN_SEED', '1'))).random(G)   # common design
    NE, ND, NX = opt['ne'], opt['nd'], opt['nx']
    reg = rmc.field_locate(x)
    sel = np.sort(rng.choice(len(E), min(opt['n0'], len(E)), replace=False))
    dl = fib_local(ND)
    X, U, EE, grp = [], [], [], []
    for i in sel:
        g = int(np.clip(np.searchsorted(GE, E[i], side='right') - 1, 0, G - 1))
        lo = max(GE[g], 1e-5)
        Eg = lo * np.exp((np.arange(NE) + off[g]) / NE * np.log(GE[g + 1] / lo))
        xs = in_region(reg[i], NX, x[i], rng)
        for xp in xs:
            er, et, ez = frame(xp)
            dirs = dl[:, :1] * er + dl[:, 1:2] * et + dl[:, 2:] * ez
            for d in dirs:
                X.append(np.repeat(xp[None], NE, axis=0))
                U.append(np.repeat(d[None], NE, axis=0))
                EE.append(Eg)
        grp.append(g)
    X, U, EE = np.vstack(X), np.vstack(U), np.concatenate(EE)
    P = NX * ND * NE
    Jv = int(os.environ.get('POD_J', J))
    rt = float(os.environ.get('POD_RRTAU', rr_tau))
    rp = float(os.environ.get('POD_RRP', rr_p))
    call = lambda sd: _orig(X, U, EE, phi_cv, opt['m'], Jv, a, b_s, rt, rp, sd, slot, True)[:, 0]
    R1 = call(seed + 501).reshape(len(sel), P)
    R2 = call(seed + 503).reshape(len(sel), P)
    np.savez(OUT, sel=sel, x=x[sel], u=u[sel], E=E[sel], reg=reg[sel], grp=np.array(grp), GE=GE,
             Xd=X.reshape(len(sel), P, 3), Ed=EE.reshape(len(sel), P), R1=R1, R2=R2,
             shape=np.array([NX, ND, NE]), n_states=len(E))
    print('pod_defect_g30: %d snapshots x %d points, M %d' % (len(sel), P, opt['m']), flush=True)
    return res


rmc.backward_residual_s = _wrap
script = sys.argv[1]
sys.argv = sys.argv[1:]
sys.path.insert(0, os.path.dirname(os.path.abspath(script)))
runpy.run_path(script, run_name='__main__')
