"""Proposal-free measure of a field's quality for the fresh-state term: the floor of state sampling.

For ring j and the first-flight importance h1_j, the per-state variance of any state sampler is at least
(int |r h1_j|)^2 - (int r h1_j)^2 (Living Synthesis C14), reached by p ~ |r h1_j|. A single proposal for all
rings, p* ~ |r| sqrt(sum_j h1_j^2 / R_j^2), gives v_j = int|r| s * int |r| h1_j^2 / s - delta_j^2.
Integrals are estimated with states from a broad proposal (field emission times sqrt importance) and the
residual from two independent table-controlled evaluations with MREF kernel samples (|r| from their
product, so evaluator noise is removed from the second moments)."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
import ctypes, json, sys
import numpy as np, lab2d as l2, rmc_vs_analog as rv

rv.MC.firstflight_run.argtypes = [ctypes.c_long, rv.dp, rv.dp, rv.dp, rv.ip, rv.dp]
NS = int(sys.argv[1]) if len(sys.argv) > 1 else 40000
MREF = int(os.environ.get('MREF', '512'))
L = l2.Lab2D(); B = rv.Bench(L)
m0 = dict(np.load('_best_L0.npz'), L=0, nk=1)
cc2 = dict(np.load('_best_L2.npz'), L=2, nk=4)
c4 = dict(np.load('_best_L4.npz'), L=4, nk=9)
F0 = L.lowmg(m0)
imp = np.load('_imp_c8.npy')
a = B.analog(400000, seed=3)
R = a['mean'][:-1]; vA = a['var'][:-1] / R ** 2
l2.LIB.set_strat(1)
out = {}
for nm, f in (('F0', F0), ('CC2', cc2)):
    q0 = np.abs(f['qs'][:, :, 0]) * L.area[:, None] + 1e-30
    P = q0 * np.sqrt(imp + 1e-12 * imp.max()); P = (P / P.sum()).ravel()
    st = B.states_from_table(P, NS, seed=4000 + len(nm))
    h1 = np.zeros((NS, rv.NT))
    rv.MC.firstflight_run(NS, np.ascontiguousarray(st['x']), np.ascontiguousarray(st['y']), np.ascontiguousarray(st['om']),
                          np.ascontiguousarray(st['e'], np.int32), h1)
    r1 = L.residuals([f], st, MREF, c4, seed=81)['ctrl'][:, 0]
    r2 = L.residuals([f], st, MREF, c4, seed=82)['ctrl'][:, 0]
    rabs = np.sqrt(np.maximum(r1 * r2, 0)); rbar = 0.5 * (r1 + r2)
    wgt = 1.0 / st['dens']
    I_abs = (wgt[:, None] * rabs[:, None] * h1).mean(0)            # int |r h1_j|
    delta = (wgt[:, None] * rbar[:, None] * h1).mean(0)           # int r h1_j
    v_floor = (I_abs ** 2 - delta ** 2) / R ** 2
    s = np.sqrt(((h1 / R) ** 2).sum(1))
    A1 = (wgt * rabs * s).mean()
    A2 = (wgt[:, None] * rabs[:, None] * h1 ** 2 / np.maximum(s, 1e-300)[:, None]).mean(0)
    v_multi = (A1 * A2 - delta ** 2) / R ** 2
    W = (wgt * rabs).mean()
    out[nm] = dict(W=W, info_floor=(vA / v_floor).tolist(), info_multi=(vA / v_multi).tolist(),
                   delta_rel=(delta / R).tolist(), kappa=(I_abs / np.abs(delta)).tolist())
    print(f'{nm}: injected weight per fission neutron {W:.3f}', flush=True)
    print(f'   info per state at the per-ring floor   {np.round(vA / v_floor, 1)}  median {np.median(vA / v_floor):.1f}')
    print(f'   info per state, one multi-ring proposal {np.round(vA / v_multi, 1)}  median {np.median(vA / v_multi):.1f}')
    print(f'   first-flight correction / R            {np.round(delta / R, 4)}')
    print(f'   kappa = int|r h1| / |int r h1|          {np.round(I_abs / np.abs(delta), 1)}', flush=True)
json.dump(out, open('_rva_floor.json', 'w'), indent=1)
