"""Information per residual state against analog, for every combination of field, proposal, lineage treatment
and evaluator, by importance-sampling identities on one broad sample (no proposal is re-drawn).

Per state z with weight r^/p and score s(z): v_j(p) = int E[r^2|z] s_j(z)^2 / p(z) dz - delta_j^2, evaluated as
E_broad[E[r^2|z] s_j^2 / (p p_broad)] - delta_j^2. Scores: h1 (expected-value first flight: what the fresh
states carry in production), G = h1 + h_aged (the state's whole importance: the limit of perfect lineage
cancellation; h_aged = forward line integral of Sigma_s e^-tau times the isotropic importance after scattering,
from one adjoint sweep per ring). E[r^2|z] noise-free from two independent evaluations, or with the evaluator's
per-sample variance / M added. Proposals: 'table' (production-like: pilot |r| per shell and bin times the
whole-fuel importance, direction-blind), 'table x G' (direction-aware: times the state's own multi-ring
importance, one cheap ray per candidate), 'multi-ring optimum' (|r| Gmulti), 'per-ring floor' (|r G_j|)."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '2')
import ctypes, json, sys
import numpy as np, lab2d as l2, rmc_vs_analog as rv

rv.MC.firstflight_run.argtypes = [ctypes.c_long, rv.dp, rv.dp, rv.dp, rv.ip, rv.dp]
NS = int(sys.argv[1]) if len(sys.argv) > 1 else 40000
MREF = int(os.environ.get('MREF', '512'))
L = l2.Lab2D(); B = rv.Bench(L)
B.mix = (0.8, 0.2, 0.0)
prep = dict(np.load('_rva_prep.npz'))
adj = dict(np.load('_ring_adj.npz'))
m0 = dict(np.load('_best_L0.npz'), L=0, nk=1)
cc2 = dict(np.load('_best_L2.npz'), L=2, nk=4)
c4 = dict(np.load('_best_L4.npz'), L=4, nk=9)
F0 = L.lowmg(m0)
imp = np.load('_imp_c8.npy')
a = B.analog(400000, seed=3)
R = a['mean'][:-1]; vA = a['var'][:-1] / R ** 2
NT = rv.NT


def scores(st):
    n = len(st['x'])
    h1 = np.zeros((n, NT))
    rv.MC.firstflight_run(n, np.ascontiguousarray(st['x']), np.ascontiguousarray(st['y']), np.ascontiguousarray(st['om']),
                          np.ascontiguousarray(st['e'], np.int32), h1)
    Q = np.ascontiguousarray((adj['S'] / l2.YC[0])[..., None])        # isotropic tables, (NT, ns, ne, 1)
    L._bind(Q)
    ha = L.trace(st['x'], st['y'], -st['om'], st['e'])                 # forward line integrals, (n, NT)
    return h1, h1 + ha


out = {}
for nm, f in (('F0', F0), ('CC2', cc2)):
    q0 = np.abs(f['qs'][:, :, 0]) * L.area[:, None] + 1e-30
    Pb = q0 * np.sqrt(imp + 1e-12 * imp.max()); Pb = (Pb / Pb.sum()).ravel()
    cache = f'_ceil_{nm}_{NS}.npz'
    st = B.states_from_table(Pb, NS, seed=5000 + len(nm))
    pb = st['dens']
    h1, G = scores(st)
    if os.path.exists(cache):
        z = np.load(cache)
        R1 = dict(var_ctrl=z['vc'][:, None], var_plain=z['vp'][:, None]); r1, r2 = z['r1'], z['r2']
    else:
        l2.LIB.set_strat(1)
        R1 = L.residuals([f], st, MREF, c4, seed=91); R2 = L.residuals([f], st, MREF, c4, seed=92)
        r1, r2 = R1['ctrl'][:, 0], R2['ctrl'][:, 0]
        np.savez(cache, r1=r1, r2=r2, vc=R1['var_ctrl'][:, 0], vp=R1['var_plain'][:, 0])
    r2nf = np.maximum(r1 * r2, 0); rbar = 0.5 * (r1 + r2); rabs = np.sqrt(r2nf)
    evals = {'noise-free': r2nf, 'M=4 table control': r2nf + R1['var_ctrl'][:, 0] / 4,
             'M=16 table control': r2nf + R1['var_ctrl'][:, 0] / 16, 'M=16 plain': r2nf + R1['var_plain'][:, 0] / 16}
    Ptab = prep[f'P_{nm}']
    ptab = 0.7 * Ptab[st['cell']] / (L.area[st['cell'] // L.grid.n] * 4 * np.pi) + 0.3 * pb   # defensive
    res = {'W': float((rabs / pb).mean())}
    for sname, S in (('first flight h1', h1), ('whole importance G', G)):
        delta = ((rbar / pb)[:, None] * S).mean(0)
        Gm = np.sqrt(((S / R) ** 2).sum(1))
        Gs = (S / R).sum(1)                                            # one 'reduced' adjoint: equal relative weights
        pdir = ptab * Gm / (ptab * Gm / pb).mean(); pdir = 0.8 * pdir + 0.2 * ptab
        psum = ptab * Gs / (ptab * Gs / pb).mean(); psum = 0.8 * psum + 0.2 * ptab
        props = {'table (production-like)': ptab, 'table x own importance': pdir, 'table x reduced adjoint': psum}
        for ename, E2 in evals.items():
            for pname, p in props.items():
                v = (E2[:, None] * S ** 2 / (p * pb)[:, None]).mean(0) - delta ** 2
                res[f'{sname} | {pname} | {ename}'] = (vA / (v / R ** 2)).tolist()
        # optima (noise-free)
        A1 = (rabs * Gm / pb).mean()
        A2 = ((rabs / pb)[:, None] * S ** 2 / np.maximum(Gm, 1e-300)[:, None]).mean(0)
        res[f'{sname} | multi-ring optimum | noise-free'] = (vA / ((A1 * A2 - delta ** 2) / R ** 2)).tolist()
        Iabs = ((rabs / pb)[:, None] * np.abs(S)).mean(0)
        res[f'{sname} | per-ring floor | noise-free'] = (vA / ((Iabs ** 2 - delta ** 2) / R ** 2)).tolist()
        res[f'{sname} | delta/R'] = (delta / R).tolist()
    out[nm] = res
    print(f'\n{nm}: injected weight per fission neutron {res["W"]:.3f}')
    for k, v in res.items():
        if isinstance(v, list) and 'delta' not in k:
            print(f'  {k:70s} median {np.median(v):9.1f}   rings {np.round(v, 1)}')
        elif isinstance(v, list):
            print(f'  {k:70s} {np.round(v, 4)}')
    sys.stdout.flush()
json.dump(out, open('_rva_ceiling.json', 'w'), indent=1)
