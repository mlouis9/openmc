"""Fresh-state first-flight variance (the production bank term's dominant part) against analog.

Per state: w = r^/p (production's estimator with M kernel samples, plain or table-controlled) times the
expected-value first flight h1 (uncollided capture along the state's ray, per ring). In production the
fresh states' first flights carry 90-100% of the per-generation pin variance (Design Synthesis), the
aged bank little, because cancellation merges opposite-sign lineages. 'info per state' = analog relvar
per history / RMC first-flight relvar per state (production c16c, median region: 23.5 overall, about 35
for the bank term B alone)."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
import ctypes, json, sys, time
import numpy as np, lab2d as l2, rmc_vs_analog as rv

rv.MC.firstflight_run.argtypes = [ctypes.c_long, rv.dp, rv.dp, rv.dp, rv.ip, rv.dp]
NS = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
L = l2.Lab2D(); B = rv.Bench(L)
prep = dict(np.load('_rva_prep.npz'))
imp = np.load('_imp_c8.npy')
m0 = dict(np.load('_best_L0.npz'), L=0, nk=1)
cc2 = dict(np.load('_best_L2.npz'), L=2, nk=4)
c4 = dict(np.load('_best_L4.npz'), L=4, nk=9)
F0 = L.lowmg(m0)
a = B.analog(400000, seed=3)
relA = a['var'] / a['mean'] ** 2
l2.LIB.set_strat(1)
res = {}
for nm, f in (('F0', F0), ('CC2', cc2)):
    P = B.proposal(f, c4, imp) if os.environ.get('NEWPROP') else prep[f'P_{nm}']
    st = B.states_from_table(P, NS, seed=2000 + len(nm))
    h1 = np.zeros((NS, rv.NT))
    t = time.perf_counter()
    rv.MC.firstflight_run(NS, np.ascontiguousarray(st['x']), np.ascontiguousarray(st['y']), np.ascontiguousarray(st['om']),
                          np.ascontiguousarray(st['e'], np.int32), h1)
    t_ff = (time.perf_counter() - t) / NS
    Rref = [L.residuals([f], st, int(os.environ.get('MREF', '2048')), c4, seed=s)['ctrl'][:, 0] for s in (71, 72)]
    for M, mode in ((16, 'plain'), (16, 'control'), (4, 'control'), (2, 'control'), (1, 'control'), (0, 'noise-free')):
        if M:
            t = time.perf_counter(); R = L.residuals([f], st, M, c4, seed=5 + M); t_eval = (time.perf_counter() - t) / NS
            r = R['plain'][:, 0] if mode == 'plain' else R['ctrl'][:, 0]
            c = (r / st['dens'])[:, None] * h1
            var = c.var(0)
        else:
            t_eval = 0.0
            c1 = (Rref[0] / st['dens'])[:, None] * h1; c2 = (Rref[1] / st['dens'])[:, None] * h1
            var = (c1 * c2).mean(0) - c1.mean(0) * c2.mean(0)      # noise-free second moment from the pair
            c = 0.5 * (c1 + c2)
        cc = np.concatenate([c, c.sum(1, keepdims=True)], 1)
        v = np.concatenate([var, [(cc[:, -1] ** 2).mean() - cc[:, -1].mean() ** 2 if M else
                                  ((c1.sum(1) * c2.sum(1)).mean() - c1.sum(1).mean() * c2.sum(1).mean())]])
        info = relA / (v / a['mean'] ** 2)
        key = f'{nm} {"M=%d " % M if M else ""}{mode}'
        res[key] = dict(info=info.tolist(), t_eval_us=t_eval * 1e6, W=float(np.abs(r / st['dens']).mean()) if M else None)
        print(f'{key:22s} info per state rings {np.round(info[:-1], 1)} median {np.median(info[:-1]):.1f} total {info[-1]:.1f}'
              f' | eval {t_eval * 1e6:.0f} us, first flight {t_ff * 1e6:.1f} us', flush=True)
json.dump(res, open(os.environ.get('OUT', '_rva_ff.json'), 'w'), indent=1)
