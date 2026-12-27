"""RMC (lean fixed-source form) against analog: per-state variance, cost, FOM ratio, by ring and whole fuel."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
import json, sys, time
import numpy as np, lab2d as l2, rmc_vs_analog as rv

NS = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
NA = int(sys.argv[2]) if len(sys.argv) > 2 else 400000
L = l2.Lab2D(); B = rv.Bench(L)
prep = dict(np.load('_rva_prep.npz'))
m0 = dict(np.load('_best_L0.npz'), L=0, nk=1)
cc2 = dict(np.load('_best_L2.npz'), L=2, nk=4)
c4 = dict(np.load('_best_L4.npz'), L=4, nk=9)
F0 = L.lowmg(m0)
a = B.analog(NA, seed=3)
relA = a['var'] / a['mean'] ** 2
print(f'analog: {NA} histories, {a["t"] * 1e6:.1f} us each; total capture {a["mean"][-1]:.5f}; relvar/history rings '
      f'{np.round(relA[:-1], 2)} total {relA[-1]:.3f}', flush=True)
l2.LIB.set_strat(1)
res = {'analog': dict(mean=a['mean'].tolist(), relvar=relA.tolist(), t_us=a['t'] * 1e6)}
for nm, f in (('F0', F0), ('CC2', cc2)):
    Lj = prep[f'L_{nm}']
    P = prep[f'P_{nm}']
    st = B.states_from_table(P, NS, seed=1000 + len(nm))
    tal, t_hist = B.corrections(st, seed=17)
    for M, ctrl_on in ((16, False), (16, True), (4, True), (1, True)):
        t = time.perf_counter()
        R = L.residuals([f], st, M, c4, seed=5 + M)
        t_eval = (time.perf_counter() - t) / NS
        r = R['ctrl'][:, 0] if ctrl_on else R['plain'][:, 0]
        w = r / st['dens']
        c = w[:, None] * tal
        c = np.concatenate([c, c.sum(1, keepdims=True)], 1)
        delta = c.mean(0)
        est = np.concatenate([Lj, [Lj.sum()]]) + delta
        var_state = c.var(0)
        rel_state = var_state / a['mean'] ** 2
        t_state = t_eval + t_hist
        fom_ratio = (relA * a['t']) / (rel_state * t_state)
        z = (est - a['mean']) / np.sqrt(var_state / NS + a['var'] / NA)
        key = f'{nm} M={M} {"table control" if ctrl_on else "plain"}'
        res[key] = dict(fom_ratio=fom_ratio.tolist(), rel_per_state=rel_state.tolist(), t_eval_us=t_eval * 1e6,
                        t_hist_us=t_hist * 1e6, z=z.tolist(), W=float(np.abs(w).mean()), delta_rel=(delta / a['mean']).tolist())
        print(f'{key:28s} FOM/analog rings {np.round(fom_ratio[:-1], 2)} median {np.median(fom_ratio[:-1]):.2f} '
              f'total {fom_ratio[-1]:.2f} | cost/state {t_state * 1e6:.0f} us (eval {t_eval * 1e6:.0f}, history {t_hist * 1e6:.0f}) '
              f'= {t_state / a["t"]:.1f} histories | z max {np.abs(z).max():.1f} | delta/R total {delta[-1] / a["mean"][-1]:+.4f}', flush=True)
json.dump(res, open(f'_rva_{NS}.json', 'w'), indent=1)
