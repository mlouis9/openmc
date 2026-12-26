"""Evaluator noise of the residual estimator on the 2D pincell: injected weight E|r^| at M kernel samples,
plain and with exact-mean flux controls of several angular orders, i.i.d. and stratified sampling."""
import json, sys, time
import numpy as np
import lab2d as l2

L = l2.Lab2D()
Q = dict(nr=2, nph=3, npol=16, naz=32)
best = dict(np.load('_best_L2.npz'), L=2, nk=4)
ctrls = {2: best}
for Lc in (0, 4):
    t = time.time()
    f = L.march(Lc, verbose=False, **Q)
    ctrls[Lc] = dict(f, nk=l2.NK_OF_L[Lc])
    np.savez(f'_best_L{Lc}.npz', psi=f['psi'], qs=f['qs'], qf=f['qf'])
    print(f'control march L={Lc}: {time.time() - t:.0f} s', flush=True)
m0 = ctrls[0]
fields = [('production-like (MG8 + material lift)', L.lowmg(m0)), ('collision-consistent shell field L=2', best)]
ne = L.grid.n
Qs = (best['qs'][:, :, 0] * L.area[:, None]).sum(0) * np.sqrt(4 * np.pi)
p_e = 0.8 * Qs / Qs.sum() + 0.2 / ne
st = L.sample_states(2000, seed=21, p_e=p_e)
w = st['w']
res = {}
# near-noise-free reference with the L=4 control and 4096 stratified samples, paired
L.lib_strat = True
l2.LIB.set_strat(1)
Ra = L.residuals([f for _, f in fields], st, 4096, ctrls[4], seed=31)
Rb = L.residuals([f for _, f in fields], st, 4096, ctrls[4], seed=32)
for j, (nm, _) in enumerate(fields):
    rr = np.sqrt(np.maximum(Ra['ctrl'][:, j] * Rb['ctrl'][:, j], 0))
    res[nm] = {'|r| (paired, 4096 strat, L4 control)': round(float((w * rr).sum() / Qs.sum()), 5),
               'pair noise floor': round(float(0.34 * (w * np.sqrt(Ra['var_ctrl'][:, j] / 4096)).sum() / Qs.sum()), 5)}
for strat in (0, 1):
    l2.LIB.set_strat(strat)
    for M in (4, 16, 64):
        for Lc in (None, 0, 2, 4):
            R = L.residuals([f for _, f in fields], st, M, ctrls[Lc if Lc is not None else 2], seed=41 + M)
            for j, (nm, _) in enumerate(fields):
                key = f'M={M} {"strat" if strat else "iid"} ' + ('plain' if Lc is None else f'control L={Lc}')
                v = R['plain'][:, j] if Lc is None else R['ctrl'][:, j]
                res[nm][key] = round(float((w * np.abs(v)).sum() / Qs.sum()), 5)
        print(f'strat {strat} M {M} done', flush=True)
json.dump(res, open('_noise_study.json', 'w'), indent=1)
for nm, d in res.items():
    print(nm)
    for k, v in d.items():
        print(f'   {k:45s} {v}')
