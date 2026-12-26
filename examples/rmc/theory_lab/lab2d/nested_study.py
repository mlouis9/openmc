"""Nested control on the 2D pincell: a line-level model (the production-like field's flux along the same
line, as production's lattice control) with its kernel mean estimated by Mg further directions, either
plainly (production) or with the shell flux table as a second control with an exact mean."""
import json
import numpy as np
import lab2d as l2

L = l2.Lab2D()
best = dict(np.load('_best_L2.npz'), L=2, nk=4)
m0 = dict(np.load('_best_L0.npz'), L=0, nk=1)
c4 = dict(np.load('_best_L4.npz'), L=4, nk=9)
F0 = L.lowmg(m0)
ne = L.grid.n
Qs = (best['qs'][:, :, 0] * L.area[:, None]).sum(0) * np.sqrt(4 * np.pi)
p_e = 0.8 * Qs / Qs.sum() + 0.2 / ne
st = L.sample_states(2000, seed=21, p_e=p_e)
w = st['w']
l2.LIB.set_strat(1)
qf = L.local_value(best['qs'], st)
Kps = L.local_value(L.emission(c4['psi']), st)
ref = json.load(open('_noise_study.json'))['collision-consistent shell field L=2']['|r| (paired, 4096 strat, L4 control)']
out = {'|r| reference': ref}
for M in (4, 16):
    A = L.residuals([best, F0], st, M, c4, seed=101 + M)
    plA = A['plain'] + np.stack([qf, L.local_value(F0['qs'], st)], -1)        # raw mean scores (K psi estimates)
    d = plA[:, 0] - plA[:, 1]
    vd = np.maximum(A['var_plain'][:, 0] + A['var_plain'][:, 1], 0)            # not the covariance: report via E|.| only
    out[f'M={M} plain'] = float((w * np.abs(plA[:, 0] - qf)).sum() / Qs.sum())
    out[f'M={M} first term only (model exact mean)'] = None
    for Mg in (16, 64, 256, 1024):
        B = L.residuals([F0], st, Mg, c4, seed=501 + Mg)
        plB = B['plain'][:, 0] + L.local_value(F0['qs'], st)
        pcB = B['ctrl'][:, 0] - Kps + L.local_value(F0['qs'], st)               # mean of k(psi_m - psi_s)
        r_prod = d + plB - qf                                                     # lattice-like, plain mean
        r_tab = d + pcB + Kps - qf                                                # lattice-like + table
        out[f'M={M} model, Mg={Mg} plain mean'] = float((w * np.abs(r_prod)).sum() / Qs.sum())
        out[f'M={M} model, Mg={Mg} table-controlled mean'] = float((w * np.abs(r_tab)).sum() / Qs.sum())
    # the first term alone with the model's exact mean (Mg -> infinity): use a 4096-sample controlled mean
    B = L.residuals([F0], st, 4096, c4, seed=999)
    r_inf = d + (B['ctrl'][:, 0] - Kps + L.local_value(F0['qs'], st)) + Kps - qf
    out[f'M={M} first term only (model exact mean)'] = float((w * np.abs(r_inf)).sum() / Qs.sum())
    print(json.dumps({k: (round(v, 5) if v is not None else v) for k, v in out.items()}, indent=1), flush=True)
json.dump(out, open('_nested.json', 'w'), indent=1)
