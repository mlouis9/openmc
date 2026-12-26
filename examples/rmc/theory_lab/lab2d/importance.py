"""Injected weight W and importance-weighted injected weight W^ (B ~ W W^) on the 2D pincell for the
production-like and the collision-consistent fields, noise-free and with M = 16 estimators."""
import json
import numpy as np
import lab2d as l2

L = l2.Lab2D()
resp = np.zeros((L.NS, L.grid.n))
resp[L.mat == 0, :] = L.sigc8[None, :]
imp = L.adjoint_march(resp)
np.save('_imp_c8.npy', imp)
print('importance: fuel rim/centre and moderator at a few energies')
for E in (1e6, 1e3, 36.6, 6.6, 1.0, 0.05):
    e = int(np.argmin(abs(L.grid.E - E)))
    print(f'  {L.grid.E[e]:.3g} eV', np.round(imp[[0, 7, 8, 15, 23], e], 4))
best = dict(np.load('_best_L2.npz'), L=2, nk=4)
m0 = dict(np.load('_best_L0.npz'), L=0, nk=1)
c4 = dict(np.load('_best_L4.npz'), L=4, nk=9)
F0 = L.lowmg(m0)
ne = L.grid.n
Qs = (best['qs'][:, :, 0] * L.area[:, None]).sum(0) * np.sqrt(4 * np.pi)
p_e = 0.8 * Qs / Qs.sum() + 0.2 / ne
st = L.sample_states(2000, seed=21, p_e=p_e)
w = st['w']
g = imp[np.searchsorted(L.rs, np.hypot(st['x'], st['y'])), st['e']]
l2.LIB.set_strat(1)
Ra = L.residuals([F0, best], st, 4096, c4, seed=31)
Rb = L.residuals([F0, best], st, 4096, c4, seed=32)
A16 = L.residuals([best, F0], st, 16, c4, seed=117)
B256 = L.residuals([F0], st, 256, c4, seed=757)
qf = L.local_value(best['qs'], st)
qF0 = L.local_value(F0['qs'], st)
Kps = L.local_value(L.emission(c4['psi']), st)
P16 = L.residuals([F0, best], st, 16, c4, seed=118)
est = {}
for j, nm in enumerate(['production-like', 'collision-consistent L=2']):
    est[f'{nm} |r| (paired 4096)'] = np.sqrt(np.maximum(Ra['ctrl'][:, j] * Rb['ctrl'][:, j], 0))
    est[f'{nm} M=16 plain (strat)'] = np.abs(P16['plain'][:, j])
    est[f'{nm} M=16 table control L=4'] = np.abs(P16['ctrl'][:, j])
    est[f'{nm} M=256 plain (strat)'] = np.abs(B256['plain'][:, 0]) if j == 0 else None
d = (A16['plain'][:, 0] + qf) - (A16['plain'][:, 1] + qF0)
pcB = B256['ctrl'][:, 0] - Kps + qF0
est['collision-consistent L=2 M=16 + line model + table-controlled Mg=256 mean'] = np.abs(d + pcB + Kps - qf)
out = {}
base_W = (w * est['production-like M=16 plain (strat)']).sum()
base_Wh = (w * g * est['production-like M=16 plain (strat)']).sum()
for k, v in est.items():
    if v is None:
        continue
    out[k] = dict(W=round(float((w * v).sum() / base_W), 4), What=round(float((w * g * v).sum() / base_Wh), 4))
    out[k]['B ratio (W What)'] = round(out[k]['W'] * out[k]['What'], 4)
    print(f'{k:75s} W {out[k]["W"]:.3f}  W^ {out[k]["What"]:.3f}  W W^ {out[k]["B ratio (W What)"]:.4f}')
json.dump(out, open('_importance.json', 'w'), indent=1)
