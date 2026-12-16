"""Analysis of gates/collided_g30.py: injected absolute weight of the residual r and of its
collision B r at the production add-back's states, overall, by coarse cell (cells.py), and
weighted by capture's coarse injection importance from the empirical linear model.

    python gates/collided_g30_analyze.py COLL.npz HYB_DUMP_001.npz [HPC_IID_PACK.npz]
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cells  # noqa: E402

c = np.load(sys.argv[1])
h = np.load(sys.argv[2])
sel = c['sel']
f = 1.0 / h['dens'][sel]
n_all = int(c['n_states'])
sc = n_all / len(sel)                       # states are a uniform subsample of the call's states
D, D2, BD = c['D1'], c['D2'], c['BD']
BDm = BD.mean(0)
cid = cells.index(c['x'], c['E'], np.zeros(len(sel), int))
rad = np.hypot(c['x'][:, 0], c['x'][:, 1])


def stat(mask, w=None):
    w = np.ones(len(sel)) if w is None else w
    a = (f * np.abs(D) * w)[mask].sum() * sc
    b = (f * np.abs(BDm) * w)[mask].sum() * sc
    nb = (f * np.abs(BD[0] - BD[1]) / 2 * w)[mask].sum() * sc     # noise of the mean of two
    nd = (f * np.abs(D - D2) / np.sqrt(2) * w)[mask].sum() * sc
    return a, b, nb, nd


a, b, nb, nd = stat(np.ones(len(sel), bool))
print(f'states {len(sel)} of {n_all}; injected |r| {a:.4g} (line noise {nd:.2g}), |B r| {b:.4g} '
      f'(noise {nb:.2g}), ratio {b / a:.3f}')
print('net r %.4g, net B r %.4g' % ((f * D).sum() * sc, (f * BDm).sum() * sc))
EB = ['<0.625', '0.625-4', '4-100', '100-1e4', '1e4-1e6', '>1e6']
print('%-10s %-6s %8s %8s %6s %5s' % ('band', 'zone', '|r|', '|Br|', 'ratio', 'n'))
for e in range(6):
    for zn, zm in (('fuel', rad < 0.4096), ('mod', rad >= 0.4096)):
        m = (c['E'] >= cells.E_EDGES[e]) & (c['E'] < cells.E_EDGES[e + 1]) & zm
        if m.sum() < 3:
            continue
        a_, b_, _, _ = stat(m)
        print('%-10s %-6s %8.4f %8.4f %6.3f %5d' % (EB[e], zn, a_, b_, b_ / max(a_, 1e-300), m.sum()))
if len(sys.argv) > 3:
    import hpc_control as hc
    import impulse_control as ic
    import openloop_model as om
    law = hc.runs_of(sys.argv[3])[0]
    M = om.fit(law)
    g = ic.impulse(M, T=120).mean(0)          # dR per unit injected weight, scattering-tag cells first
    w = np.abs(g[cid])
    a, b, _, _ = stat(np.ones(len(sel), bool), w)
    print(f'capture-importance weighted: |r| {a:.4g}, |B r| {b:.4g}, ratio {b / a:.3f}')
    for e in range(6):
        m = (c['E'] >= cells.E_EDGES[e]) & (c['E'] < cells.E_EDGES[e + 1])
        if m.sum() >= 3:
            a_, b_, _, _ = stat(m, w)
            print('   %-9s share of weighted |r| %.3f, ratio %.3f' % (EB[e], a_ / a, b_ / max(a_, 1e-300)))
