"""E[r^2|z] of the nested estimator (line-level model = the production-like field's flux on the same line,
its kernel mean over Mg directions controlled by the table) at the ceiling sample, from two independent
evaluations; then the same importance-sampling identities as rva_ceiling for whole-importance scores."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '2')
import ctypes, json, sys
import numpy as np, lab2d as l2, rmc_vs_analog as rv
import rva_ceiling_lib as cl

NS = 40000
L, B, a, R, vA, F0, cc2, c4, imp, prep, adj = cl.setup()
out = {}
for nm, f in (('F0', F0), ('CC2', cc2)):
    st, pb, h1, G, r1, r2 = cl.sample(L, B, f, nm, NS, imp, adj)
    qf = L.local_value(f['qs'], st); qm = L.local_value(F0['qs'], st)
    Kps = L.local_value(L.emission(c4['psi']), st)
    l2.LIB.set_strat(1)
    res = {}
    for M, Mg in ((16, 64), (16, 256), (4, 256)):
        ests = []
        for rep in range(2):
            A = L.residuals([f, F0], st, M, c4, seed=300 + 10 * rep + M)
            d = (A['plain'][:, 0] + qf) - (A['plain'][:, 1] + qm)
            Bm = L.residuals([F0], st, Mg, c4, seed=700 + 10 * rep + Mg)
            pcB = Bm['ctrl'][:, 0] - Kps + qm
            ests.append(d + pcB + Kps - qf)
        E2 = 0.5 * (ests[0] ** 2 + ests[1] ** 2)
        res[f'M={M}, Mg={Mg}'] = cl.infos(L, B, st, pb, G, r1, r2, E2, prep[f'P_{nm}'], R, vA)
        print(nm, f'nested M={M} Mg={Mg}', {k: round(float(np.median(v)), 1) for k, v in res[f'M={M}, Mg={Mg}'].items()}, flush=True)
    out[nm] = res
json.dump(out, open('_rva_nested.json', 'w'), indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else o)
