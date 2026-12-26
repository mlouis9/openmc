"""Does the sweep's self-scatter tolerance limit the collision-consistent field? (march with tol 1e-6)"""
import json, sys, time
import numpy as np
import lab2d as l2

case = sys.argv[1] if len(sys.argv) > 1 else 'g30'
kw = {} if case == 'g30' else dict(pitch=1.0, rf=0.35, enrich=0.20, moderator='sodium', taumax=10.0, segmax=0.6, nms=10)
L = l2.Lab2D(**kw)
Q = dict(nr=2, nph=3, npol=12, naz=24)
out = {}
fields = []
for tol, iters in ((2e-4, 6), (1e-6, 40)):
    t = time.time()
    f = L.march(2, verbose=False, tol=tol, iters=iters, **Q); f['nk'] = 4
    fields.append((f'tol {tol:g}', f))
    print(f'tol {tol}: {time.time() - t:.0f} s', flush=True)
ne = L.grid.n
Qs = (fields[0][1]['qs'][:, :, 0] * L.area[:, None]).sum(0) * np.sqrt(4 * np.pi)
p_e = 0.8 * Qs / Qs.sum() + 0.2 / ne
n = 2000 if case == 'g30' else 1000
M = 1024 if case == 'g30' else 512
st = L.sample_states(n, seed=21, p_e=p_e)
w = st['w']
cls = np.digitize(L.grid.E[st['e']], l2.PROD_GE) - 1
l2.LIB.set_strat(1)
for nm, f in fields:
    R1 = L.residuals([f], st, M, f, seed=3)
    R2 = L.residuals([f], st, M, f, seed=4)
    rr = np.sqrt(np.maximum(R1['ctrl'][:, 0] * R2['ctrl'][:, 0], 0))
    split = {('F' if fu else 'M') + lab: round(float((w * rr * ((st['fuel'] == fu) & (cls == c))).sum() / Qs.sum()), 5)
             for fu in (True, False) for c, lab in enumerate(l2.PROD_LAB)}
    out[nm] = dict(total=round(float((w * rr).sum() / Qs.sum()), 5),
                   floor=round(float(0.34 * (w * np.sqrt(R1['var_ctrl'][:, 0] / M)).sum() / Qs.sum()), 5), split=split)
    print(case, nm, json.dumps(out[nm]), flush=True)
