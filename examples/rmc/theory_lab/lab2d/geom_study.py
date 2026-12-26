"""Generality of the collision-consistent field: other lattices (production-like vs CC shell field L=2)."""
import json, sys, time
import numpy as np
import lab2d as l2

cases = {'graphite pitch 2.0': dict(pitch=2.0), 'graphite pitch 4.5': dict(pitch=4.5),
         'sodium fast pin (pitch 1.0, rf 0.35, 20%)': dict(pitch=1.0, rf=0.35, enrich=0.20, moderator='sodium',
                                                           taumax=10.0, segmax=0.6, nms=10),
         'graphite 3.0, fuel with Pu-240 (2% of U)': dict(pu240=0.02)}
pick = sys.argv[1:] or list(cases)
Q = dict(nr=2, nph=3, npol=12, naz=24)
out = {}
NEV = int(__import__('os').environ.get('GEOM_M', '2048'))
NST = int(__import__('os').environ.get('GEOM_N', '2000'))
for nm in pick:
    t = time.time()
    L = l2.Lab2D(**cases[nm])
    f2 = L.march(2, verbose=False, **Q); f2['nk'] = 4
    f0 = L.march(0, verbose=False, **Q); f0['nk'] = 1
    F0 = L.lowmg(f0)
    ne = L.grid.n
    Qs = (f2['qs'][:, :, 0] * L.area[:, None]).sum(0) * np.sqrt(4 * np.pi)
    p_e = 0.8 * Qs / Qs.sum() + 0.2 / ne
    st = L.sample_states(NST, seed=21, p_e=p_e)
    w = st['w']
    cls = np.digitize(L.grid.E[st['e']], l2.PROD_GE) - 1
    l2.LIB.set_strat(1)
    Ra = L.residuals([F0, f0, f2], st, NEV, f2, seed=31)
    Rb = L.residuals([F0, f0, f2], st, NEV, f2, seed=32)
    res = {'fission emission 1; scattering emission per fission neutron': round(float(Qs.sum()), 2)}
    for j, fn in enumerate(['production-like', 'CC L=0', 'CC L=2']):
        rr = np.sqrt(np.maximum(Ra['ctrl'][:, j] * Rb['ctrl'][:, j], 0))
        res[fn] = dict(total=round(float((w * rr).sum() / Qs.sum()), 5),
                       floor=round(float(0.34 * (w * np.sqrt(Ra['var_ctrl'][:, j] / NEV)).sum() / Qs.sum()), 5),
                       split={('F' if fu else 'M') + lab: round(float((w * rr * ((st['fuel'] == fu) & (cls == c))).sum() / Qs.sum()), 5)
                              for fu in (True, False) for c, lab in enumerate(l2.PROD_LAB)})
    res['seconds'] = round(time.time() - t)
    out[nm] = res
    print(nm, json.dumps(res), flush=True)
json.dump(out, open('_geom_' + '_'.join(str(i) for i in range(len(pick))) + '.json', 'w'), indent=1)
