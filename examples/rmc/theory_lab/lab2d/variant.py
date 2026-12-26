"""One shell-field variant: lab geometry, march quadrature, L; evaluate |r|/Qs with paired estimates."""
import json, sys, time
import numpy as np
import lab2d as l2

cfg = dict(nfs=8, nms=16, L=2, nr=2, nph=2, npol=6, naz=12, n=2000, M=1024, segmax=0.4, taumax=14.0)
cfg.update(json.loads(sys.argv[1]) if len(sys.argv) > 1 else {})
L = l2.Lab2D(nfs=cfg['nfs'], nms=cfg['nms'], segmax=cfg['segmax'], taumax=cfg['taumax'])
t = time.time()
f = L.march(cfg['L'], nr=cfg['nr'], nph=cfg['nph'], npol=cfg['npol'], naz=cfg['naz'], verbose=False)
f.update(nk=l2.NK_OF_L[cfg['L']])
tm = time.time() - t
f0 = L.march(0, verbose=False) if cfg.get('with_mg') else None
fields = [f] + ([L.lowmg(dict(f0, nk=1))] if f0 is not None else [])
Qs = (f['qs'][:, :, 0] * L.area[:, None]).sum(0) * np.sqrt(4 * np.pi)
p_e = 0.8 * Qs / Qs.sum() + 0.2 / len(Qs)
st = L.sample_states(cfg['n'], seed=11, p_e=p_e)
R1 = L.residuals(fields, st, cfg['M'], f, seed=3)
R2 = L.residuals(fields, st, cfg['M'], f, seed=4)
R16 = L.residuals(fields, st, 16, f, seed=5)
if cfg.get('save'):
    np.savez(cfg['save'], psi=f['psi'], qs=f['qs'], qf=f['qf'], rs=L.rs)
w = st['w']
cls = np.digitize(L.grid.E[st['e']], l2.PROD_GE) - 1
out = dict(cfg=cfg, march_s=tm)
for j in range(len(fields)):
    rr = np.sqrt(np.maximum(R1['ctrl'][:, j] * R2['ctrl'][:, j], 0))
    tot = (w * rr).sum() / Qs.sum()
    split = {}
    for fu in (True, False):
        for c, lab in enumerate(l2.PROD_LAB):
            s = (st['fuel'] == fu) & (cls == c)
            split[('F' if fu else 'M') + lab] = round(float((w * rr * s).sum() / Qs.sum()), 5)
    floor = 0.34 * (w * np.sqrt(R1['var_ctrl'][:, j] / cfg['M'])).sum() / Qs.sum()
    m16c = (w * np.abs(R16['ctrl'][:, j])).sum() / Qs.sum()
    m16p = (w * np.abs(R16['plain'][:, j])).sum() / Qs.sum()
    out[f'field{j}'] = dict(total=round(float(tot), 5), pair_noise_floor=round(float(floor), 5),
                            M16_ctrl=round(float(m16c), 5), M16_plain=round(float(m16p), 5), split=split)
print(json.dumps(out))
