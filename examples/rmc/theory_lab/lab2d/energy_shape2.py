"""Energy resolution, second set: in-bin flux shapes from the collision density (NR, no escape term) and NR
with a radius-dependent escape cross section, field grid 4x coarser than the physics below 100 keV."""
import json, time
import numpy as np
import lab2d as l2

k = 4
Q = dict(nr=2, nph=3, npol=12, naz=24)
L = l2.Lab2D()
ne = L.grid.n
E = L.grid.E
fb = np.zeros(ne, int); B = 0; i = 0
while i < ne:
    if E[i] < 1e5:
        fb[i:i + k] = B; i += k
    else:
        fb[i] = B; i += 1
    B += 1
du = L.grid.du
rc = 0.5 * (L.rin + L.rs)
ph = np.linspace(0, 2 * np.pi, 721)[:-1]
dbar = np.array([np.mean(-r * np.cos(ph) + np.sqrt(np.maximum(L.RF ** 2 - (r * np.sin(ph)) ** 2, 0))) if r < L.RF else 1.0
                 for r in rc])
sig_e_r = np.where(L.mat == 0, 1.0 / np.maximum(dbar, 1e-3) * 0.5, 0.0)   # 3D directions: mean planar distance / (pi/4)
shapes = {'collision density (NR, no escape)': np.where(L.mat[:, None] == 0, du[None] / L.sigt[0][None], du[None] / L.sigt[1][None]),
          'NR, radius-dependent escape': np.where(L.mat[:, None] == 0, du[None] / (L.sigt[0][None] + sig_e_r[:, None]),
                                                   du[None] / L.sigt[1][None])}
ref = None
fields = []
for nm, sh in shapes.items():
    t = time.time()
    f = L.march_blocks(2, fb, sh, **Q)
    fields.append((nm, f))
    print(f'{nm}: {time.time() - t:.0f} s', flush=True)
Qs = (fields[0][1]['qs'][:, :, 0] * L.area[:, None]).sum(0) * np.sqrt(4 * np.pi)
p_e = 0.8 * Qs / Qs.sum() + 0.2 / ne
st = L.sample_states(2000, seed=11, p_e=p_e)
w = st['w']
cls = np.digitize(E[st['e']], l2.PROD_GE) - 1
out = {}
for nm, f in fields:
    R1 = L.residuals([f], st, 1024, f, seed=3)
    R2 = L.residuals([f], st, 1024, f, seed=4)
    rr = np.sqrt(np.maximum(R1['ctrl'][:, 0] * R2['ctrl'][:, 0], 0))
    split = {('F' if fu else 'M') + lab: round(float((w * rr * ((st['fuel'] == fu) & (cls == c))).sum() / Qs.sum()), 5)
             for fu in (True, False) for c, lab in enumerate(l2.PROD_LAB)}
    out[nm] = dict(total=round(float((w * rr).sum() / Qs.sum()), 5), split=split)
    print(nm, json.dumps(out[nm]), flush=True)
json.dump(out, open('_energy_shape2.json', 'w'), indent=1)
