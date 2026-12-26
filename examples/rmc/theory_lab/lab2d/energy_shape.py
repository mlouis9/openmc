"""Energy resolution of the collision-consistent field: the field grid k times coarser than the physics
(below 100 keV), with the within-bin flux shape flat, narrow-resonance, material lift, or exact per shell."""
import json, sys, time
import numpy as np
import lab2d as l2

k = int(sys.argv[1]) if len(sys.argv) > 1 else 4
Lh = 2
Q = dict(nr=2, nph=3, npol=12, naz=24)
L = l2.Lab2D()
ne = L.grid.n
E = L.grid.E
t = time.time()
ref = L.march_blocks(Lh, np.arange(ne), np.ones((L.NS, ne)), **Q)
print(f'reference march {time.time() - t:.0f} s, {ref["sweeps"]} sweeps', flush=True)
fb = np.zeros(ne, int)
B = 0
i = 0
while i < ne:
    if E[i] < 1e5:
        fb[i:i + k] = B
        i += k
    else:
        fb[i] = B
        i += 1
    B += 1
fb = fb[:ne]
du = L.grid.du
p0 = ref['psi'][:, :, 0]
sig_e = 1.0 / (2 * L.RF)                       # escape cross section from the mean chord 4V/S = 2 RF
shapes = {'flat': np.broadcast_to(du, (L.NS, ne)).copy(),
          'NR': np.where(L.mat[:, None] == 0, du[None] / (L.sigt[0][None] + sig_e), du[None] / L.sigt[1][None]),
          'material lift': np.stack([((p0 * L.area[:, None])[L.mat == L.mat[s]]).sum(0) for s in range(L.NS)]),
          'exact per shell': np.maximum(p0, 1e-300)}
fields = [('full resolution (reference)', ref)]
for nm, sh in shapes.items():
    t = time.time()
    f = L.march_blocks(Lh, fb, sh, **Q)
    fields.append((f'{k}x coarser, {nm}', f))
    print(f'{nm}: {time.time() - t:.0f} s', flush=True)
Qs = (ref['qs'][:, :, 0] * L.area[:, None]).sum(0) * np.sqrt(4 * np.pi)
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
json.dump(out, open(f'_energy_shape_{k}.json', 'w'), indent=1)
