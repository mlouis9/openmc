"""Residual of candidate base fields on the 2D pincell: injected weight, class split, evaluator noise."""
import sys, time
import numpy as np
import lab2d as l2

L = l2.Lab2D()
ld = lambda k: dict(np.load(f'_m{k}.npz'), L=k, nk=l2.NK_OF_L[k])
m = {k: ld(k) for k in (0, 1, 2, 4)}
fields = [('MG8 + material lift, P0 (production-like)', L.lowmg(m[0])),
          ('MG8 + material lift, P1 per shell (cc_p1-like)', L.lowmg(m[0], p1=m[1])),
          ('collision-consistent shell field, L=0', m[0]),
          ('collision-consistent shell field, L=1', m[1]),
          ('collision-consistent shell field, L=2', m[2]),
          ('collision-consistent shell field, L=4', m[4])]
ctrl = m[4]
n = int(sys.argv[1]) if len(sys.argv) > 1 else 4000
Qs = (m[4]['qs'][:, :, 0] * L.area[:, None]).sum(0) * np.sqrt(4 * np.pi)       # scattering emission per bin
p_e = Qs / Qs.sum()
p_e = 0.8 * p_e + 0.2 / len(p_e)
st = L.sample_states(n, seed=11, p_e=p_e)
Qtot = Qs.sum()
t = time.time()
MB = int(sys.argv[2]) if len(sys.argv) > 2 else 256
R = L.residuals([f for _, f in fields], st, MB, ctrl, seed=3)
R2 = L.residuals([f for _, f in fields], st, MB, ctrl, seed=4)
R16 = L.residuals([f for _, f in fields], st, 16, ctrl, seed=5)
print(f'evaluated {n} states x {len(fields)} fields in {time.time() - t:.0f} s; total scattering emission {Qtot:.2f} per fission neutron')
w = st['w']
E = L.grid.E[st['e']]
cls = np.digitize(E, l2.PROD_GE) - 1
print('\ninjected weight per unit scattering emission, integral |r| (noise-free: controlled, 256 samples)')
print(f"{'field':50s} {'|r|/Qs':>7s} {'sqrt12':>7s} {'M16 ctrl':>8s} {'M16 plain':>9s} {'bias z':>7s}")
for j, (name, _) in enumerate(fields):
    a = (w * np.abs(R['ctrl'][:, j])).sum() / Qtot
    a2 = (w * np.sqrt(np.maximum(R['ctrl'][:, j] * R2['ctrl'][:, j], 0))).sum() / Qtot
    b = (w * np.abs(R16['ctrl'][:, j])).sum() / Qtot
    c = (w * np.abs(R16['plain'][:, j])).sum() / Qtot
    d = w * (R['plain'][:, j] - R['ctrl'][:, j])
    z = d.mean() / (d.std() / np.sqrt(n))
    print(f'{name:50s} {a:7.4f} {a2:7.4f} {b:8.4f} {c:9.4f} {z:7.2f}  noise(M) {(w * np.sqrt(R["var_ctrl"][:, j] / MB)).sum() / Qtot:.4f}')
print('\nclass split of the integral sqrt(r1 r2) (share of the production-like field total, per class)')
hdr = []
for f in (True, False):
    for c in range(len(l2.PROD_LAB)):
        hdr.append((('F' if f else 'M') + l2.PROD_LAB[c], (st['fuel'] == f) & (cls == c)))
rr = lambda j: np.sqrt(np.maximum(R['ctrl'][:, j] * R2['ctrl'][:, j], 0))
tot0 = (w * rr(0)).sum()
print(f"{'field':50s} " + ' '.join(f'{h:>6s}' for h, _ in hdr))
for j, (name, _) in enumerate(fields):
    print(f'{name:50s} ' + ' '.join(f'{(w * rr(j) * s).sum() / tot0:6.3f}' for _, s in hdr) + f'  total {(w * rr(j)).sum() / tot0:.3f}')
np.savez('_eval.npz', ctrl=R['ctrl'], plain=R['plain'], c16=R16['ctrl'], p16=R16['plain'], w=w, e=st['e'], fuel=st['fuel'],
         x=st['x'], y=st['y'], om=st['om'])
