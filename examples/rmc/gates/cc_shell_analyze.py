"""Analysis of gates/cc_shell_gate.py: the collision-consistent field's residual against production's.

    python3 gates/cc_shell_analyze.py CC_OUT.npz HYB_DUMP.npz [...pairs]

Weights f = 1/dens of each state (the add-back dump of the same call), so sums are in production's
measure of injected weight. Paired magnitudes sqrt(max(a1 a2, 0)) use the two independent evaluations
(noise-free up to the pair floor). Classes: fuel / moderator x field group.

Prediction (stated before the run, Collision-Consistent Field report): sum f|r_cc,shell| / sum f|r_prod|
= 0.25-0.5 overall; fuel 4 eV-5.5 keV below 0.3; the per-direction variance of the shell control,
var(kappa(psi - Pi psi)) / var(kappa psi), 0.3-0.6 in the moderator.
"""
import sys

import numpy as np

GE = [1e-5, 0.058, 0.625, 4.0, 5530.0, 821000.0, 2e7]
LAB = ['th', 'ep1', 'ep2', 'epi', 'mid', 'fast']
RF = 0.4096
args = sys.argv[1:]
rows = []
for k in range(0, len(args), 2):
    z = np.load(args[k])
    hd = np.load(args[k + 1])
    f = 1.0 / hd['dens'][z['sel']]
    rows.append(dict(z=z, f=f))
cat = lambda key: np.concatenate([r['z'][key] for r in rows], axis=-1)
f = np.concatenate([r['f'] for r in rows])
x, E = np.concatenate([r['z']['x'] for r in rows]), cat('E')
D1, D2 = cat('D1'), cat('D2')
KA, KS, KR = cat('KA'), cat('KS'), cat('KR')
VA, VS, VR = cat('VA'), cat('VS'), cat('VR')
pair = lambda a, b: np.sqrt(np.maximum(a * b, 0))
rp = pair(D1, D2)
rs = pair(KA[0] - KS[0], KA[1] - KS[1])
rr = pair(KA[0] - KR[0], KA[1] - KR[1])
ka = pair(KA[0], KA[1])
fuel = np.hypot(x[:, 0], x[:, 1]) < RF
# mixed representation (round 21): shells in the fuel, the field's regions in the moderator. The
# residual at a state is K(I - Pi) psi at the state's own point, so it takes the projection of the
# state's own material: per state the shell value in the fuel and the region value elsewhere
KM = np.where(fuel[None, None, :], KS, KR) if KS.ndim == 3 else np.where(fuel[None, :], KS, KR)
rmix = pair(KA[0] - KM[0], KA[1] - KM[1])
cls = np.digitize(E, GE) - 1
print(f'{len(f)} states')
print(f"{'class':12s} {'share':>6s} {'|r_prod|':>9s} {'shell/prod':>10s} {'region/prod':>11s} {'mixed/prod':>10s} {'|Kpsi|/prod':>11s} "
      f"{'ctrl var shell':>14s} {'ctrl var reg':>12s}")
tot = (f * rp).sum()
for nm, s in [(('F' if fu else 'M') + LAB[c], (fuel == fu) & (cls == c)) for fu in (True, False) for c in range(6)] + \
        [('ALL', np.ones(len(f), bool))]:
    if s.sum() < 3:
        continue
    ws = f[s]
    a = (ws * rp[s]).sum()
    vA = np.maximum(VA[:, s] - KA[:, s] ** 2, 0).mean(0)
    vS = np.maximum(VS[:, s] - (KA[:, s] - KS[:, s]) ** 2, 0).mean(0)
    vR = np.maximum(VR[:, s] - (KA[:, s] - KR[:, s]) ** 2, 0).mean(0)
    print(f'{nm:12s} {a / tot:6.3f} {a:9.3e} {(ws * rs[s]).sum() / a:10.3f} {(ws * rr[s]).sum() / a:11.3f} '
          f'{(ws * rmix[s]).sum() / a:10.3f} '
          f'{(ws * ka[s]).sum() / a:11.2f} {(ws * vS).sum() / (ws * vA).sum():14.3f} {(ws * vR).sum() / (ws * vA).sum():12.3f}')
