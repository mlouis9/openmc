"""Lab: which part of the isotropic field's error limits prod-like + P1? Replace the isotropic
part by the exact one cell-wise in subsets (fuel, rim cells, near-fuel moderator, far moderator)."""
import os
import sys, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))   # theory_lab
from rmc_lab.angular import AngularSlab, LowOrderAng, PRESETS2
t0 = time.time()
L = AngularSlab(PRESETS2['g30slab'])
q, kinf = L.fission_source(); Q, C = L.forward(q)
resp = L.responses()
R_C = float((C * resp['U238 capture, fuel']).sum()); R_P = float((C * resp['nu-fission (production)']).sum())
RATIO = R_C / R_P
H = np.array([(resp['U238 capture, fuel'] - RATIO * resp['nu-fission (production)']) / R_P])
g, Kg = L.adjoint(H); M, _ = L.adjoint(H * H + 2 * H * Kg)
nu, _ = L.adjoint(np.ones_like(H[:1])); nu = nu[0]
Nm = L.Nm
Pl = np.polynomial.legendre.legvander(L.mu, Nm - 1); Qb, _ = np.linalg.qr(Pl)
if Qb[:, 0].sum() < 0: Qb = -Qb
proj = lambda A, Lm: (A @ Qb[:, :Lm + 1]) @ Qb[:, :Lm + 1].T
nf, nm = len(L.fuel), len(L.mod)
pairs = np.concatenate([[0, 0, 0, 1, 1, 2, 2], 3 + np.arange(nm) // 2])
prod = LowOrderAng(L, Q, C, q, weighting='P0', regions=pairs, lift='region')
def region_moments(Lmax):
    hi = proj(Q, Lmax) - proj(Q, 0); out = np.zeros_like(hi)
    for Rr in np.unique(pairs):
        cells = np.nonzero(pairs == Rr)[0]; tot = hi[cells].sum(0); V = L.V[cells]
        out[cells] = tot[None] * (V / V.sum())[:, None, None]
    return out
P1r = region_moments(1)
iso_exact = proj(Q, 0)
def evaluate(name, Q0):
    r = q + L.apply_B(Q0) - Q0; nr = float(np.abs(r).sum())
    dR = float((r * g[0]).sum())
    vA = (float((q * M[0]).sum())) / RATIO ** 2
    vR = (nr * float((np.abs(r) * M[0]).sum()) - dR ** 2) / RATIO ** 2
    cA, cR = float((q * nu).sum()), float((np.abs(r) * nu).sum()) / nr
    print(f'{name:58s} |r|_1 {nr:.3f}  vR {vR:.4f}  FOM0 {vA*cA/(vR*cR):7.1f}', flush=True)
cells = {'fuel (all 7)': L.fuel, 'fuel rim 3 cells': L.fuel[-3:], 'fuel inner 4': L.fuel[:4],
         'moderator near (4 cells)': L.mod[:4], 'moderator near 8': L.mod[:8], 'moderator far 8': L.mod[8:],
         'moderator (all)': L.mod}
evaluate('prod-like + P1 region', prod.Q0 + P1r)
evaluate('iso exact + P1 region', iso_exact + P1r)
for cn, cs in cells.items():
    Q0 = prod.Q0.copy(); Q0[cs] = iso_exact[cs]
    evaluate(f'prod-like, iso exact in {cn}, + P1 region', Q0 + P1r)
# energy-only vs space-only: merged regions but each cell gets its own exact energy shape scaled to the region total
Qi = Q.sum(-1)
for cn, cs in {'all': np.arange(L.Nc)}.items():
    Q0 = prod.Q0.copy()
    # same region-group totals as prod, but cellwise exact energy shape within group (lift per cell)
    gi = prod.gi
    Q0i = prod.Q0.sum(-1)
    new = np.zeros_like(Q0i)
    for c in range(L.Nc):
        for gg in range(prod.G):
            sel = gi == gg
            tot = Q0i[c, sel].sum()
            shp = Qi[c, sel]; s = shp.sum()
            new[c, sel] = tot * shp / s if s > 0 else 0
    Q0n = np.repeat(new[:, :, None] / Nm, Nm, axis=2)
    evaluate('prod-like totals, cell-wise exact lift (energy shape), + P1', Q0n + P1r)
    # cell-wise exact group totals, region lift
    lam = prod.Q0.sum(-1) / np.maximum(np.array([[prod.Q0.sum(-1)[c, gi == gg].sum() for gg in range(prod.G)] for c in range(L.Nc)])[:, gi], 1e-300)
    tot_c = np.array([[Qi[c, gi == gg].sum() for gg in range(prod.G)] for c in range(L.Nc)])
    Q0t = np.repeat((tot_c[:, gi] * lam)[:, :, None] / Nm, Nm, axis=2)
    evaluate('cell-wise exact group totals, region lift, + P1', Q0t + P1r)
print(f'({time.time()-t0:.0f} s)')
