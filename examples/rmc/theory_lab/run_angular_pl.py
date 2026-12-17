"""Laboratory v2: angular floors. What does a field with angular moments buy?

    PYTHONPATH=. python3 run_angular_pl.py [preset] [out.json]

Fields compared (all isotropic parts as in run_angular.py):
  P_L exact      the exact emission projected on Legendre orders 0..L in mu, per cell and fine energy
                 (L = 0 is the exact isotropic field): the floor of any P_L field;
  prod-like+P1   the production-like isotropic field plus the region-averaged first moment on the fine
                 energy grid (what production's current-carrying field cc_p1 stores: q1 per region and
                 sub-bin), flat in space within each region;
  prod-like+P2   the same with the second moment added;
  P0 exact + P1 (region), EQ-merged + P1 (region): separate the spatial averaging of the moment from
                 the isotropic field's own error.
For each: |r|_1, mass split, same-point gates, and the variance law for capture per neutron produced.
"""
import json
import os
import sys
import time

import numpy as np

from rmc_lab.angular import AngularSlab, LowOrderAng, PRESETS2, CASMO8
from rmc_lab import angular_diag as dg

preset = sys.argv[1] if len(sys.argv) > 1 else "g30slab"
out_path = sys.argv[2] if len(sys.argv) > 2 else f"_cache/angular_pl_{preset}.json"
os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
t0 = time.time()
L = AngularSlab(PRESETS2[preset])
q, kinf = L.fission_source()
Q, C = L.forward(q)
resp = L.responses()
R_C = float((C * resp["U238 capture, fuel"]).sum())
R_P = float((C * resp["nu-fission (production)"]).sum())
RATIO = R_C / R_P
H = np.array([(resp["U238 capture, fuel"] - RATIO * resp["nu-fission (production)"]) / R_P,
              resp["U238 capture, fuel"]])
names = ["capture per production (ratio)", "U238 capture, fuel"]
g, Kg = L.adjoint(H)
M, _ = L.adjoint(H * H + 2 * H * Kg)
nu, _ = L.adjoint(np.ones_like(H[:1]))
nu = nu[0]
Gam = np.maximum(L.pmap(H * H + 2 * H * Kg + L.kmap(g * g)) - g * g, 0.0)
Rv = [float((q * g[j]).sum()) for j in range(len(names))]
print(f"lattice and importances ({time.time() - t0:.0f} s)", flush=True)

Nm = L.Nm
Pl = np.polynomial.legendre.legvander(L.mu, Nm - 1)
Qb, _ = np.linalg.qr(Pl)                       # discrete orthonormal Legendre basis on the mu bins
if Qb[:, 0].sum() < 0:
    Qb = -Qb


def project(A, Lmax):
    """Projection of A (..., Nm) on Legendre orders 0..Lmax."""
    B = Qb[:, :Lmax + 1]
    return (A @ B) @ B.T


nf, nm = len(L.fuel), len(L.mod)
pairs = np.concatenate([[0, 0, 0, 1, 1, 2, 2][:nf], 3 + np.arange(nm) // 2])
prod = LowOrderAng(L, Q, C, q, weighting="P0", regions=pairs, lift="region")


def region_moments(Lmax):
    """Region-averaged angular moments 1..Lmax of the exact emission on the fine energy grid,
    distributed flat (proportional to volume) within each region."""
    hi = project(Q, Lmax) - project(Q, 0)                     # (Nc, Ne, Nm), orders 1..Lmax
    out = np.zeros_like(hi)
    for R in np.unique(pairs):
        cells = np.nonzero(pairs == R)[0]
        tot = hi[cells].sum(0)
        V = L.V[cells]
        out[cells] = tot[None] * (V / V.sum())[:, None, None]
    return out


FIELDS = {f"P{Lm} exact": project(Q, Lm) for Lm in (0, 1, 2, 3)}
FIELDS["prod-like (P0)"] = prod.Q0
FIELDS["prod-like + P1 (region)"] = prod.Q0 + region_moments(1)
FIELDS["prod-like + P2 (region)"] = prod.Q0 + region_moments(2)
FIELDS["P0 exact + P1 (region)"] = project(Q, 0) + region_moments(1)
eqm = LowOrderAng(L, Q, C, q, weighting="EQ", regions=pairs, lift="region")
FIELDS["EQ-merged + P1 (region)"] = eqm.Q0 + region_moments(1)
FIELDS["EQ-merged (P0)"] = eqm.Q0
res = dict(preset=preset, k_inf=kinf, capture_per_production=RATIO, fields={})
for fname, Q0 in FIELDS.items():
    r = q + L.apply_B(Q0) - Q0
    nr = float(np.abs(r).sum())
    Qabs, _ = L.forward(np.abs(r))
    rows = {}
    for j, n in enumerate(names):
        Rn = RATIO if j == 0 else abs(Rv[j])
        dR = float((r * g[j]).sum())
        vA = (float((q * M[j]).sum()) - Rv[j] ** 2) / Rn ** 2
        vR = (nr * float((np.abs(r) * M[j]).sum()) - dR * dR) / Rn ** 2
        inj = (nr * float((np.abs(r) * g[j] ** 2).sum()) - dR * dR) / Rn ** 2
        cA, cR = float((q * nu).sum()), float((np.abs(r) * nu).sum()) / nr
        rows[n] = dict(vA=vA, vR=vR, vR_inj=inj, vR_tr=nr * float((Qabs * Gam[j]).sum()) / Rn ** 2,
                       fom0=vA * cA / (vR * cR), cR_over_cA=cR / cA)
    sp = dg.samepoint(L, r)
    inj_res, inj_tot = dg.injection_moment(L, r, g[0], V=np.maximum(M[0] - g[0] ** 2, 0.0))
    res["fields"][fname] = dict(norm_r=nr, rows=rows,
                                mass={f"{'fuel' if k[0] == 0 else 'mod'} {CASMO8[k[1] + 1]:g}-{CASMO8[k[1]]:g}": v
                                      for k, v in dg.mass_split(L, r).items()},
                                samepoint={f"{'fuel' if k[0] == 0 else 'mod'} {CASMO8[k[1] + 1]:g}-{CASMO8[k[1]]:g}": v
                                           for k, v in sp.items()},
                                pairing=inj_tot)
    rr = rows[names[0]]
    print(f"{fname:26s} |r|_1 {nr:.3f}  ratio: vR {rr['vR']:.4f} (inj {rr['vR_inj']:.4f}, tr {rr['vR_tr']:.4f}) "
          f"FOM0 {rr['fom0']:.1f}  pair(annihilate) {inj_tot['gain_total_coupled_lethargy']:.2f} ({time.time() - t0:.0f} s)",
          flush=True)
with open(out_path, "w") as fh:
    json.dump(res, fh, indent=1)
print("wrote", out_path)
