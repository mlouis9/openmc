"""Laboratory v2 study: does an angle-resolved slab with production physics reproduce the
production residual's split, and what do the production gates miss?

    PYTHONPATH=. python3 run_angular.py [preset] [out.json]

Builds the angular lattice (rmc_lab/angular.py), solves it exactly, builds five consistent
CASMO-8 fields, and for each one computes the variance-law quantities and the diagnostics
of gates/samepoint_pairing.py and gates/collided_g30.py (rmc_lab/angular_diag.py), with
both the exact importance and a production-like 84-cell coarse projection of it.
Runtime about 4 minutes on one core; memory under 2 GB.
"""
import json
import os
import sys
import time

import numpy as np

from rmc_lab.angular import AngularSlab, LowOrderAng, PRESETS2, CASMO8
from rmc_lab import angular_diag as dg

preset = sys.argv[1] if len(sys.argv) > 1 else "g30slab"
out_path = sys.argv[2] if len(sys.argv) > 2 else f"_cache/angular_{preset}.json"
os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
t0 = time.time()
L = AngularSlab(PRESETS2[preset])
q, kinf = L.fission_source()
Q, C = L.forward(q)
print(f"lattice {preset}: Nc {L.Nc}, Ne {L.grid.n}, Nm {L.Nm}, k_inf {kinf:.4f} ({time.time() - t0:.0f} s)", flush=True)

fp_err = float(np.abs(Q - q - L.apply_B(Q)).sum() / Q.sum())
assert fp_err < 1e-12, fp_err

# ---------------------------------------------------------------- importances (field-free)
resp = L.responses()
# capture per neutron produced (how production reports capture): score (h_C - R h_P)/P,
# whose mean is zero and whose variance is the delta-method variance of the ratio C/P
R_C = float((C * resp["U238 capture, fuel"]).sum())
R_P = float((C * resp["nu-fission (production)"]).sum())
resp["capture per production (ratio)"] = (resp["U238 capture, fuel"] - R_C / R_P * resp["nu-fission (production)"]) / R_P
names = list(resp)
H = np.array([resp[n] for n in names])
g, Kg = L.adjoint(H)
M, _ = L.adjoint(H * H + 2 * H * Kg)
nu, _ = L.adjoint(np.ones_like(H[:1]))
nu = nu[0]
Gam = np.maximum(L.pmap(H * H + 2 * H * Kg + L.kmap(g * g)) - g * g, 0.0)
R = {n: float((q * g[j]).sum()) for j, n in enumerate(names)}
fa_err = max(abs(R[n] - float((C * H[j]).sum())) / max(abs(float((C * resp["U238 capture, fuel"]).sum())), 1e-300)
             for j, n in enumerate(names))
assert fa_err < 1e-10, fa_err
print(f"checks: fixed point {fp_err:.1e}, forward-adjoint {fa_err:.1e}", flush=True)
jc, jp = names.index("U238 capture, fuel"), names.index("nu-fission (production)")
g_ratio = g[names.index("capture per production (ratio)")]               # capture per production
RATIO = R_C / R_P
print(f"importances ({time.time() - t0:.0f} s)", flush=True)

# ---------------------------------------------------------------- fields
nf, nm = len(L.fuel), len(L.mod)
pairs = np.concatenate([[0, 0, 0, 1, 1, 2, 2][:nf], 3 + np.arange(nm) // 2])
two = np.where(np.arange(L.Nc) < nf, 0, 1)
VARIANTS = {
    "iso-exact": dict(weighting="EQ", regions=None, lift="region"),
    "EQ-merged": dict(weighting="EQ", regions=pairs, lift="region"),
    "P0-cells": dict(weighting="P0", regions=None, lift="region"),
    "prod-like": dict(weighting="P0", regions=pairs, lift="region"),
    "coarse": dict(weighting="EQ", regions=two, lift="material"),
}
GNAMES = [f"{CASMO8[i + 1]:g}-{CASMO8[i]:g} eV" for i in range(len(CASMO8) - 1)]


def key(k):
    m, gg = k
    return f"{'fuel' if m == 0 else 'mod'} {GNAMES[gg]}"


result = dict(preset=preset, k_inf=kinf, capture_per_production=RATIO, check_fixed_point=fp_err, check_fwd_adj=fa_err, Nc=L.Nc, Ne=L.grid.n, Nm=L.Nm, K=L.K,
              x_edges=L.x_edges.tolist(), groups=GNAMES, responses=R, variants={})
for vname, kw in VARIANTS.items():
    lo = LowOrderAng(L, Q, C, q, **kw)
    r = lo.residual(q)
    nr = float(np.abs(r).sum())
    v = dict(label=lo.label, weak_err=lo.weak_err, norm_r=nr, rho_r=nr / float(Q.sum()),
             N_em=float(Q.sum() / q.sum()), scatter_rel=nr / float(np.abs(L.apply_B(lo.Q0)).sum()))
    # variance law per response (theory.analyze formulas, exact)
    Qabs, _ = L.forward(np.abs(r))
    rows = {}
    for j, n in enumerate(names):
        Rn = RATIO if n.startswith("capture per production") else abs(R[n])
        dR = float((r * g[j]).sum())
        vA = (float((q * M[j]).sum()) - R[n] ** 2) / Rn ** 2   # R[n] = 0 for the ratio score
        vR = (nr * float((np.abs(r) * M[j]).sum()) - dR * dR) / Rn ** 2
        inj = (nr * float((np.abs(r) * g[j] ** 2).sum()) - dR * dR) / Rn ** 2
        cA, cR = float((q * nu).sum()), float((np.abs(r) * nu).sum()) / nr
        rows[n] = dict(delta=dR / Rn, eps=float((np.abs(r) * np.abs(g[j])).sum()) / Rn, vA=vA, vR=vR,
                       vR_inj=inj, vR_tr=nr * float((Qabs * Gam[j]).sum()) / Rn ** 2,
                       fom0=vA * cA / (vR * cR), cA=cA, cR=cR)
    v["rows"] = rows
    v["mass"] = {key(k): val for k, val in dg.mass_split(L, r).items()}
    v["samepoint"] = {key(k): val for k, val in dg.samepoint(L, r).items()}
    jr = names.index("capture per production (ratio)")
    imps = {"capture (exact)": (g[jc], M[jc] - g[jc] ** 2),
            "capture (coarse 42-cell)": (dg.coarse_project(L, r, g[jc]), None),
            "capture per production (exact)": (g_ratio, M[jr] - g_ratio ** 2),
            "capture per production (coarse)": (dg.coarse_project(L, r, g_ratio), None)}
    v["injection"] = {}
    for iname, (gi_, Vi) in imps.items():
        res, tot = dg.injection_moment(L, r, gi_, V=None if Vi is None else np.maximum(Vi, 0.0))
        v["injection"][iname] = dict(total=tot, classes={key(k): val for k, val in res.items()})
    v["collided"] = {(key(k) if isinstance(k, tuple) else k): val for k, val in dg.collided_ratio(L, r).items()}
    result["variants"][vname] = v
    np.savez_compressed(f"_cache/angular_{preset}_{vname}.npz", r=r.astype(np.float32))
    print(f"{vname:10s} {lo.label:22s} |r|_1 {nr:.3f} rho_r {v['rho_r']:.4f} weak {lo.weak_err:.1e} "
          f"capture FOM0 {rows['U238 capture, fuel']['fom0']:.2f} ({time.time() - t0:.0f} s)", flush=True)

np.savez_compressed(f"_cache/angular_{preset}_truth.npz", Q=Q.astype(np.float32), q=q.astype(np.float32),
                    gc=g[jc].astype(np.float32), gratio=g_ratio.astype(np.float32),
                    x_edges=L.x_edges, E=L.grid.E, du=L.grid.du, mu=L.mu)
with open(out_path, "w") as f:
    json.dump(result, f, indent=1)
print("wrote", out_path, f"({time.time() - t0:.0f} s)")
