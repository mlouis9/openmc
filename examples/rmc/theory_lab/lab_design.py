"""Laboratory v2 residual seen through production's snapshot design: 12 log-uniform energies across
each CASMO-8 group (random offset, averaged over offsets) x the 12 direction bins, at every cell.
Reports the same quantities as angular_moments.py (Legendre orders in mu instead of 3D harmonics),
and the same-direction share at full energy resolution for contrast."""
import json
import sys

import numpy as np

sys.path.insert(0, ".")
CAS = [1.0e7, 8.21e5, 5.53e3, 4.0, 0.625, 0.28, 0.14, 0.058, 1.0e-5]
t = np.load("_cache/angular_g30slab_truth.npz")
E, du, mu, xe = t["E"], t["du"], t["mu"], t["x_edges"]
nf = 7
Nm = len(mu)
P = np.polynomial.legendre.legvander(mu, Nm - 1)               # (Nm, Nm)
Qf, _ = np.linalg.qr(P)
blocks = {"l=0": slice(0, 1), "l=1": slice(1, 2), "l=2": slice(2, 3), "rest": slice(3, Nm)}
out = {}
for vn in ("prod-like", "iso-exact"):
    r = np.load(f"_cache/angular_g30slab_{vn}.npz")["r"].astype(float)
    dens = r / du[None, :, None]                                  # per unit lethargy (point values)
    res = {}
    for g in range(len(CAS) - 1):
        hi, lo = CAS[g], max(CAS[g + 1], 1e-5)
        for cl, cells in (("fuel", range(nf)), ("mod", range(nf, r.shape[0]))):
            acc = dict(pw={k: 0.0 for k in blocks}, pa=0.0, sd=0.0, se=0.0, mass=0.0, left=np.zeros(3), sdfine=0.0, pafine=0.0)
            for off in np.linspace(0.05, 0.95, 10):
                Ep = lo * np.exp((np.arange(12) + off) / 12 * np.log(hi / lo))
                ie = np.clip(np.searchsorted(-E, -Ep), 0, len(E) - 1)
                for c in cells:
                    R = dens[c][ie] * (xe[c + 1] - xe[c])               # (12 energies, Nm) weighted by cell width
                    Rt = R.T                                             # (directions, energies)
                    C = Qf.T @ Rt
                    for k, sl in blocks.items():
                        acc["pw"][k] += float((C[sl] ** 2).sum())
                    rp, rn = np.clip(Rt, 0, None), np.clip(-Rt, 0, None)
                    acc["pa"] += min(rp.sum(), rn.sum())
                    acc["sd"] += np.minimum(rp.sum(1), rn.sum(1)).sum()
                    acc["se"] += np.minimum(rp.sum(0), rn.sum(0)).sum()
                    m = np.abs(Rt).sum()
                    acc["mass"] += m
                    for i, L in enumerate((1, 2, 3)):
                        acc["left"][i] += np.abs(Rt - Qf[:, :L] @ C[:L]).sum()
            sel = (E <= hi) & (E > lo)
            for c in cells:                                               # full energy resolution
                rb = r[c][sel]
                rp, rn = np.clip(rb, 0, None), np.clip(-rb, 0, None)
                acc["pafine"] += min(rp.sum(), rn.sum())
                acc["sdfine"] += np.minimum(rp.sum(0), rn.sum(0)).sum()
            sig = sum(acc["pw"].values())
            if acc["mass"] <= 0 or sig <= 0:
                continue
            res[f"{cl} {lo:g}-{hi:g}"] = dict(power={k: v / sig for k, v in acc["pw"].items()},
                                              same_dir=acc["sd"] / acc["pa"], same_E=acc["se"] / acc["pa"],
                                              l1_left=list(acc["left"] / acc["mass"]),
                                              same_dir_fine=acc["sdfine"] / max(acc["pafine"], 1e-300))
    out[vn] = res
    print(f"\n== lab {vn}")
    print(f"{'class':24s} {'l=0':>6s} {'l=1':>6s} {'l=2':>6s} {'rest':>6s} | {'sameDir':>7s} {'sameE':>6s} | {'L1 left l<=0,1,2':>20s} | sameDir(fine E)")
    for k, v in res.items():
        p = v["power"]
        print(f"{k:24s} {p['l=0']:6.3f} {p['l=1']:6.3f} {p['l=2']:6.3f} {p['rest']:6.3f} | {v['same_dir']:7.2f} {v['same_E']:6.2f} | "
              + " ".join(f"{x:6.3f}" for x in v["l1_left"]) + f" | {v['same_dir_fine']:.2f}")
json.dump(out, open("_cache/lab_design.json", "w"), indent=1)
