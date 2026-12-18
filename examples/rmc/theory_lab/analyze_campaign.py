"""Summarize a laboratory campaign directory (sweep_*.json and/or mc_*.json).

    python analyze_campaign.py OUTDIR

Writes OUTDIR/summary.txt and, for the MC campaign, OUTDIR/mc_summary.json with the
replica-mean variance x cost per estimator and response, their standard errors, the
paired-to-unpaired gains, the coalescence fraction, and the agreement with the exact
variances (a check of the theory).
"""
import os, sys, json, glob
import numpy as np

out = sys.argv[1]
lines = []
sw = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(out, "sweep_*.json")))]
if sw:
    lines.append(f"A1 variance-law sweep: {len(sw)} cases")
    lines.append(f"{'lattice':9s} {'field':28s} {'|r|_1':>7s} {'capture FOM0':>12s} {'fission FOM0':>12s} {'pair gain cap/fis':>18s}")
    for d in sw:
        rows = {r["name"]: r for r in d["rows"]}
        c, f = rows.get("U238 capture, fuel"), rows.get("fission, fuel")
        lines.append(f"{d['lattice']:9s} {d['label']:28s} {d['norm_r']:7.3f} {c['fom0']:12.3g} {f['fom0']:12.3g} "
                     f"{c['pair_prox_gain']:8.1f}/{f['pair_prox_gain']:<8.1f}")
    # strong-norm convergence exponent per lattice/lift/mesh
    lines.append("\nstrong-norm exponent beta in |r|_1 ~ G^-beta (fit over G):")
    keys = sorted({(d["lattice"], d["weighting"], d["lift"], d["mesh"]) for d in sw})
    for k in keys:
        pts = sorted((d["groups"], d["norm_r"]) for d in sw if (d["lattice"], d["weighting"], d["lift"], d["mesh"]) == k)
        if len(pts) > 2:
            G, rr = np.array(pts).T
            beta = -np.polyfit(np.log(G), np.log(rr), 1)[0]
            lines.append(f"  {k}: beta = {beta:.2f}")
mcs = [json.load(open(f)) for f in sorted(f for f in glob.glob(os.path.join(out, "mc_*.json")) if not f.endswith("mc_summary.json"))]
if mcs:
    summ = {}
    for d in mcs:
        key = f"{d['lattice']}|s{d['du_scale']}"
        summ.setdefault(key, []).append(d)
    res = {}
    lines.append(f"\nA2 pairing Monte Carlo: {len(mcs)} replicas")
    for key, ds in sorted(summ.items()):
        resp = ds[0]["responses"]
        est = list(ds[0]["results"])
        vc = {e: np.array([[np.array(d["results"][e]["var"])[j] * d["results"][e]["cost"] for j in range(len(resp))] for d in ds]) for e in est}
        ev = {e: np.array([[np.array(d["results"][e]["var"])[j] * d["results"][e]["evals"] for j in range(len(resp))] for d in ds]) for e in est}
        coal = np.mean([d["results"]["pair_max"]["coalesced"] for d in ds])
        lines.append(f"\n{key}: {len(ds)} replicas, states {ds[0]['n_states']}, |r|_1 {ds[0]['norm_r']:.3f}, coalesced {coal:.3f}")
        res[key] = {"coalesced": coal, "responses": resp}
        for j, n in enumerate(resp):
            ex = ds[0]["exact"][n]
            m = {e: vc[e][:, j].mean() for e in est}
            s = {e: vc[e][:, j].std(ddof=1) / np.sqrt(len(ds)) for e in est}
            g_coll = m["rmc"] / m["pair_max"]
            g_eval = ev["rmc"][:, j].mean() / ev["pair_max"][:, j].mean()
            chk_a = np.mean([np.array(d["results"]["analog"]["var"])[j] for d in ds]) / ex["vA"]
            chk_r = np.mean([np.array(d["results"]["rmc"]["var"])[j] for d in ds]) / ex["vR"]
            lines.append(f"  {n:32s} var*cost analog {m['analog']:.3g}  rmc {m['rmc']:.3g}  pair-CRN {m['pair_crn']:.3g}  "
                         f"pair-max {m['pair_max']:.3g}±{s['pair_max']:.2g} | gain/coll {g_coll:.2f} gain/eval {g_eval:.2f} | "
                         f"MC/exact analog {chk_a:.3f} rmc {chk_r:.3f}")
            res[key][n] = dict(var_cost={e: float(m[e]) for e in est}, se={e: float(s[e]) for e in est},
                               gain_coll=float(g_coll), gain_eval=float(g_eval), check_analog=float(chk_a), check_rmc=float(chk_r))
    json.dump(res, open(os.path.join(out, "mc_summary.json"), "w"), indent=1)
open(os.path.join(out, "summary.txt"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
