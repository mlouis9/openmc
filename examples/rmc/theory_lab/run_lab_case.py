"""One task of the laboratory campaigns (book Ch. 16, Track A).

    python run_lab_case.py sweep INDEX OUTDIR      # A1: exact variance law, one field variant
    python run_lab_case.py mc INDEX OUTDIR         # A2: pairing / annihilation Monte Carlo, one replica
    python run_lab_case.py list sweep|mc           # print the number of tasks

Each task writes one JSON file named by its index, so the campaign is restart-safe:
finished tasks are skipped. Lattices are cached in OUTDIR/_cache (built on first use,
14-90 s each). All randomness is seeded from (campaign, index).
"""
import os, sys, json, pickle, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rmc_lab.lattice import SlabLattice, PRESETS
from rmc_lab.physics import EnergyGrid
from rmc_lab.loworder import LowOrder
from rmc_lab.theory import analyze, fom_ratio, pairing_floor
from rmc_lab import mc

LATTICES = ["water", "graphite", "fast"]
SWEEP = [(lat, w, G, mesh, lift)
         for lat in LATTICES
         for (w, lift) in (("NR", "flat"), ("EQ", "flat"), ("EQ", "material"), ("EQ", "rim"))
         for G in (2, 4, 8, 16, 32, 64, 128)
         for mesh in ("fine", "coarse")]
# A2: lattice x energy-grid scale (state-space resolution) x replica
MC_SCALES = (0.5, 1.0, 2.0, 4.0)
MC_REPLICAS = 32
MC = [(lat, s, rep) for lat in ("water", "graphite") for s in MC_SCALES for rep in range(MC_REPLICAS)]
RESP = ["U238 capture, fuel", "U238 capture, rim cell", "fission, fuel", "absorption, moderator",
        "thermal flux in fuel (Xe-like)", "trace 1.06 eV absorber"]


def get_lattice(lat, scale, cache):
    os.makedirs(cache, exist_ok=True)
    p = os.path.join(cache, f"lat_{lat}_s{scale}.pkl")
    if os.path.exists(p):
        try:
            return pickle.load(open(p, "rb"))
        except Exception:
            pass
    grid = EnergyGrid(du_fine=0.003 * scale, du_mid=0.02 * scale, du_fast=0.05 * scale)
    L = SlabLattice(PRESETS[lat], grid)
    q, k = L.fission_source()
    Q, C = L.forward(q)
    obj = (L, q, Q, C)
    tmp = p + f".{os.getpid()}"
    pickle.dump(obj, open(tmp, "wb"))
    os.replace(tmp, p)
    return obj


def sweep(i, out):
    lat, w, G, mesh, lift = SWEEP[i]
    L, q, Q, C = get_lattice(lat, 1.0, os.path.join(out, "_cache"))
    R = L.responses(C)
    names = [n for n in RESP + ["fission shape, rim (sum-to-zero)", "nu-fission (production)"]
             if not (lat == "fast" and n in ("thermal flux in fuel (Xe-like)", "trace 1.06 eV absorber"))]
    norms = {"fission shape, rim (sum-to-zero)": (C * R["fission, rim cell"]).sum()}
    LO = LowOrder(L, Q, C, q, G=G, mesh=mesh, weighting=w, lift=lift)
    A = analyze(L, q, Q, C, LO.Q0, {n: R[n] for n in names}, norms=norms)
    rows = []
    for j, r in enumerate(A["rows"]):
        pp = pairing_floor(A["r"], A["g"][j], L.Nc, "proximity")
        po = pairing_floor(A["r"], A["g"][j], L.Nc, "importance")
        d = {k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in r.items()}
        d.update(fom0=fom_ratio(r, 0), fom_opt=fom_ratio(r, 0, "opt"),
                 fom_c=[fom_ratio(r, c) for c in (10, 100, 1000, 3000)],
                 pair_prox=pp["paired"] / r["Rn"] ** 2, pair_prox_gain=pp["gain_per_eval"],
                 pair_ot=po["paired"] / r["Rn"] ** 2, pair_ot_gain=po["gain_per_eval"])
        rows.append(d)
    return dict(task="sweep", index=i, lattice=lat, weighting=w, groups=G, mesh=mesh, lift=lift,
                label=LO.label, rho_r=A["rho_r"], N_em=A["N_em"], norm_r=A["norm_r"], k_inf=L.k_inf,
                rows=rows)


def mc_task(i, out, n=int(os.environ.get("LAB_MC_N", 200000))):
    lat, scale, rep = MC[i]
    L, q, Q, C = get_lattice(lat, scale, os.path.join(out, "_cache"))
    R = L.responses(C)
    LO = LowOrder(L, Q, C, q, G=8, mesh="fine", weighting="EQ", lift="material")
    A = analyze(L, q, Q, C, LO.Q0, {n_: R[n_] for n_ in RESP})
    H = np.array([R[n_] for n_ in RESP])
    S = mc.ChainSampler(L, H)
    Rn = np.array([r["Rn"] for r in A["rows"]])
    rng = np.random.default_rng([2026, 12, i])
    res = {}
    t = time.time()
    res["analog"] = mc.summarize(mc.analog(S, q, n, rng), Rn)
    res["analog"]["time"] = time.time() - t
    t = time.time()
    res["rmc"] = mc.summarize(mc.rmc(S, A["r"], n, rng), Rn)
    res["rmc"]["time"] = time.time() - t
    cpl = mc.proximity_coupling(A["r"], L.Nc)
    t = time.time()
    res["pair_crn"] = mc.summarize(mc.rmc_pair(S, A["r"], n // 2, rng, coupled=True, coupling=cpl), Rn)
    res["pair_crn"]["time"] = time.time() - t
    t = time.time()
    pm = mc.rmc_pair_maximal(S, A["r"], n // 2, rng, coupling=cpl)
    res["pair_max"] = mc.summarize(pm, Rn)
    res["pair_max"]["time"] = time.time() - t
    tc = pm["t_coal"]
    res["pair_max"]["coalesced"] = float((tc > 0).mean())
    res["pair_max"]["t_coal_hist"] = np.bincount(np.clip(tc[tc > 0], 0, 200), minlength=201).tolist()
    exact = {r["name"]: dict(vA=r["vA"], vR=r["vR"], delta=r["delta"], cA=r["cA"], cR=r["cR"]) for r in A["rows"]}
    for k_ in res:
        for f in ("mean", "var"):
            res[k_][f] = np.asarray(res[k_][f]).tolist()
    return dict(task="mc", index=i, lattice=lat, du_scale=scale, replica=rep, n=n, n_states=int(L.Nc * L.grid.n),
                responses=RESP, exact=exact, rho_r=A["rho_r"], norm_r=A["norm_r"], results=res)


if __name__ == "__main__":
    kind = sys.argv[1]
    if kind == "list":
        print(len(SWEEP) if sys.argv[2] == "sweep" else len(MC))
        sys.exit(0)
    i, out = int(sys.argv[2]), sys.argv[3]
    os.makedirs(out, exist_ok=True)
    f = os.path.join(out, f"{kind}_{i:04d}.json")
    if os.path.exists(f):
        print("done already", f)
        sys.exit(0)
    t0 = time.time()
    d = sweep(i, out) if kind == "sweep" else mc_task(i, out)
    d["wall"] = time.time() - t0
    tmp = f + ".tmp"
    json.dump(d, open(tmp, "w"), indent=1, default=float)
    os.replace(tmp, f)
    print("wrote", f, f"{d['wall']:.1f}s")
