"""Compute the laboratory cases and make every laboratory figure of the book.

    python make_figures.py OUTDIR [--quick]

Lattices are cached (pickle) next to OUTDIR; the whole script takes ~10 min on 2 cores.
"""
import os, sys, pickle, time, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, SymLogNorm, LogNorm

from rmc_lab.lattice import SlabLattice, PRESETS
from rmc_lab.loworder import LowOrder
from rmc_lab.theory import analyze, fom_ratio, pairing_floor
from rmc_lab import mc

OUT = sys.argv[1] if len(sys.argv) > 1 else "figs"
QUICK = "--quick" in sys.argv
os.makedirs(OUT, exist_ok=True)
CACHE = os.path.join(OUT, "_cache")
os.makedirs(CACHE, exist_ok=True)

# ----------------------------------------------------------------- style
S = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["TeX Gyre Pagella", "Palatino", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
    "lines.linewidth": 1.6, "legend.frameon": False, "legend.fontsize": 8,
    "axes.spines.top": False, "axes.spines.right": False, "savefig.bbox": "tight",
    "figure.dpi": 150,
})
DIV = LinearSegmentedColormap.from_list("div", ["#0e3d7e", "#338ced", "#efefef", "#f47230", "#8a2a05"])
SEQ = LinearSegmentedColormap.from_list("seq", ["#f4f8fd", "#9dc8f7", "#338ced", "#1757ac", "#0e3d7e"])


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf"))
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=130)
    plt.close(fig)


# ----------------------------------------------------------------- cases
def lattice(name):
    p = os.path.join(CACHE, f"lat_{name}.pkl")
    if os.path.exists(p):
        return pickle.load(open(p, "rb"))
    L = SlabLattice(PRESETS[name])
    q, k = L.fission_source()
    Q, C = L.forward(q)
    obj = (L, q, Q, C)
    pickle.dump(obj, open(p, "wb"))
    return obj


MAIN = ["U238 capture, fuel", "U238 capture, rim cell", "fission, fuel", "nu-fission (production)",
        "fission shape, rim (sum-to-zero)", "absorption, moderator", "trace 1.06 eV absorber",
        "thermal flux in fuel (Xe-like)"]
SHORT = {"U238 capture, fuel": "U-238 capture", "U238 capture, rim cell": "U-238 capture (rim)",
         "fission, fuel": "fission", "nu-fission (production)": "production",
         "fission shape, rim (sum-to-zero)": "fission shape (rim)",
         "absorption, moderator": "moderator absorption", "trace 1.06 eV absorber": "1.06 eV trace",
         "thermal flux in fuel (Xe-like)": "thermal flux (Xe-like)"}


def responses(L, C, lat):
    R = L.responses(C)
    names = [n for n in MAIN if not (lat == "fast" and n in ("thermal flux in fuel (Xe-like)", "trace 1.06 eV absorber"))]
    norms = {"fission shape, rim (sum-to-zero)": (C * R["fission, rim cell"]).sum()}
    return {n: R[n] for n in names}, norms


def case(lat, w="EQ", G=8, mesh="fine", lift="material", n_gen=0):
    key = f"{lat}_{w}_{G}_{mesh}_{lift}_{n_gen}"
    p = os.path.join(CACHE, key + ".pkl")
    if os.path.exists(p):
        return pickle.load(open(p, "rb"))
    L, q, Q, C = lattice(lat)
    Rr, norms = responses(L, C, lat)
    LO = LowOrder(L, Q, C, q, G=G, mesh=mesh, weighting=w, lift=lift)
    A = analyze(L, q, Q, C, LO.Q0, Rr, n_gen=n_gen, norms=norms)
    # weak-norm error of the low order: region-group collision rates
    CLO = np.einsum("Rg,gRs->sg", LO.Q_LO, LO.P_RG)
    CHO = np.array([[C[np.ix_(LO.reg == s, LO.gi == g)].sum() for g in range(LO.G)] for s in range(LO.NR_)])
    A["weak_err"] = float(np.abs(CLO - CHO).sum() / CHO.sum())
    A["label"] = LO.label
    A["Q0"] = LO.Q0
    keep = {k: A[k] for k in ("rows", "rho_r", "N_em", "norm_r", "weak_err", "label", "names")}
    keep.update(r=A["r"], g=A["g"], Gam=A["Gam"], Qabs=A["Qabs"], dQ=A["dQ"], Q0=A["Q0"])
    if n_gen:
        keep["gen"] = A["gen"]
    pickle.dump(keep, open(p, "wb"))
    return keep


def rowd(A):
    return {r["name"]: r for r in A["rows"]}


t0 = time.time()
lats = ["water", "graphite"] if QUICK else ["water", "graphite", "fast"]
for lat in lats:
    lattice(lat)
print("lattices", time.time() - t0)

# ============================================================ F1: spectra and rim
L, q, Q, C = lattice("water")
g = L.grid
phi = C / (L.sig_t * L.V[:, None])                    # flux per cell volume per bin
leth = phi[:, :g.thermal] / g.du[None, :]             # per unit lethargy
E = g.E
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7))
sel = (E > 3) & (E < 300)
a = ax[0]
a2 = a.twinx()
a2.fill_between(E[sel], L.nuc["U238"].sig_c[:g.thermal][sel], color="#e7e7e7", lw=0, step="mid")
a2.set_yscale("log")
a2.set_ylabel(r"U-238 $\sigma_\gamma$ [b] (gray)", color=INK2)
a2.grid(False)
a2.spines["right"].set_visible(True)
a.set_zorder(a2.get_zorder() + 1)
a.patch.set_visible(False)
for c, lab, col in ((L.fuel[0], "fuel centre", S[0]), (L.fuel[-1], "fuel rim (55 µm)", S[1]), (L.mod[-1], "moderator", S[2])):
    a.plot(E[sel], leth[c, sel] / leth[c, sel].max(), color=col, lw=1.0, label=lab)
a.set_xscale("log")
a.set_xlabel("energy [eV]")
a.set_ylabel("flux per lethargy (scaled)")
a.legend(loc="lower left")
a.set_title("(a) resonance self-shielding: energy and space")
a = ax[1]
capd = (C * (L.Sc["U238"] / L.sig_t)) / L.V[:, None]
xm = L.x_mid[L.fuel]
for (lo, hi), lab, col in (((6.0, 7.5), "6.7 eV resonance", S[1]), ((19, 23), "20.9 eV resonance", S[0]), ((0, 1e8), "all energies", S[2])):
    m = (g.E >= lo) & (g.E < hi)
    m = np.concatenate([m, [hi > 1e7]])
    prof = capd[L.fuel][:, m].sum(axis=1)
    a.plot(xm, prof / prof.mean(), "o-", ms=3, color=col, label=lab)
a.set_xlabel("distance from fuel centre [cm]")
a.set_ylabel("U-238 capture density / fuel mean")
a.set_yscale("log")
a.legend(loc="upper left")
a.set_title("(b) the rim effect in the slab fuel")
fig.tight_layout()
save(fig, "fig_spectra_rim")
print("F1", time.time() - t0)

# ============================================================ F2: residual maps
cases_water = [("EQ", 8, "fine", "flat"), ("EQ", 8, "fine", "material"), ("EQ", 8, "coarse", "material")]
titles = ["consistent 8G, flat lift", "consistent 8G, material-averaged lift", "consistent 8G, one region per material"]
fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.9), sharey=True)
uu = g.u_mid
for a, cs, ti in zip(ax, cases_water, titles):
    A = case("water", *cs)
    r = A["r"][:, :g.thermal] / g.du[None, :]
    lim = np.abs(r).max()
    im = a.pcolormesh(g.E_edges, np.arange(L.Nc + 1), r, cmap=DIV, norm=SymLogNorm(linthresh=lim * 1e-3, vmin=-lim, vmax=lim), shading="auto", rasterized=True)
    a.set_xscale("log")
    a.set_xlim(1, 1e7)
    a.axhline(len(L.fuel), color=INK, lw=0.6)
    a.set_title(f"{ti}\n$\\rho_r$={A['rho_r']:.3f}, $|r|_1$={A['norm_r']:.2f}", fontsize=8)
    a.set_xlabel("energy [eV]")
    a.grid(False)
ax[0].set_yticks([0.5, len(L.fuel) - 0.5, len(L.fuel) + 0.5, L.Nc - 0.5])
ax[0].set_yticklabels(["fuel centre", "fuel rim", "mod. (near)", "mod. (far)"], fontsize=7)
cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
cb.set_label("residual per lethargy (signed, symlog)", fontsize=7)
save(fig, "fig_residual_maps")
print("F2", time.time() - t0)

# ============================================================ F3: importance and overlap maps
A = case("water", "EQ", 8, "fine", "material")
names = A["names"]
pick = ["U238 capture, fuel", "U238 capture, rim cell", "fission, fuel"]
fig, ax = plt.subplots(2, 3, figsize=(7.4, 4.6), sharex=True, sharey=True)
for j, n in enumerate(pick):
    k = names.index(n)
    gg = A["g"][k][:, :g.thermal]
    a = ax[0, j]
    im = a.pcolormesh(g.E_edges, np.arange(L.Nc + 1), gg / gg.max(), cmap=SEQ, shading="auto", rasterized=True)
    a.set_title(f"importance $g$: {SHORT[n]}", fontsize=8)
    a = ax[1, j]
    ov = np.abs(A["r"][:, :g.thermal]) * np.abs(gg) / g.du[None, :]
    im2 = a.pcolormesh(g.E_edges, np.arange(L.Nc + 1), ov / ov.max(), cmap=SEQ, norm=LogNorm(vmin=1e-4, vmax=1), shading="auto", rasterized=True)
    th = rowd(A)[n]["theta"]
    a.set_title(f"overlap $|r|\\,g$ (θ = {th:.2f})", fontsize=8)
    for aa in ax[:, j]:
        aa.set_xscale("log"); aa.set_xlim(1, 1e7); aa.axhline(len(L.fuel), color=INK, lw=0.6); aa.grid(False)
    ax[1, j].set_xlabel("energy [eV]")
for aa in ax[:, 0]:
    aa.set_yticks([0.5, len(L.fuel) - 0.5, L.Nc - 0.5]); aa.set_yticklabels(["centre", "rim", "mod."], fontsize=7)
fig.colorbar(im, ax=ax[0], fraction=0.025, pad=0.01).set_label("g / max", fontsize=7)
fig.colorbar(im2, ax=ax[1], fraction=0.025, pad=0.01).set_label("|r| g / max", fontsize=7)
save(fig, "fig_importance_overlap")
print("F3", time.time() - t0)

# ============================================================ F4: generation curves
fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.6))
for lat, col, ng in (("water", S[0], 150), ("graphite", S[1], 400)):
    A = case(lat, "EQ", 8, "fine", "material", n_gen=(60 if QUICK else ng))
    G_ = A["gen"]
    n = np.arange(len(G_["mass_net"]))
    ax[0].semilogy(n, G_["mass_abs"], color=col, label=f"{lat}: absolute $\\|B^n|r|\\|_1$")
    ax[0].semilogy(n, G_["mass_net"], color=col, ls="--", label=f"{lat}: net $\\|B^n r\\|_1$")
    if lat == "graphite":
        rows_ = rowd(A)
        for ci, nm in enumerate(["U238 capture, fuel", "fission, fuel", "fission shape, rim (sum-to-zero)", "thermal flux in fuel (Xe-like)"]):
            j = A["names"].index(nm)
            Rn_ = rows_[nm]["Rn"]
            net = G_["net"][:, j] / Rn_
            ab = G_["abs"][:, j] / Rn_
            ax[1].semilogy(n, np.abs(net), color=S[ci], lw=1.0, label=SHORT[nm])
            ax[1].semilogy(n, ab, color=S[ci], lw=1.0, ls=":")
            ax[2].plot(n, np.cumsum(ab) / ab.sum(), color=S[ci], label=SHORT[nm])
ax[0].set_xlabel("collision generation $n$"); ax[0].set_ylabel("residual mass"); ax[0].legend(fontsize=6.5)
ax[0].set_title("(a) net vs absolute mass", fontsize=8)
ax[1].set_xlabel("collision generation $n$"); ax[1].set_ylabel("score per generation / $R_j$"); ax[1].set_ylim(1e-12, 1)
ax[1].set_title("(b) graphite: net (solid) vs absolute (dotted)", fontsize=8); ax[1].legend(fontsize=6.5)
ax[2].set_xlabel("collision generation $n$"); ax[2].set_ylabel("cumulative fraction of absolute score")
ax[2].set_title("(c) graphite: how long |r| keeps scoring", fontsize=8)
fig.tight_layout()
save(fig, "fig_generations")
print("F4", time.time() - t0)

# ============================================================ F5: variance budgets
fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.0), sharey=True)
for a, lat in zip(ax, ("water", "graphite")):
    A = case(lat, "EQ", 8, "fine", "material")
    rows = rowd(A)
    nm = [n for n in MAIN if n in rows and n != "nu-fission (production)"]
    x = np.arange(len(nm))
    comps = [("analog", lambda r: r["vA"], S[2]), ("RMC injection", lambda r: max(r["vR_inj"], 1e-9), S[0]),
             ("RMC transport", lambda r: r["vR_tr"], S[1]), ("floor $\\varepsilon^2-\\delta^2$", lambda r: max(r["floor"], 1e-9), S[6]),
             ("transport, perfect cancel.", lambda r: r["vR_pc"], S[4])]
    wbar = 0.16
    for i, (lab, f, col) in enumerate(comps):
        a.bar(x + (i - 2) * wbar, [f(rows[n]) for n in nm], width=wbar * 0.9, color=col, label=lab)
    a.set_yscale("log")
    a.set_xticks(x)
    a.set_xticklabels([SHORT[n] for n in nm], rotation=40, ha="right", fontsize=7)
    a.set_title(f"{lat}: per-sample relative variance", fontsize=8)
ax[0].set_ylabel("relative variance per sample")
h_, l_ = ax[0].get_legend_handles_labels()
fig.legend(h_, l_, fontsize=7, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.06))
fig.tight_layout()
save(fig, "fig_variance_budget")
print("F5", time.time() - t0)

# ============================================================ F6: master law and cost
variants = [("ID", 8, "coarse", "flat"), ("NR", 8, "fine", "flat"), ("EQ", 8, "fine", "flat"), ("EQ", 4, "fine", "material"),
            ("EQ", 8, "fine", "material"), ("EQ", 8, "coarse", "material"), ("EQ", 8, "fine", "rim"), ("EQ", 32, "fine", "material")]
fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.0))
mk = {"water": "o", "graphite": "s", "fast": "^"}
pts = []
for lat in lats:
    for v in variants:
        A = case(lat, *v)
        rows = rowd(A)
        for ci, n in enumerate(("U238 capture, fuel", "fission, fuel")):
            if n in rows:
                fr = fom_ratio(rows[n], 0)
                M_ratio = rows[n]["vA"] / (rows[n]["vR"] / A["norm_r"])   # vA / (|r|_1 * <rhat, M>/R^2)
                ax[0].loglog(A["norm_r"], fr, mk[lat], color=S[ci], ms=4, alpha=0.85)
                pts.append((lat, v, n, A["norm_r"], fr))
xx = np.geomspace(3e-3, 5, 50)
ax[0].loglog(xx, 1 / xx**2, color=INK2, lw=0.8, ls="--")
ax[0].text(0.03, 2000, "$1/|r|_1^{2}$", color=INK2)
ax[0].axhline(1, color=AXIS, lw=0.8)
ax[0].set_xlabel("absolute residual per source neutron $|r|_1=\\rho_r N_{em}$")
ax[0].set_ylabel("FOM(RMC)/FOM(analog), $c_{res}=0$")
from matplotlib.lines import Line2D
h = [Line2D([], [], marker=mk[l], ls="", color=INK2, label=l) for l in lats] + \
    [Line2D([], [], marker="o", ls="", color=S[0], label="U-238 capture"), Line2D([], [], marker="o", ls="", color=S[1], label="fission")]
ax[0].legend(handles=h, fontsize=6.5)
ax[0].set_title("(a) the residual mass sets the ceiling", fontsize=8)
a = ax[1]
A = case("graphite", "EQ", 8, "fine", "material")
rows = rowd(A)
cr = np.geomspace(1, 1e4, 60)
for ci, n in enumerate(("U238 capture, fuel", "fission, fuel", "fission shape, rim (sum-to-zero)", "U238 capture, rim cell")):
    a.loglog(cr, [fom_ratio(rows[n], c) for c in cr], color=S[ci], label=SHORT[n])
cA = rows["fission, fuel"]["cA"]
a.axvline(30 * cA, color=INK2, lw=0.8, ls=":")
a.text(30 * cA * 1.1, 3, "production-like\n(30 histories/state)", fontsize=6.5, color=INK2)
a.axhline(1, color=AXIS, lw=0.8)
a.set_xlabel("residual evaluation cost $c_{res}$ [collisions]")
a.set_ylabel("FOM ratio")
a.set_title("(b) graphite, material lift: cost of a state", fontsize=8)
a.legend(fontsize=6.5)
fig.tight_layout()
save(fig, "fig_master_law")
json.dump([dict(lat=p[0], variant="/".join(map(str, p[1])), resp=p[2], norm_r=p[3], fom=p[4]) for p in pts],
          open(os.path.join(OUT, "master_points.json"), "w"), indent=1)
print("F6", time.time() - t0)

# ============================================================ F7: spikiness spectrum
fig, ax = plt.subplots(1, 2, figsize=(7.4, 2.9))
for li, lat in enumerate(lats):
    A = case(lat, "EQ", 8, "fine", "material")
    rows = rowd(A)
    nm = [n for n in MAIN if n in rows]
    x = np.arange(len(nm)) + (li - 1) * 0.25
    ax[0].bar(x, [fom_ratio(rows[n], 0) for n in nm], width=0.23, color=S[li], label=lat)
    ax[1].bar(x, [rows[n]["theta"] for n in nm], width=0.23, color=S[li], label=lat)
for a in ax:
    a.set_xticks(np.arange(len(MAIN)))
    a.set_xticklabels([SHORT[n] for n in MAIN], rotation=40, ha="right", fontsize=7)
ax[0].set_yscale("log"); ax[0].set_ylabel("FOM ratio ($c_{res}=0$)"); ax[0].legend(fontsize=7)
ax[0].set_title("(a) spikiness at fixed field quality", fontsize=8)
ax[1].set_yscale("log"); ax[1].set_ylabel("overlap factor θ")
ax[1].axhline(1, color=AXIS, lw=0.8)
ax[1].set_title("(b) reciprocity: residual-importance overlap", fontsize=8)
fig.tight_layout()
save(fig, "fig_spikiness")
print("F7", time.time() - t0)

# ============================================================ F8: local density ratio and Gamma maps
L, q, Q, C = lattice("graphite")
g = L.grid
E = g.E
A = case("graphite", "EQ", 8, "fine", "material")
rho = A["norm_r"] * A["Qabs"] / np.maximum(Q, 1e-300)
fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.8), sharey=True)
im = ax[0].pcolormesh(g.E_edges, np.arange(L.Nc + 1), rho[:, :g.thermal], cmap=SEQ, norm=LogNorm(vmin=1e-3, vmax=10), shading="auto", rasterized=True)
ax[0].set_title("(a) density ratio $\\varrho=|r|_1 Q_{abs}/Q$", fontsize=8)
fig.colorbar(im, ax=ax[0], fraction=0.05, pad=0.02)
for a, n, t in ((ax[1], "U238 capture, fuel", "(b) $\\Gamma$ for U-238 capture"), (ax[2], "fission shape, rim (sum-to-zero)", "(c) $\\Gamma$ for the fission shape")):
    k = A["names"].index(n)
    Gm = A["Gam"][k][:, :g.thermal] * Q[:, :g.thermal]
    im = a.pcolormesh(g.E_edges, np.arange(L.Nc + 1), Gm / Gm.max(), cmap=SEQ, norm=LogNorm(vmin=1e-4, vmax=1), shading="auto", rasterized=True)
    a.set_title(t + " (× analog Q)", fontsize=8)
    fig.colorbar(im, ax=a, fraction=0.05, pad=0.02)
for a in ax:
    a.set_xscale("log"); a.set_xlim(1, 1e7); a.axhline(len(L.fuel), color=INK, lw=0.6); a.grid(False); a.set_xlabel("energy [eV]")
ax[0].set_yticks([0.5, len(L.fuel) - 0.5, L.Nc - 0.5]); ax[0].set_yticklabels(["centre", "rim", "mod."], fontsize=7)
fig.tight_layout()
save(fig, "fig_density_ratio")
print("F8", time.time() - t0)

# ============================================================ F9: low-order refinement (weak vs strong)
Gs = [2, 4, 8, 16, 32, 64] if QUICK else [2, 4, 8, 16, 32, 64, 128]
fig, ax = plt.subplots(1, 2, figsize=(7.4, 2.8))
for ci, (w, lift, lab) in enumerate((("NR", "flat", "equivalence theory (NR), flat lift"), ("EQ", "flat", "consistent, flat lift"),
                                     ("EQ", "material", "consistent, material lift"), ("EQ", "rim", "consistent, rim-resolved lift"))):
    for lat, ls in (("water", "-"), ("graphite", "--")):
        rr, we = [], []
        for G in Gs:
            A = case(lat, w, G, "fine", lift)
            rr.append(A["norm_r"]); we.append(A["weak_err"])
        ax[0].loglog(Gs, rr, ls, color=S[ci], marker="o", ms=3, label=f"{lab}" if lat == "water" else None)
        ax[1].loglog(np.maximum(we, 1e-16), rr, ls, color=S[ci], marker="o", ms=3)
ax[0].set_xlabel("number of groups $G$"); ax[0].set_ylabel("$|r|_1$ (strong norm)")
ax[0].set_title("(a) strong-norm error vs groups (solid water, dashed graphite)", fontsize=8)
ax[0].legend(fontsize=6.5)
ax[1].set_xlabel("relative error of region-group collision rates (weak norm)")
ax[1].set_ylabel("$|r|_1$ (strong norm)")
ax[1].set_title("(b) equivalence fixes the weak norm, not the strong one", fontsize=8)
ax[1].set_xlim(1e-17, 1)
fig.tight_layout()
save(fig, "fig_lo_refinement")
print("F9", time.time() - t0)

# ============================================================ F10: pairing floors and coupled transport (MC)
mcres = {}
fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.9), gridspec_kw=dict(width_ratios=[1.3, 1.3, 0.8]))
for li, lat in enumerate(("water", "graphite")):
    L, q, Q, C = lattice(lat)
    A = case(lat, "EQ", 8, "fine", "material")
    rows = rowd(A)
    nm = ["U238 capture, fuel", "U238 capture, rim cell", "fission, fuel", "absorption, moderator", "thermal flux in fuel (Xe-like)"]
    Hs = np.array([L.responses(C)[n] for n in nm])
    Smp = mc.ChainSampler(L, Hs)
    Rn = np.array([rows[n]["Rn"] for n in nm])
    rng = np.random.default_rng(2026 + li)
    Nst = 6000 if QUICK else 20000
    b = mc.summarize(mc.rmc(Smp, A["r"], Nst, rng), Rn)
    cpl = mc.proximity_coupling(A["r"], L.Nc)
    pm_raw = mc.rmc_pair_maximal(Smp, A["r"], Nst // 2, rng, coupling=cpl)
    pm = mc.summarize(pm_raw, Rn)
    an = mc.summarize(mc.analog(Smp, q, Nst, rng), Rn)
    mcres[lat] = dict(names=nm, unp=b, pair=pm, analog=an, t_coal=pm_raw["t_coal"])
    x = np.arange(len(nm))
    a = ax[li]
    a.bar(x - 0.27, an["var"] * an["cost"], 0.26, color=S[2], label="analog")
    a.bar(x, b["var"] * b["cost"], 0.26, color=S[0], label="RMC, unpaired")
    a.bar(x + 0.27, pm["var"] * pm["cost"], 0.26, color=S[1], label="RMC, paired + maximal coupling")
    a.set_yscale("log")
    a.set_xticks(x); a.set_xticklabels([SHORT[n] for n in nm], rotation=40, ha="right", fontsize=7)
    a.set_title(f"{lat}: variance × collisions (MC)", fontsize=8)
ax[0].legend(fontsize=6.5)
a = ax[2]
for li, lat in enumerate(("water", "graphite")):
    tc = mcres[lat]["t_coal"]
    tc = tc[tc > 0]
    a.hist(tc, bins=np.arange(1, 60), histtype="step", color=S[li], label=f"{lat}: {100*len(tc)/len(mcres[lat]['t_coal']):.0f}% coalesce", density=True)
a.set_xlabel("collisions to coalescence"); a.set_ylabel("density")
a.set_title("pair annihilation times", fontsize=8)
a.legend(fontsize=6.5)
fig.tight_layout()
save(fig, "fig_pairing_mc")
json.dump({lat: {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in d.items() if k in ("names",)} |
           {"unp_var": d["unp"]["var"].tolist(), "unp_cost": d["unp"]["cost"], "pair_var": d["pair"]["var"].tolist(),
            "pair_cost": d["pair"]["cost"], "analog_var": d["analog"]["var"].tolist(), "analog_cost": d["analog"]["cost"],
            "coalesced": float((d["t_coal"] > 0).mean()), "median_t": float(np.median(d["t_coal"][d["t_coal"] > 0]))}
           for lat, d in mcres.items()}, open(os.path.join(OUT, "pairing_mc.json"), "w"), indent=1)
print("F10", time.time() - t0)

# exact pairing floors (all responses, water and graphite)
pf = {}
for lat in ("water", "graphite"):
    L, q, Q, C = lattice(lat)
    A = case(lat, "EQ", 8, "fine", "material")
    pf[lat] = []
    for j, n in enumerate(A["names"]):
        Rn = rowd(A)[n]["Rn"]
        p1 = pairing_floor(A["r"], A["g"][j], L.Nc, "proximity")
        p2 = pairing_floor(A["r"], A["g"][j], L.Nc, "importance")
        pf[lat].append(dict(name=n, unpaired=p1["unpaired"] / Rn ** 2, prox=p1["paired"] / Rn ** 2, prox_gain=p1["gain_per_eval"],
                            ot=p2["paired"] / Rn ** 2, ot_gain=p2["gain_per_eval"]))
json.dump(pf, open(os.path.join(OUT, "pairing_floors.json"), "w"), indent=1)

# ============================================================ F11: outer iteration, mode model
fig, ax = plt.subplots(1, 2, figsize=(7.4, 2.7))
d = np.linspace(0.5, 0.995, 200)
a = ax[0]
a.semilogy(d, 1 / (1 - d) ** 2, color=S[2], label="analog: source noise on a mode, $(1-d)^{-2}$")
for s, col in ((1.0, S[0]), (0.1, S[1]), (0.0, S[4])):
    W = 1 + s * d / (1 - d)          # bank absolute weight grows with the residual's slow-mode content
    a.semilogy(d, W ** 2 / (1 - d) ** 2 / 1.0, color=col, ls="--", label=f"RMC, slow-mode content $s$={s}")
a.set_xlabel("dominance ratio $d$ of the mode"); a.set_ylabel("variance multiplier (relative)")
a.legend(fontsize=6.3); a.set_title("(a) persistence: both pay $(1-d)^{-2}$", fontsize=8)
a = ax[1]
for s, col in ((1.0, S[0]), (0.1, S[1]), (0.0, S[4])):
    W = 1 + s * d / (1 - d)
    a.semilogy(d, 1 / W ** 2, color=col, label=f"$s$={s}")
a.set_xlabel("dominance ratio $d$"); a.set_ylabel("RMC/analog advantage factor (× $|r|_1^{-2}$)")
a.set_title("(b) what coarse consistency buys", fontsize=8); a.legend(fontsize=7)
fig.tight_layout()
save(fig, "fig_outer_modes")

# ============================================================ F12: HPC campaign reanalysis
cfg = ["m4", "m8", "m16", "m32", "d12", "m16d12", "nz3k", "n10k"]
ratio = [0.916, 1.175, 1.099, 0.917, 0.745, 0.476, 1.597, 0.982]
lo = [0.600, 0.755, 0.647, 0.594, 0.491, 0.304, 1.024, 0.647]
hi = [1.452, 1.876, 1.851, 1.470, 1.183, 0.769, 2.612, 1.552]
boot = {"d12": (0.487, 1.177), "m16": (0.646, 1.848), "m16d12": (0.300, 0.773)}
fig, a = plt.subplots(figsize=(5.0, 2.6))
y = np.arange(len(cfg))
a.errorbar(ratio, y, xerr=[np.array(ratio) - lo, np.array(hi) - ratio], fmt="o", color=S[0], ms=4, capsize=2, label="reported 90% F interval")
for k, (l, h) in boot.items():
    i = cfg.index(k)
    a.plot([l, h], [i + 0.22, i + 0.22], color=S[1], lw=2)
a.plot([], [], color=S[1], lw=2, label="whole-replica bootstrap 90%")
a.axvline(1, color=INK2, lw=0.8)
a.axvspan(np.exp(-0.237 * 2.5), np.exp(0.237 * 2.5), color="#f2f2f2", zorder=0, label="±2.5σ band under the null (8 tests)")
a.set_xscale("log"); a.set_yticks(y); a.set_yticklabels(cfg)
a.set_xlabel("capture variance ratio vs iid (72 replicas each)")
a.legend(fontsize=6.5, loc="lower right")
a.set_title("g30 U-238 capture: 16 Dec HPC campaign", fontsize=8)
fig.tight_layout()
save(fig, "fig_hpc_campaign")
print("done", time.time() - t0)

# ============================================================ tables for the book
tab = {}
for lat in lats:
    for v in variants:
        A = case(lat, *v)
        tab[f"{lat}|{A['label']}"] = dict(rho_r=A["rho_r"], N_em=A["N_em"], norm_r=A["norm_r"], weak_err=A["weak_err"],
                                          rows=[{k: r[k] for k in ("name", "delta", "eps", "theta", "vA", "vR", "vR_inj", "vR_tr", "floor", "vR_pc", "cA", "cR")}
                                                | {"fom0": fom_ratio(r, 0), "fom_opt": fom_ratio(r, 0, "opt"), "fom_30": fom_ratio(r, 30 * r["cA"])} for r in A["rows"]])
json.dump(tab, open(os.path.join(OUT, "lab_tables.json"), "w"), indent=1)
L, q, Q, C = lattice("water")
json.dump({lat: dict(k_inf=lattice(lat)[0].k_inf) for lat in lats}, open(os.path.join(OUT, "lattices.json"), "w"))
print("tables written", time.time() - t0)
