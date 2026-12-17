import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 9, "axes.linewidth": 0.6})
P = json.load(open("figs/prod_angular_moments.json"))
LD = json.load(open("figs/lab_design.json"))
PL = json.load(open("figs/angular_pl_g30slab.json"))
cols = {"l=0": "#257de0", "l=1": "#f47230", "l=2": "#00b894", "rest": "#999999"}

# Figure 1: production angular power by class, and L1 left after removing orders
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw=dict(width_ratios=[1.4, 1]))
classes = [("mod 4-5530", "moderator\n4 eV–5.53 keV"), ("mod 0-0.058", "moderator\n< 0.058 eV"),
           ("fuel 4-5530", "fuel\n4 eV–5.53 keV"), ("mod 5530-821000", "moderator\n5.5–821 keV"),
           ("mod 821000-2e+07", "moderator\n> 0.82 MeV")]
x = np.arange(len(classes))
bottom = np.zeros(len(classes))
for k, c in cols.items():
    v = np.array([max(P[key]["power"][k], 0.0) for key, _ in classes])
    tot = np.array([sum(max(P[key]["power"][kk], 0.0) for kk in cols) for key, _ in classes])
    v = v / tot
    ax[0].bar(x, v, 0.62, bottom=bottom, color=c, label=k, edgecolor="white", linewidth=1.5)
    bottom += v
for i, (key, _) in enumerate(classes):
    ax[0].text(i, 1.03, f"{P[key]['mass']:.2f}", ha="center", fontsize=7.5, color="0.3")
ax[0].text(-0.75, 1.03, "mass:", ha="right", fontsize=7.5, color="0.3")
ax[0].set_xticks(x)
ax[0].set_xticklabels([l for _, l in classes], fontsize=7)
ax[0].set_ylim(0, 1.12)
ax[0].set_ylabel("share of signal power")
ax[0].set_title("(a) production residual by angular order")
ax[0].legend(ncol=4, fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2))
L = [0, 1, 2]
ax[1].plot(L, P["mod 4-5530"]["l1_left"], "o-", color="#191919", lw=1.2, ms=4, label="production, moderator epi")
ax[1].plot(L, LD["prod-like"]["mod 4-5530"]["l1_left"], "s--", color="#f47230", lw=1, ms=4, label="lab, production-like field")
ax[1].plot(L, LD["iso-exact"]["mod 4-5530"]["l1_left"], "^--", color="#257de0", lw=1, ms=4, label="lab, exact isotropic field")
ax[1].set_xticks(L)
ax[1].set_xlabel("highest angular order removed")
ax[1].set_ylabel("absolute residual left (fraction)")
ax[1].set_ylim(0, 1.0)
ax[1].set_title("(b) what removing orders leaves")
ax[1].legend(fontsize=6.8, frameon=False, loc="lower left")
ax[1].grid(alpha=0.25, lw=0.5)
fig.tight_layout()
fig.savefig("figs/fig_v2_angular_orders.pdf")

# Figure 2: angular floors in the lab
F = PL["fields"]
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6))
Ls = [0, 1, 2, 3]
nr = [F[f"P{l} exact"]["norm_r"] for l in Ls]
vr = [F[f"P{l} exact"]["rows"]["capture per production (ratio)"]["vR"] for l in Ls]
ax[0].semilogy(Ls, nr, "o-", color="#191919", lw=1.2, ms=4, label="exact $P_L$ field (per cell, fine energy)")
pts = [("prod-like (P0)", 0, "#f47230", "s"), ("prod-like + P1 (region)", 1, "#f47230", "s"),
       ("prod-like + P2 (region)", 2, "#f47230", "s"), ("P0 exact + P1 (region)", 1, "#257de0", "^"),
       ("EQ-merged (P0)", 0, "#00b894", "D"), ("EQ-merged + P1 (region)", 1, "#00b894", "D")]
seen = set()
for name, l, c, m in pts:
    lab = {"#f47230": "production-like isotropic part", "#257de0": "exact isotropic part, region $P_1$",
           "#00b894": "consistent, merged regions"}[c]
    ax[0].semilogy([l], [F[name]["norm_r"]], m, color=c, ms=5, label=None if lab in seen else lab)
    seen.add(lab)
ax[0].set_xticks(Ls)
ax[0].set_xlabel("angular order $L$ of the field")
ax[0].set_ylabel(r"$|r|_1$ per source neutron")
ax[0].set_title("(a) residual mass")
ax[0].legend(fontsize=6.5, frameon=False, loc="lower left")
ax[0].grid(alpha=0.25, lw=0.5, which="both")
ax[1].semilogy(Ls, vr, "o-", color="#191919", lw=1.2, ms=4)
for name, l, c, m in pts:
    ax[1].semilogy([l], [F[name]["rows"]["capture per production (ratio)"]["vR"]], m, color=c, ms=5)
ax[1].axhline(F["P0 exact"]["rows"]["capture per production (ratio)"]["vA"], color="0.5", ls=":", lw=0.8)
ax[1].text(3, F["P0 exact"]["rows"]["capture per production (ratio)"]["vA"] * 0.55, "analog, per history", ha="right", fontsize=7, color="0.4")
ax[1].set_xticks(Ls)
ax[1].set_xlabel("angular order $L$ of the field")
ax[1].set_ylabel("relative variance per state")
ax[1].set_title("(b) capture per production, per state")
ax[1].grid(alpha=0.25, lw=0.5, which="both")
fig.tight_layout()
fig.savefig("figs/fig_v2_angular_floors.pdf")
print("ok")
