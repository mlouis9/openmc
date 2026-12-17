"""Figures of laboratory v2 (angular slab, production physics) for the book, from the cache
written by run_angular.py.

    PYTHONPATH=. python3 make_figures_v2.py [preset] [figdir]
"""
import json
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import SymLogNorm, LogNorm

preset = sys.argv[1] if len(sys.argv) > 1 else "g30slab"
figdir = sys.argv[2] if len(sys.argv) > 2 else "figs"
d = json.load(open(f"_cache/angular_{preset}.json"))
t = np.load(f"_cache/angular_{preset}_truth.npz")
xe, E, du, mu = t["x_edges"], t["E"], t["du"], t["mu"]
nf = 7
CAS = [1.0e7, 8.21e5, 5.53e3, 4.0, 0.625, 0.28, 0.14, 0.058, 1.0e-5]
plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 9, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6})


def resid(v):
    return np.load(f"_cache/angular_{preset}_{v}.npz")["r"].astype(float)


rp = resid("prod-like")
ri = resid("iso-exact")
dx = np.diff(xe)
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.75), gridspec_kw=dict(width_ratios=[1.25, 1, 1]))
# (a) where the absolute residual lives in energy: isotropic and angular parts, fuel and moderator
riso = rp.mean(-1, keepdims=True)
parts = {"moderator, angular part": (np.abs(rp - riso)[nf:].sum((0, 2)), "C0", "-"),
         "moderator, isotropic part": (np.abs(riso[nf:, :, 0]).sum(0) * len(mu), "C0", "--"),
         "fuel, angular part": (np.abs(rp - riso)[:nf].sum((0, 2)), "C3", "-"),
         "fuel, isotropic part": (np.abs(riso[:nf, :, 0]).sum(0) * len(mu), "C3", "--")}
for lab, (y, c, ls) in parts.items():
    ax[0].plot(E, y / du, color=c, ls=ls, lw=0.8, label=lab)
ax[0].set_xscale("log")
ax[0].set_yscale("log")
ax[0].set_xlim(1e-5, 1e7)
ax[0].set_ylim(1e-9, 3)
for e_ in CAS[1:-1]:
    ax[0].axvline(e_, color="0.6", lw=0.4, ls=":")
ax[0].set_xlabel("E (eV)")
ax[0].set_ylabel("|r| per unit lethargy")
ax[0].set_title("(a) production-like field")
ax[0].legend(fontsize=6.3, frameon=False, loc="lower left", ncol=1)


def emu(ax_, r, title, lo=4.0, hi=5.53e3):
    c = nf                                    # first moderator cell, next to the fuel
    sel = (E < hi) & (E > lo)
    R = r[c][sel] / du[sel, None] / (2.0 / len(mu))
    lim = np.abs(R).max()
    Es = E[sel]
    Eedge = np.concatenate([[hi], np.sqrt(Es[:-1] * Es[1:]), [lo]])
    mue = np.linspace(-1, 1, len(mu) + 1)
    p = ax_.pcolormesh(mue, Eedge, R, cmap="RdBu_r", norm=SymLogNorm(linthresh=lim * 1e-2, vmin=-lim, vmax=lim),
                       shading="flat", rasterized=True)
    ax_.set_yscale("log")
    ax_.set_ylim(lo, hi)
    ax_.set_xlabel(r"$\mu$ (+ = away from the fuel)")
    ax_.set_title(title)
    cb_ = fig.colorbar(p, ax=ax_, fraction=0.06, pad=0.02)
    cb_.ax.tick_params(labelsize=6.5)
    return p


emu(ax[1], rp, "(b) r(E, mu) next to the fuel,\n4 eV to 5.53 keV")
emu(ax[2], rp, "(c) the same cell,\nbelow 0.058 eV", lo=1e-5, hi=0.058)
ax[1].set_ylabel("E (eV)")
fig.tight_layout(w_pad=0.6)
fig.savefig(f"{figdir}/fig_ang_residual.pdf", dpi=220)
print("wrote", f"{figdir}/fig_ang_residual.pdf")

# summary table for the book (JSON)
rows = {}
for vn in ("iso-exact", "P0-cells", "EQ-merged", "prod-like", "coarse"):
    v = d["variants"][vn]
    sp, inj = v["samepoint"], v["injection"]
    ex = inj["capture per production (exact)"]
    co = inj["capture per production (coarse)"]
    th = lambda cl: sum(c["share"] for k, c in cl.items() if k.startswith("mod") and (k.endswith("0.625 eV") or k.endswith("0.28 eV") or k.endswith("0.14 eV") or k.endswith("0.058 eV")))
    rows[vn] = dict(
        norm_r=v["norm_r"], rho_r=v["rho_r"],
        mass_mod_epi=sp["mod 4-5530 eV"]["mass"], mass_mod_cold=sp["mod 1e-05-0.058 eV"]["mass"],
        mass_fuel_epi=sp["fuel 4-5530 eV"]["mass"], mass_mod_fast=sp["mod 821000-1e+07 eV"]["mass"],
        l1_mod_epi=sp["mod 4-5530 eV"]["l1_gain"], l1_mod_cold=sp["mod 1e-05-0.058 eV"]["l1_gain"],
        dc_mod_epi=sp["mod 4-5530 eV"]["dc"], dc_mod_cold=sp["mod 1e-05-0.058 eV"]["dc"],
        samedir_mod_epi=sp["mod 4-5530 eV"]["same_dir"], aniso_mod_epi=sp["mod 4-5530 eV"]["aniso"],
        thermal_share_coarse=th(co["classes"]), thermal_share_exact=th(ex["classes"]),
        epi_share_coarse=co["classes"]["mod 4-5530 eV"]["share"], epi_share_exact=ex["classes"]["mod 4-5530 eV"]["share"],
        fuelepi_share_coarse=co["classes"]["fuel 4-5530 eV"]["share"], fuelepi_share_exact=ex["classes"]["fuel 4-5530 eV"]["share"],
        gain_inj_coarse=co["total"]["gain_lethargy"], gain_inj_exact=ex["total"]["gain_lethargy"],
        gain_total_indep=ex["total"]["gain_total_indep_lethargy"], gain_total_coupled=ex["total"]["gain_total_coupled_lethargy"],
        transport_fraction=ex["total"]["transport_fraction_unpaired"],
        collided=v["collided"]["all"], fom0_ratio=v["rows"]["capture per production (ratio)"]["fom0"],
        fom0_capture=v["rows"]["U238 capture, fuel"]["fom0"],
        vR_ratio=v["rows"]["capture per production (ratio)"]["vR"], vA_ratio=v["rows"]["capture per production (ratio)"]["vA"],
        plain_thermal_share=th(inj["capture (exact)"]["classes"]))
json.dump(dict(preset=preset, k_inf=d["k_inf"], R=d["capture_per_production"], rows=rows),
          open(f"{figdir}/angular_summary.json", "w"), indent=1)
for k in rows["prod-like"]:
    print(f"{k:24s}", "  ".join(f"{rows[v][k]:8.3f}" for v in rows))
