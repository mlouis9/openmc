"""Figures for the second edition's foundations chapters (lab geometry, cross sections, elastic
kinematics, variance production). Run from this directory with the laboratory on the path:
    PYTHONPATH=../../theory_lab python3 make_figs_ed2.py   (in the repository)
"""
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

LAB = os.environ.get("LAB", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "theory_lab"))
sys.path.insert(0, LAB)
from rmc_lab.angular import Grid2, nuclides2, PRESETS2, mu_lab_of_mu_cm  # noqa: E402
from rmc_lab.lattice import PRESETS, fuel_widths  # noqa: E402

plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 9, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6})
FUEL, MOD, RIM = "#f2b880", "#bcd6ee", "#d7301f"

# ---------------------------------------------------------------- geometry
fig, ax = plt.subplots(3, 1, figsize=(7.2, 3.6), gridspec_kw=dict(hspace=0.75))
cases = [("water lattice (laboratory v1)", PRESETS["water"].fuel_half, PRESETS["water"].mod_half, 7, 5),
         ("graphite lattice (laboratory v1)", PRESETS["graphite"].fuel_half, PRESETS["graphite"].mod_half, 7, 5),
         ("g30 slab (laboratory v2)", PRESETS2["g30slab"].fuel_half, PRESETS2["g30slab"].mod_half, 7, 16)]
for a, (name, fh, mh, nf, nm) in zip(ax, cases):
    wf = fuel_widths(fh, nf, 0.03)
    if "v2" in name:
        wm = np.geomspace(1.0, 12.0, nm); wm = wm / wm.sum() * mh
    else:
        wm = np.geomspace(1.0, 3.0, nm); wm = wm / wm.sum() * mh
    xe = np.concatenate([[0], np.cumsum(np.concatenate([wf, wm]))])
    for i in range(len(xe) - 1):
        col = FUEL if i < nf else MOD
        if i == nf - 1:
            col = RIM
        a.add_patch(Rectangle((xe[i], 0), xe[i + 1] - xe[i], 1, facecolor=col, edgecolor="white", lw=0.8))
    a.set_xlim(-0.05, xe[-1] + 0.05)
    a.set_ylim(-0.15, 1.15)
    a.set_yticks([])
    for s in ("left", "right", "top"):
        a.spines[s].set_visible(False)
    a.set_title(name, loc="left", fontsize=8.5)
    a.annotate("", xy=(0, 1.08), xytext=(0, -0.08), arrowprops=dict(arrowstyle="-", lw=1.6, color="0.2"))
    a.annotate("", xy=(xe[-1], 1.08), xytext=(xe[-1], -0.08), arrowprops=dict(arrowstyle="-", lw=1.6, color="0.2"))
    a.text(xe[nf] / 2, 0.45, "fuel", ha="center", fontsize=7.5)
    a.text((xe[nf] + xe[-1]) / 2, 0.45, "moderator", ha="center", fontsize=7.5)
ax[-1].set_xlabel("x (cm); reflective planes at both ends (black bars); the outermost fuel cell (red) is the rim", fontsize=7.5)
fig.savefig("figs/fig_geometry.pdf", bbox_inches="tight")

# ---------------------------------------------------------------- cross sections
g = Grid2()
nuc = nuclides2(g, 900.0)
E = g.E
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
A8, ss8, sc8, sf8, _ = nuc["U238"]
_, ss5, sc5, sf5, _ = nuc["U235"]
ax[0].loglog(E, sc8, color="#d7301f", lw=0.7, label=r"U-238 capture $\sigma_\gamma$")
ax[0].loglog(E, ss8, color="#7f2704", lw=0.5, alpha=0.7, label=r"U-238 elastic $\sigma_s$")
ax[0].loglog(E, sf5, color="#2171b5", lw=0.8, label=r"U-235 fission $\sigma_f$")
ax[0].loglog(E, nuc["C12"][1], color="0.3", lw=0.8, ls="--", label=r"C-12 elastic $\sigma_s$")
ax[0].set_xlim(1e-5, 1e7)
ax[0].set_ylim(1e-2, 2e4)
ax[0].set_xlabel("E (eV)")
ax[0].set_ylabel("microscopic cross section (b)")
ax[0].set_title("(a) laboratory nuclear data (U-238 at 900 K)")
ax[0].legend(fontsize=6.5, frameon=False, loc="upper right")
sel = (E > 4) & (E < 40)
ax[1].semilogy(E[sel], sc8[sel], color="#d7301f", lw=0.9, label="capture")
ax[1].semilogy(E[sel], ss8[sel], color="#7f2704", lw=0.7, alpha=0.7, label="elastic (with interference)")
L = PRESETS2["g30slab"]
NA = 0.6022
n_u = 10.4 * NA / (238.0 * 0.97 + 235.0 * 0.03 + 32.0)
St = n_u * 0.97 * (ss8 + sc8) + n_u * 0.03 * (ss5 + sc5 + sf5) + 2 * n_u * 3.8
tau = St * 4 * L.fuel_half   # mean chord of the slab fuel (4a) = the pin's 4V/S
ax2 = ax[1].twinx()
ax2.semilogy(E[sel], tau[sel], color="0.4", lw=0.6, ls=":")
ax2.set_ylabel("optical mean chord of the fuel", color="0.35", fontsize=7.5)
ax2.tick_params(labelsize=7, colors="0.35")
ax[1].set_xlabel("E (eV)")
ax[1].set_ylabel("cross section (b)")
ax[1].set_title("(b) the 6.67, 20.9 and 36.7 eV resonances")
ax[1].legend(fontsize=6.5, frameon=False, loc="upper left")
fig.tight_layout()
fig.savefig("figs/fig_xs.pdf")

# ---------------------------------------------------------------- kinematics
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6))
for A, col, lab in ((1.0, "#2171b5", "H-1"), (11.9, "0.2", "C-12"), (236.0, "#d7301f", "U-238")):
    alpha = ((A - 1) / (A + 1)) ** 2
    xfrac = np.linspace(0, 1, 801)                  # fraction of the allowed energy loss
    ratio = 1 - xfrac * (1 - alpha)                  # E/E'
    muc = (2 * ratio - 1 - alpha) / (1 - alpha)
    mul = np.sqrt(ratio) if A == 1.0 else mu_lab_of_mu_cm(muc, A)
    ax[0].plot(xfrac, mul, color=col, lw=1.1, ls="--" if A > 200 else "-",
               label=f"{lab}: $E/E'$ from 1 to {alpha:.3g}")
ax[0].set_xlabel(r"fraction of the allowed energy loss, $(1-E/E')/(1-\alpha)$")
ax[0].set_ylabel(r"lab scattering cosine $\mu_0$")
ax[0].set_title(r"(a) energy fixes the angle")
ax[0].legend(fontsize=6.8, frameon=False, loc="lower left")
ax[0].grid(alpha=0.25, lw=0.5)
A = 11.9
alpha = ((A - 1) / (A + 1)) ** 2
du = np.linspace(0, -np.log(alpha), 400)
muc = (2 * np.exp(-du) - 1 - alpha) / (1 - alpha)
ax[1].plot(du, mu_lab_of_mu_cm(muc, A), color="#f47230", lw=1.1, label=r"$\mu_0(\Delta u)$, C-12")
ax[1].plot(du, np.abs(mu_lab_of_mu_cm(muc, A)), color="#f47230", lw=0.8, ls=":", label=r"$|\mu_0(\Delta u)|$")
ax[1].axhline(0.056, color="#2171b5", lw=0.8, ls="--")
ax[1].text(0.335, 0.1, r"mean $\mu_0=2/(3A)=0.056$", ha="right", fontsize=7, color="#2171b5")
ax[1].set_xlabel(r"lethargy gain $\Delta u$")
ax[1].set_title(r"(b) carbon: small mean, large magnitude")
ax[1].legend(fontsize=6.8, frameon=False, loc="lower left")
ax[1].grid(alpha=0.25, lw=0.5)
fig.tight_layout()
fig.savefig("figs/fig_kinematics.pdf")

# ---------------------------------------------------------------- variance production
d = np.load(os.path.join(LAB, "_cache/variance_profiles.npz"))
E, du, nf = d["E"], d["du"], int(d["nf"])
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7))
for key, col, lab in (("analog_src", "0.15", r"analog: $Q\,\Gamma$ (all choices)"),
                      ("res_inj", "#f47230", r"residual: injection $|r|_1|r|g^2$"),
                      ("res_tr", "#2171b5", r"residual: transport $|r|_1 Q_{\rm abs}\Gamma$")):
    y = d[key]
    ax[0].loglog(E, np.maximum(y.sum(0) / du, 1e-14), color=col, lw=0.8, label=lab)
ax[0].set_xlim(1e-5, 1e7)
ax[0].set_ylim(1e-6, 10)
ax[0].set_xlabel("E (eV)")
ax[0].set_ylabel("second moment produced per lethargy")
ax[0].set_title("(a) where variance is produced, by energy")
ax[0].legend(fontsize=6.5, frameon=False, loc="upper left", bbox_to_anchor=(0.0, 1.0))
cells = np.arange(d["analog_src"].shape[0])
xe = d["x_edges"]
xm = 0.5 * (xe[1:] + xe[:-1])
dx = np.diff(xe)
for key, col, lab in (("analog_src", "0.15", "analog"), ("res_inj", "#f47230", "residual injection"),
                      ("res_tr", "#2171b5", "residual transport")):
    ax[1].step(xe[:-1], d[key].sum(1) / dx, where="post", color=col, lw=0.9, label=lab)
ax[1].axvspan(0, xe[nf], color=FUEL, alpha=0.35, lw=0)
ax[1].set_yscale("log")
ax[1].set_xlabel("x (cm)")
ax[1].set_ylabel("per unit length")
ax[1].set_title("(b) and by position (fuel shaded)")
ax[1].legend(fontsize=6.5, frameon=False, loc="upper right")
fig.tight_layout()
fig.savefig("figs/fig_variance_production.pdf")
print("ok")
