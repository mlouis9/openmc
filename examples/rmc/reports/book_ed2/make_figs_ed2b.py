"""Figures for Parts III-VI of the second edition (new figures only; reused
Volume I/II figures are copied into figs/ unchanged)."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "figs")
plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 9, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "font.family": "serif", "mathtext.fontset": "cm",
                     "axes.spines.top": False, "axes.spines.right": False})
BLU, ORG, AQU, VIO, INK, INK2 = "#257de0", "#f47230", "#00b894", "#6a4ce2", "#191919", "#666666"


def fig_norms():
    """Weak, strong and transport norms of one residual: a self-shielding dip."""
    u = np.linspace(0.0, 1.0, 2001)
    du = u[1] - u[0]
    # true emission: flat with a resonance dip; field: the group (region) average
    truth = 1.0 - 0.55 * np.exp(-0.5 * ((u - 0.5) / 0.045) ** 2)
    field = np.full_like(u, truth.mean())
    r = truth - field                      # residual (sign: what the field misses)
    rp, rm = np.clip(r, 0, None), np.clip(-r, 0, None)
    l1 = (np.abs(r) * du).sum()
    weak = (r * du).sum()
    Fp, Fm = np.cumsum(rp) * du, np.cumsum(rm) * du
    W1 = (np.abs(Fp - Fm) * du).sum()

    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.5), constrained_layout=True)
    a = ax[0]
    a.plot(u, truth, color=INK, lw=1.0, label="true emission")
    a.plot(u, field, color=INK2, lw=1.0, ls="--", label="field (group average)")
    a.set_xlabel("lethargy within one group")
    a.set_ylabel("emission (arb.)")
    a.set_title("(a) a consistent field near a resonance")
    a.legend(frameon=False, loc="lower left", fontsize=7.5)
    a.set_ylim(0.35, 1.12)

    b = ax[1]
    b.fill_between(u, 0, rp, color=BLU, alpha=0.55, lw=0, label=r"$r^+$")
    b.fill_between(u, 0, -rm, color=ORG, alpha=0.55, lw=0, label=r"$-r^-$")
    b.axhline(0, color=INK2, lw=0.5)
    # transport arrows: monotone map from r+ quantiles to r- quantiles
    tot = Fp[-1]
    for qq in np.linspace(0.08, 0.92, 8):
        x0 = np.interp(qq * tot, Fp, u)
        x1 = np.interp(qq * tot, Fm, u)
        y0 = np.interp(x0, u, rp) * 0.5
        y1 = -np.interp(x1, u, rm) * 0.5
        b.annotate("", xy=(x1, y1), xytext=(x0, y0),
                   arrowprops=dict(arrowstyle="-|>", color=VIO, lw=0.6,
                                   shrinkA=0, shrinkB=0, mutation_scale=6))
    b.set_xlabel("lethargy within one group")
    b.set_ylabel("residual $r$")
    b.set_title("(b) three sizes of the same residual")
    b.text(0.03, 0.42, "weak (net residual): 0\n"
           f"strong: $|r|_1={l1:.3f}$\n"
           f"transport: $W_1={W1:.4f}$",
           transform=b.transAxes, va="top", fontsize=7.5,
           bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=INK2, lw=0.4))
    b.legend(frameon=False, loc="lower right", fontsize=7.5)
    fig.savefig(os.path.join(OUT, "fig_norms.pdf"))
    plt.close(fig)
    print("norms: weak", weak, "l1", l1, "W1", W1)


LAB = os.environ.get("LAB", os.path.join(HERE, "..", "..", "theory_lab"))


def _lab():
    import sys
    sys.path.insert(0, LAB)
    from rmc_lab.angular import Grid2, nuclides2, mu_lab_of_mu_cm
    return Grid2, nuclides2, mu_lab_of_mu_cm


def fig_windows():
    """Lethargy steps of H, C and U-238 against the 6.67 eV resonance."""
    Grid2, nuclides2, _ = _lab()
    g = Grid2()
    nuc = nuclides2(g, 900.0)
    E = g.E
    A8, ss8, sc8, sf8, _ = nuc["U238"]
    u = np.log(1e7 / E)
    sel = (E > 3.5) & (E < 12.0)
    fig, ax = plt.subplots(figsize=(7.0, 2.5), constrained_layout=True)
    ax.semilogy(u[sel], (ss8 + sc8)[sel], color=INK, lw=0.9, label="U-238 total, 900 K")
    tot = ss8 + sc8
    inres = sel & (tot > 100.0) & (np.abs(E - 6.674) < 1.0)
    ul, uh = u[inres].min(), u[inres].max()
    ax.annotate("", xy=(uh, 60), xytext=(ul, 60), arrowprops=dict(arrowstyle="|-|", color=INK2, lw=0.8, mutation_scale=3))
    ax.text(uh + 0.01, 52, f"$\\sigma>100$ b over $\\Delta u={uh-ul:.3f}$", fontsize=7, color=INK2, va="center")
    steps = [("U-238", 236.0, ORG), ("C-12", 11.9, VIO), ("H-1", 1.0, BLU)]
    ylev = [2.5e3, 6.0e2, 1.5e2]
    for (name, A, col), yl in zip(steps, ylev):
        alpha = ((A - 1) / (A + 1)) ** 2
        w = -np.log(alpha) if alpha > 0 else 10.0
        x0 = ul
        x1 = min(x0 + w, u[sel].max())
        ax.annotate("", xy=(x1, yl), xytext=(x0, yl),
                    arrowprops=dict(arrowstyle="-|>" if alpha > 0 else "->", color=col, lw=1.2, mutation_scale=7))
        lab = f"{name}: largest step {w:.3f}" if alpha > 0 else f"{name}: any step"
        ax.text(x0 - 0.01, yl, lab, fontsize=7, color=col, ha="right", va="center")
    ax.set_xlabel(r"lethargy $u=\ln(10\,\mathrm{MeV}/E)$")
    ax.set_ylabel("cross section (b)")
    ax.set_title("one scattering's largest lethargy step against the width of the 6.67 eV resonance")
    ax.set_xlim(u[sel].min(), u[sel].max())
    ax.legend(frameon=False, loc="lower left", fontsize=7)
    fig.savefig(os.path.join(OUT, "fig_windows.pdf"))
    plt.close(fig)


def fig_K1():
    """Carbon's P0 and P1 transfer kernels in lethargy gain and their running integrals."""
    _, _, mu_lab_of_mu_cm = _lab()
    A = 11.9
    alpha = ((A - 1) / (A + 1)) ** 2
    du = np.linspace(0, -np.log(alpha), 2001)
    p = np.exp(-du) / (1 - alpha)               # density of lethargy gain (isotropic CM)
    muc = (2 * np.exp(-du) - 1 - alpha) / (1 - alpha)
    mu0 = mu_lab_of_mu_cm(muc, A)
    k1 = p * mu0
    d = du[1] - du[0]
    c0 = np.cumsum(p) * d
    c1 = np.cumsum(k1) * d
    ca = np.cumsum(np.abs(k1)) * d
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.5), constrained_layout=True)
    a = ax[0]
    a.plot(du, p, color=INK, lw=1.0, label=r"$K_0$: density of lethargy gain")
    a.plot(du, k1, color=ORG, lw=1.1, label=r"$K_1=K_0\,P_1(\mu_0)$")
    a.axhline(0, color=INK2, lw=0.5)
    a.set_xlabel(r"lethargy gain $\Delta u$")
    a.set_ylabel("kernel per unit lethargy")
    a.set_title("(a) carbon: the P1 kernel changes sign")
    a.legend(frameon=False, fontsize=7, loc="lower left")
    b = ax[1]
    b.plot(du, c0, color=INK, lw=1.0, label=r"$\int K_0$")
    b.plot(du, c1, color=ORG, lw=1.1, label=r"$\int K_1$ (mean cosine)")
    b.plot(du, ca, color=ORG, lw=0.9, ls="--", label=r"$\int |K_1|$ (mean absolute cosine)")
    b.set_xlabel(r"lethargy gain $\Delta u$")
    b.set_title("(b) running integrals")
    b.text(du[-1], c1[-1] + 0.03, f"{c1[-1]:.3f}", ha="right", fontsize=7, color=ORG)
    b.text(du[-1], ca[-1] + 0.03, f"{ca[-1]:.3f}", ha="right", fontsize=7, color=ORG)
    b.legend(frameon=False, fontsize=7, loc="center left")
    fig.savefig(os.path.join(OUT, "fig_K1.pdf"))
    plt.close(fig)
    print("K1: mean mu0", c1[-1], "mean |mu0|", ca[-1])


def fig_coupling():
    """(a) Maximal coupling: overlap of two next-state laws. (b) Quantile pairing."""
    x = np.linspace(-4, 6, 2001)
    dx = x[1] - x[0]
    mu = np.exp(-0.5 * (x / 1.0) ** 2) / np.sqrt(2 * np.pi)
    nu = np.exp(-0.5 * ((x - 1.4) / 1.2) ** 2) / (1.2 * np.sqrt(2 * np.pi))
    ov = np.minimum(mu, nu)
    tv = 1 - ov.sum() * dx
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.5), constrained_layout=True)
    a = ax[0]
    a.fill_between(x, 0, ov, color=VIO, alpha=0.35, lw=0, label=f"overlap $=1-d_{{TV}}={1-tv:.2f}$")
    a.plot(x, mu, color=BLU, lw=1.1, label=r"law of the $+$ member")
    a.plot(x, nu, color=ORG, lw=1.1, ls="--", label=r"law of the $-$ member")
    a.set_xlabel("next state (one coordinate)")
    a.set_ylabel("density")
    a.set_title("(a) the most often two particles can meet")
    a.legend(frameon=False, fontsize=7, loc="upper right")
    a.set_ylim(0, 0.55)
    # (b) quantile pairing of positive and negative residual along lethargy, importance values
    u = np.linspace(0, 1, 801)
    du = u[1] - u[0]
    truth = 1.0 - 0.55 * np.exp(-0.5 * ((u - 0.5) / 0.045) ** 2)
    r = truth - truth.mean()
    rp, rm = np.clip(r, 0, None), np.clip(-r, 0, None)
    g = 1.0 + 0.6 * u + 0.25 * np.sin(6 * u)            # a smooth importance across the group
    Fp, Fm = np.cumsum(rp) * du, np.cumsum(rm) * du
    m = Fp[-1]
    qs = (np.arange(400) + 0.5) / 400 * m
    up = np.interp(qs, Fp, u)
    um = np.interp(qs, Fm, u)
    b = ax[1]
    b.plot(u, g, color=INK, lw=1.0, label=r"importance $g(u)$")
    for k in range(0, 400, 40):
        b.plot([up[k], um[k]], [np.interp(up[k], u, g), np.interp(um[k], u, g)], color=VIO, lw=0.6)
        b.plot(up[k], np.interp(up[k], u, g), "o", ms=2.5, color=BLU)
        b.plot(um[k], np.interp(um[k], u, g), "s", ms=2.5, color=ORG)
    gp = np.interp(up, u, g)
    gm = np.interp(um, u, g)
    unp = (np.abs(r) * du).sum() * (np.abs(r) * g ** 2 * du).sum()
    pair = 2 * m * m * np.mean((gp - gm) ** 2) / 2  # mass m per side, pairs of weight m
    b.set_xlabel("lethargy within the group")
    b.set_title("(b) pairing by quantile: pay $g_+-g_-$, not $g$")
    b.text(0.02, 0.97, f"injection second moment per sample\nunpaired: {unp:.4f}\npaired: {m*m*np.mean((gp-gm)**2):.6f}",
           transform=b.transAxes, va="top", fontsize=7)
    b.legend(frameon=False, fontsize=7, loc="lower right")
    fig.savefig(os.path.join(OUT, "fig_coupling.pdf"))
    plt.close(fig)
    print("coupling: TV", tv, "unpaired", unp, "paired", m * m * np.mean((gp - gm) ** 2))


def fig_costmodel():
    """(a) FOM against evaluation cost for laboratory fields. (b) Two-component population model."""
    import json
    d = json.load(open(os.path.join(LAB, "_cache", "angular_pl_g30slab.json")))
    rows = [("production-like", "prod-like (P0)", INK2, "-"),
            ("+ region $P_1$", "prod-like + P1 (region)", INK, "--"),
            ("exact isotropic", "P0 exact", BLU, "-"),
            ("exact iso. + region $P_1$", "P0 exact + P1 (region)", VIO, "-"),
            ("exact $P_1$", "P1 exact", AQU, ":")]
    c = np.logspace(-1, 2.3, 300)
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.6), constrained_layout=True)
    a = ax[0]
    for lab, key, col, ls in rows:
        r = d["fields"][key]["rows"]["capture per production (ratio)"]
        f0, rho = r["fom0"], r["cR_over_cA"]
        a.loglog(c, f0 * rho / (c + rho), color=col, ls=ls, lw=1.1, label=lab)
    a.axhline(1, color=INK2, lw=0.5)
    for cc, t, yy in ((9, "marginal", 900), (30, "average", 250)):
        a.axvline(cc, color=ORG, lw=0.7, ls=":")
        a.text(cc * 1.08, yy, t, fontsize=6.5, color=ORG, va="top")
    a.set_xlabel(r"evaluation cost per state $c_{\mathrm{res}}/c_A$")
    a.set_ylabel("FOM ratio, capture per production")
    a.set_title("(a) FOM against evaluation cost (laboratory fields)")
    a.legend(frameon=False, fontsize=6.3, loc="lower left")
    b = ax[1]
    N = np.logspace(0, np.log10(8), 200)
    T0, cN = 0.82, 0.18
    for share, col in ((0.34, VIO), (0.47, INK2), (0.82, ORG)):
        aa, bb = share, 1 - share
        g = (aa + bb) * (T0 + cN) / ((aa / N + bb) * (T0 + cN * N))
        b.semilogx(N, g, color=col, lw=1.1, label=f"drawn share {share:.2f}")
        ns = np.sqrt(aa * T0 / (bb * cN))
        if ns <= 8:
            gs = (aa + bb) * (T0 + cN) / ((aa / ns + bb) * (T0 + cN * ns))
            b.plot(ns, gs, "o", color=col, ms=3.5)
    b.axhline(1, color=INK2, lw=0.5)
    b.set_xlabel("population factor $N$ (bank and add-back draws)")
    b.set_ylabel("FOM relative to $N=1$")
    b.set_title("(b) more draws, fixed time share 0.82")
    b.legend(frameon=False, fontsize=7, loc="upper left")
    b.set_xticks([1, 2, 4, 8]); b.set_xticklabels(["1", "2", "4", "8"]); b.minorticks_off()
    fig.savefig(os.path.join(OUT, "fig_costmodel.pdf"))
    plt.close(fig)


if __name__ == "__main__":
    import sys
    which = sys.argv[1:] or ["norms", "windows", "K1", "coupling", "costmodel"]
    for w in which:
        globals()["fig_" + w]()
