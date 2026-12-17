"""Low-order models of the laboratory lattice and the CE field they define.

A low-order model is (i) a coarse discretization -- G energy groups and either the
fine cell mesh or one region per material -- with group constants obtained from a
*weighting spectrum*, and (ii) a *lift* that turns its group emission rates into a
function on the fine (continuous-energy) grid. The lifted emission is the field Q0,
and its residual r = q + B Q0 - Q0 is what a residual Monte Carlo method samples.

Weightings (how the group constants are made):
  "ID"  infinite dilution: 1/E flux in every cell (no self-shielding at all);
  "NR"  equivalence theory: the narrow-resonance fuel flux with a Wigner escape
        cross section and a slab Dancoff factor, 1/E in the moderator;
  "EQ"  consistent: reaction rates and first-collision probabilities collapsed with
        the exact high-order solution, so the low order reproduces every region-group
        rate of the high order exactly ("perfect equivalence").

Lifts (how the field gets its within-group energy shape):
  "flat"     constant per unit lethargy (the shape of the slowing-down density in the
             narrow-resonance limit);
  "material" the exact high-order emission shape averaged over each material;
  "rim"      as "material", but exact per cell in the outer `rim_cells` fuel cells;
  "cell"     exact per cell (with EQ on the fine mesh this reproduces Q exactly).
"""
from __future__ import annotations

import numpy as np
from .lattice import SlabLattice, slab_cp, E3

GROUPS = {
    2: [1e7, 300.0, 0.625],
    4: [1e7, 1e5, 300.0, 4.0, 0.625],
    8: [1e7, 8.21e5, 5.53e3, 300.0, 100.0, 40.0, 15.0, 4.0, 0.625],
}


def uniform_lethargy_groups(G, E_hi=1e7, E_lo=0.625):
    return list(np.geomspace(E_hi, E_lo, G + 1))


def group_edges(G):
    return GROUPS.get(G, uniform_lethargy_groups(G))


class LowOrder:
    def __init__(self, L: SlabLattice, Q_ho, C_ho, q, G=8, mesh="fine", weighting="EQ",
                 lift="flat", rim_cells=2):
        self.L, self.G_req = L, G
        g = L.grid
        edges = group_edges(G)
        self.gi = g.group_index(edges)                      # (Ne,) slowing groups + thermal
        self.G = int(self.gi.max()) + 1
        Nc, Ne = L.Nc, g.n
        # regions
        if mesh == "fine":
            self.reg = np.arange(Nc)
        elif mesh == "coarse":
            self.reg = np.where(np.isin(np.arange(Nc), L.fuel), 0, 1)
        else:
            raise ValueError(mesh)
        self.NR_ = int(self.reg.max()) + 1
        Vr = np.bincount(self.reg, weights=L.V)
        du = np.concatenate([g.du, [1.0]])
        # weighting flux Phi(c, e) per cell (volume-integrated)
        if weighting == "ID":
            Phi = np.ones((Nc, 1)) * du[None, :] * L.V[:, None]
        elif weighting == "NR":
            Phi = np.ones((Nc, 1)) * du[None, :] * L.V[:, None]
            a = L.spec.fuel_half
            lbar = 4.0 * a                                  # 4V/S for a slab of thickness 2a
            mod = L.mod[0]
            sig_mod = L.sig_t[mod, g.thermal - 1]           # moderator total xs, just above E_th
            C_d = 2.0 * float(E3(np.array([sig_mod * 2 * L.spec.mod_half]))[0])
            sig_e = (1.0 - C_d) / lbar
            sp = sum(L.N[k][L.fuel[0]] * L.nuc[k].sig_s[0] for k in ("U238", "U235", "O16"))
            for c in L.fuel:
                Phi[c, :g.thermal] *= (sp + sig_e) / (L.sig_t[c, :g.thermal] + sig_e)
            self.dancoff, self.sig_escape = C_d, sig_e
        elif weighting == "EQ":
            Phi = C_ho / L.sig_t
        else:
            raise ValueError(weighting)
        self.weighting, self.mesh, self.lift = weighting, mesh, lift
        # region-group constants
        RG = lambda arr: np.array([[arr[np.ix_(self.reg == R, self.gi == gg)].sum()
                                    for gg in range(self.G)] for R in range(self.NR_)])
        phiRG = RG(Phi)
        self.sig_t_RG = RG(Phi * L.sig_t) / phiRG
        # transfer: X[R, g, g'] macroscopic scattering g -> g'
        X = np.zeros((self.NR_, self.G, self.G))
        for k in L.kernels:
            Sg = k["S"] * L.sig_t * Phi                          # scattering rate density (Nc, Ne)
            # collapse outgoing bins to groups
            Tg = np.zeros((Ne, self.G))
            for gg in range(self.G):
                Tg[:, gg] = k["T"][:, self.gi == gg].sum(axis=1)
            for R in range(self.NR_):
                rows = (self.reg == R)
                contrib = Sg[rows].sum(axis=0)                  # (Ne,)
                for gg in range(self.G):
                    sel = self.gi == gg
                    X[R, gg, :] += contrib[sel] @ Tg[sel]
        self.S_RG = X / (self.sig_t_RG * phiRG)[:, :, None]     # per-collision probability
        # first-collision probabilities per group
        if weighting == "EQ":
            Pg = np.zeros((self.G, self.NR_, self.NR_))
            for gg in range(self.G):
                sel = self.gi == gg
                for R in range(self.NR_):
                    rows = self.reg == R
                    wq = Q_ho[np.ix_(rows, sel)]                   # (nr, ne)
                    PP = L.P[sel][:, rows, :]                       # (ne, nr, Nc)
                    num = np.einsum("ce,ecj->j", wq, PP)
                    Pg[gg, R, :] = np.bincount(self.reg, weights=num, minlength=self.NR_) / wq.sum()
        else:
            dxR = Vr
            Pg = slab_cp(dxR, self.sig_t_RG).copy()                 # (G, NR, NR)
            Pg /= Pg.sum(axis=2, keepdims=True)
        self.P_RG = Pg
        # low-order solve: Q_LO[R, g] = q[R, g] + sum P_g[R', R] S_{g->g'}... (dense)
        n = self.NR_ * self.G
        # B[(R2, g2), (R, g)] = P_g[R, R2] * S_{g -> g2}(R2)
        B = np.einsum("gRs,sgh->shRg", Pg, self.S_RG).reshape(n, n)
        qRG = RG(q)
        QLO = np.linalg.solve(np.eye(n) - B, qRG.reshape(-1)).reshape(self.NR_, self.G)
        self.Q_LO, self.B_LO = QLO, B
        # lift to the fine grid
        lam = np.zeros((Nc, Ne))
        if lift == "flat":
            base = np.ones((Nc, 1)) * du[None, :]
        elif lift in ("material", "rim"):
            base = np.zeros((Nc, Ne))
            for mat in (L.fuel, L.mod):
                base[mat] = Q_ho[mat].sum(axis=0)[None, :]
            if lift == "rim":
                for c in L.fuel[-rim_cells:]:
                    base[c] = Q_ho[c]
        elif lift == "cell":
            base = Q_ho.copy()
        else:
            raise ValueError(lift)
        base = np.maximum(base, 1e-300)
        for gg in range(self.G):
            sel = self.gi == gg
            lam[:, sel] = base[:, sel] / base[:, sel].sum(axis=1, keepdims=True)
        # spatial split of region emission: flat source (proportional to volume)
        vfrac = L.V / Vr[self.reg]
        self.Q0 = QLO[self.reg][:, self.gi] * vfrac[:, None] * lam
        self.label = f"{weighting}-{self.G - 1}G+th/{mesh}/{lift}"

    def residual(self, q):
        L = self.L
        return q + L.apply_B(self.Q0) - self.Q0
