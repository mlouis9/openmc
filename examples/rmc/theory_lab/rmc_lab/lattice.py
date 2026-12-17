"""The high-order model: a 1D slab lattice with flat-source collision probabilities
on a fine spatial mesh and the fine lethargy grid of physics.py.

States. An *emission state* z = (c, e) is "a neutron emitted isotropically and
uniformly in cell c, in energy bin e". A *collision state* y = (c', e) is "a neutron
colliding in cell c' in bin e". The one-collision operator in emission-density form is

    B(z'|z) = P_e[c, c'] * sum_n S_n(c', e) T_n[e, e'],    z' = (c', e'),

with P_e the cell-to-cell first-collision probability (reflective images summed),
S_n = Sigma_{s,n}/Sigma_t the scattering probability on nuclide n and T_n the elastic
transfer matrix. Fission terminates the history (it is scored, not followed): the
laboratory studies the *inner* problem of one fission generation, Q = q + B Q, which is
where self-shielding lives. The outer (fission-source) iteration is analyzed separately.

Everything is exact on this discrete model: forward() solves Q = q + BQ by a single
sweep down in energy (only the thermal pool and within-bin scattering need a small
linear solve), adjoint() solves g = a0 + B^T g by a sweep up in energy, and the second
moments of the collision estimator follow from the same sweep with another source.
"""
from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from scipy.special import exp1

from .physics import EnergyGrid, make_nuclides, elastic_transfer, watt_chi


def E3(x):
    """Exponential integral E_3 for x >= 0 (E_3(0) = 1/2)."""
    x = np.asarray(x, dtype=float)
    out = np.empty_like(x)
    small = x < 1e-12
    out[small] = 0.5
    xs = x[~small]
    out[~small] = 0.5 * ((1.0 - xs) * np.exp(-xs) + xs * xs * exp1(xs))
    return out


def slab_cp(dx, sig_t, tau_cut=28.0):
    """First-collision probabilities for an infinite slab lattice whose half-period is
    the cell list dx (reflective at both ends), for every energy at once.

    dx: (Nc,) widths [cm]; sig_t: (Nc, Ne) total cross sections [1/cm].
    Returns P: (Ne, Nc, Nc) with P[e, i, j] = probability that a neutron born uniformly
    and isotropically in cell i has its first collision in (any image of) cell j.
    """
    Nc, Ne = sig_t.shape
    tau = sig_t * dx[:, None]                           # (Nc, Ne)
    P = np.zeros((Ne, Nc, Nc))
    for i in range(Nc):
        ti = tau[i]
        P[:, i, i] += 1.0 - (0.5 - E3(ti)) / ti
        for direction in (+1, -1):
            gap = np.zeros(Ne)
            # unfolded sequence of cells starting next to i in this direction
            pos, d = i, direction
            while True:
                nxt = pos + d
                if nxt < 0 or nxt >= Nc:      # reflect: the image repeats the edge cell
                    d = -d
                    nxt = pos
                j = nxt
                tj = tau[j]
                P[:, i, j] += (E3(gap) - E3(gap + ti) - E3(gap + tj) + E3(gap + ti + tj)) / (2.0 * ti)
                gap = gap + tj
                pos = j
                if gap.min() > tau_cut:
                    break
    return P


@dataclass
class LatticeSpec:
    name: str
    fuel_half: float            # fuel half-thickness a [cm]
    mod_half: float             # moderator half-thickness [cm]
    enrich: float = 0.03        # U-235 atom fraction of U
    moderator: str = "water"    # water | graphite | sodium
    mod_density: float = 0.74   # g/cc for water, 1.70 graphite, 0.85 sodium
    n_fuel: int = 7             # fuel cells (geometric refinement toward the rim)
    n_mod: int = 5
    rim_ratio: float = 0.03     # width of the rim cell relative to the central cell
    T_fuel: float = 900.0
    T_mod: float = 600.0
    trace_density: float = 1e-10  # atom fraction of the trace absorbers (responses only)


PRESETS = {
    "water": LatticeSpec("water", fuel_half=0.41, mod_half=0.65, moderator="water",
                         mod_density=0.74, enrich=0.03),
    "graphite": LatticeSpec("graphite", fuel_half=0.41, mod_half=1.9, moderator="graphite",
                            mod_density=1.70, enrich=0.03),
    "fast": LatticeSpec("fast", fuel_half=0.35, mod_half=0.25, moderator="sodium",
                        mod_density=0.85, enrich=0.20),
}


def fuel_widths(a, n, ratio):
    """Widths of n fuel cells from the centre (x=0) to the rim (x=a), shrinking
    geometrically so that the last width is `ratio` times the first; the outermost
    cell resolves the rim shell where resonance capture concentrates."""
    w = np.geomspace(1.0, ratio, n) if n > 1 else np.ones(1)
    return w / w.sum() * a


class SlabLattice:
    """Assembled high-order model."""

    def __init__(self, spec: LatticeSpec, grid: EnergyGrid | None = None):
        self.spec = spec
        self.grid = grid or EnergyGrid()
        g = self.grid
        self.nuc = make_nuclides(g, T_fuel=spec.T_fuel, T_mod=spec.T_mod)
        # geometry
        wf = fuel_widths(spec.fuel_half, spec.n_fuel, spec.rim_ratio)
        wm = np.full(spec.n_mod, spec.mod_half / spec.n_mod)
        # refine the moderator next to the fuel a little as well
        if spec.n_mod > 2:
            wm = np.geomspace(1.0, 3.0, spec.n_mod)
            wm = wm / wm.sum() * spec.mod_half
        self.dx = np.concatenate([wf, wm])
        self.Nc = len(self.dx)
        self.fuel = np.arange(spec.n_fuel)
        self.mod = np.arange(spec.n_fuel, self.Nc)
        self.x_edges = np.concatenate([[0.0], np.cumsum(self.dx)])
        self.x_mid = 0.5 * (self.x_edges[1:] + self.x_edges[:-1])
        # number densities [1/(b cm)]
        NA = 0.6022
        N = {k: np.zeros(self.Nc) for k in self.nuc}
        rho_uo2 = 10.4
        n_u = rho_uo2 * NA / (238.0 * (1 - spec.enrich) + 235.0 * spec.enrich + 32.0)
        N["U235"][self.fuel] = n_u * spec.enrich
        N["U238"][self.fuel] = n_u * (1 - spec.enrich)
        N["O16"][self.fuel] = 2 * n_u
        if spec.moderator == "water":
            n_w = spec.mod_density * NA / 18.015
            N["H1"][self.mod] = 2 * n_w
            N["O16"][self.mod] = n_w
        elif spec.moderator == "graphite":
            N["C12"][self.mod] = spec.mod_density * NA / 12.011
        elif spec.moderator == "sodium":
            N["Na23"][self.mod] = spec.mod_density * NA / 22.99
        self.N = N
        # trace absorbers in the fuel (responses only, not in Sigma_t)
        self.N_trace = np.zeros(self.Nc)
        self.N_trace[self.fuel] = spec.trace_density * n_u
        # macroscopic data (Nc, Ne)
        self.active = [k for k in ("U238", "U235", "O16", "H1", "C12", "Na23") if N[k].any()]
        sig = lambda k, attr: N[k][:, None] * getattr(self.nuc[k], attr)[None, :]
        self.Ss = {k: sig(k, "sig_s") for k in self.active}
        self.Sc = {k: sig(k, "sig_c") for k in self.active}
        self.Sf = {k: sig(k, "sig_f") for k in self.active}
        self.sig_t = sum(self.Ss[k] + self.Sc[k] + self.Sf[k] for k in self.active)
        self.nu_sig_f = sum(self.nuc[k].nu * self.Sf[k] for k in self.active)
        # scattering kernels, grouped by mass (U-235 scatters with the U-238 kernel)
        kern = {"heavy": ["U238", "U235"], "O16": ["O16"], "H1": ["H1"], "C12": ["C12"],
                "Na23": ["Na23"]}
        self.kernels = []
        for kname, members in kern.items():
            members = [m for m in members if m in self.active]
            if not members:
                continue
            A = self.nuc[members[0]].A
            T = elastic_transfer(g, A)
            S = sum(self.Ss[m] for m in members) / self.sig_t     # scatter probability
            nz = np.nonzero(T)
            hi = np.zeros(g.n, dtype=int)
            for k in range(g.n):
                cols = np.nonzero(T[k, :g.thermal])[0]
                hi[k] = (cols.max() + 1) if len(cols) else k + 1
            self.kernels.append(dict(name=kname, T=T, S=S, hi=hi, A=A))
        # collision probabilities
        self.P = slab_cp(self.dx, self.sig_t)
        rowsum = self.P.sum(axis=2)
        self.cp_err = float(np.abs(rowsum - 1).max())
        self.P /= rowsum[:, :, None]
        self.chi = watt_chi(g)
        self.V = self.dx.copy()

    # ------------------------------------------------------------------ operators
    def apply_B(self, Q):
        """One collision: emission (Nc, Ne) -> next emission (Nc, Ne). Works for any
        leading batch dims: Q may be (..., Nc, Ne)."""
        C = np.einsum("eij,...ie->...je", self.P, Q)
        out = np.zeros_like(Q)
        for k in self.kernels:
            out += (k["S"] * C) @ k["T"]
        return out

    def collisions(self, Q):
        return np.einsum("eij,...ie->...je", self.P, Q)

    def kmap(self, f):
        """(K f)(y) = sum_n S_n(y) sum_m T_n[e, m] f(c', m): expected value of f at the
        next emission state given a collision at y. f: (..., Nc, Ne)."""
        out = np.zeros_like(f)
        for k in self.kernels:
            out += k["S"] * (f @ k["T"].T)
        return out

    def pmap(self, s):
        """(P s)(z) = sum_{c'} P_e[c, c'] s(c', e): first flight from emission to collision."""
        return np.einsum("eij,...je->...ie", self.P, s)

    def forward(self, q):
        """Solve Q = q + B Q (q may be signed; q: (Nc, Ne) or (B, Nc, Ne)).
        Returns (Q, C): emission and collision densities."""
        g = self.grid
        q = np.asarray(q, dtype=float)
        batch = q.shape[:-2]
        acc = q.reshape((-1, self.Nc, g.n)).copy()
        Q = np.zeros_like(acc)
        C = np.zeros_like(acc)
        I = np.eye(self.Nc)
        for e in range(g.n):
            d = sum(k["S"][:, e] * k["T"][e, e] for k in self.kernels)
            M = I - d[:, None] * self.P[e].T
            Qe = np.linalg.solve(M, acc[:, :, e].T).T
            Ce = Qe @ self.P[e]
            Q[:, :, e] = Qe
            C[:, :, e] = Ce
            if e < g.thermal:
                for k in self.kernels:
                    hi = k["hi"][e]
                    sc = k["S"][:, e] * Ce
                    if hi > e + 1:
                        acc[:, :, e + 1:hi] += sc[:, :, None] * k["T"][e, e + 1:hi][None, None, :]
                    acc[:, :, g.thermal] += sc * k["T"][e, g.thermal]
        return Q.reshape(batch + (self.Nc, g.n)), C.reshape(batch + (self.Nc, g.n))

    def adjoint(self, s):
        """Solve u(z) = sum_y P(z, y) [ s(y) + (K u)(y) ] for collision-state sources s
        (..., Nc, Ne). Returns (u, Ku): u at emission states and K u at collision states.
        With s = h this is the importance g; with s = h^2 + 2 h Kg it is the second
        moment M of the collision estimator; with s = 1 the expected collision count."""
        g = self.grid
        s = np.asarray(s, dtype=float)
        batch = s.shape[:-2]
        S = s.reshape((-1, self.Nc, g.n))
        u = np.zeros_like(S)
        Ku = np.zeros_like(S)
        for e in range(g.n - 1, -1, -1):
            known = np.zeros(S.shape[:2])
            d = np.zeros(self.Nc)
            for k in self.kernels:
                d += k["S"][:, e] * k["T"][e, e]
                if e < g.thermal:
                    hi = k["hi"][e]
                    tail = u[:, :, e + 1:hi] @ k["T"][e, e + 1:hi] if hi > e + 1 else 0.0
                    tail = tail + u[:, :, g.thermal] * k["T"][e, g.thermal]
                    known += k["S"][:, e] * tail
            A = np.eye(self.Nc) - self.P[e] * d[None, :]
            ue = np.linalg.solve(A, self.P[e] @ (S[:, :, e] + known).T).T
            u[:, :, e] = ue
            Ku[:, :, e] = known + d * ue
        return u.reshape(batch + (self.Nc, g.n)), Ku.reshape(batch + (self.Nc, g.n))

    # ------------------------------------------------------------------ eigenproblem
    def fission_source(self, tol=1e-12):
        """Critical fission source of the infinite lattice (shape over fuel cells, chi
        in energy) and k_inf, from the small fission matrix of the inner solves."""
        nf = len(self.fuel)
        q = np.zeros((nf, self.Nc, self.grid.n))
        for a, c in enumerate(self.fuel):
            q[a, c, :] = self.chi
        _, C = self.forward(q)
        prod = (C * (self.nu_sig_f / self.sig_t)[None]).sum(axis=2)[:, self.fuel]  # (nf, nf)
        w, v = np.linalg.eig(prod.T)
        i = np.argmax(w.real)
        s = np.abs(v[:, i].real)
        s /= s.sum()
        self.k_inf = float(w[i].real)
        self.fission_matrix = prod
        qq = np.zeros((self.Nc, self.grid.n))
        qq[self.fuel, :] = s[:, None] * self.chi[None, :]
        self.q = qq
        return qq, self.k_inf

    # ------------------------------------------------------------------ responses
    def responses(self, ref_C=None):
        """Per-collision scores h_j (collision estimator) for the laboratory's response
        set, as a dict name -> (h, normalization kind). Sum-to-zero shape responses are
        built from the reference collision density ref_C."""
        st = self.sig_t
        fuel = np.zeros(self.Nc, bool)
        fuel[self.fuel] = True
        rim = np.zeros(self.Nc, bool)
        rim[self.fuel[-1]] = True
        inner = np.zeros(self.Nc, bool)
        inner[self.fuel[: max(1, len(self.fuel) // 2)]] = True
        moder = ~fuel
        cap8 = self.Sc["U238"] / st
        fis5 = sum(self.Sf[k] for k in self.active) / st
        nuf = self.nu_sig_f / st
        R = {}
        R["U238 capture, fuel"] = cap8 * fuel[:, None]
        R["U238 capture, rim cell"] = cap8 * rim[:, None]
        R["U238 capture, inner half"] = cap8 * inner[:, None]
        R["fission, fuel"] = fis5 * fuel[:, None]
        R["nu-fission (production)"] = nuf * fuel[:, None]
        R["fission, rim cell"] = fis5 * rim[:, None]
        absm = sum(self.Sc[k] for k in self.active) / st
        R["absorption, moderator"] = absm * moder[:, None]
        trace = self.nuc["Pu240_trace"].sig_c[None, :] * self.N_trace[:, None] / st
        R["trace 1.06 eV absorber"] = trace * fuel[:, None]
        xe = np.zeros_like(st)
        xe[:, self.grid.thermal] = (1.0 / st[:, self.grid.thermal]) * fuel
        R["thermal flux in fuel (Xe-like)"] = xe
        if ref_C is not None:
            f_tot = (ref_C * R["fission, fuel"]).sum()
            f_rim = (ref_C * R["fission, rim cell"]).sum()
            R["fission shape, rim (sum-to-zero)"] = R["fission, rim cell"] - (f_rim / f_tot) * R["fission, fuel"]
            c_tot = (ref_C * R["U238 capture, fuel"]).sum()
            c_rim = (ref_C * R["U238 capture, rim cell"]).sum()
            R["capture shape, rim (sum-to-zero)"] = R["U238 capture, rim cell"] - (c_rim / c_tot) * R["U238 capture, fuel"]
        return R
