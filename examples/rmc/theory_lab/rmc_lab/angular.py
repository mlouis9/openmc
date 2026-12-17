"""Laboratory v2: an angle-resolved slab lattice with production-like low-energy physics.

What changes against lattice.py (v1), and why (production record, 17 Dec):

* Energy. Stationary-target elastic scattering at *every* energy down to a cutoff at
  1e-5 eV, booked as a loss, with no thermal pool. This is exactly the physics of the
  production benchmarks (no S(alpha,beta), free-gas threshold set very low, cutoff 1e-5 eV),
  and it gives the cold moderator (< 0.058 eV) a real energy structure.
* Angle. The slab direction cosine mu is resolved in Nm equal-width bins. Emission
  is no longer assumed isotropic: elastic scattering off a stationary target ties the
  lab scattering cosine mu0 to the lethargy gain (isotropic in the centre of mass), so
  the emission at (E, mu) depends on the angular flux at the energies that feed E. An
  isotropic field (what a multigroup code stores) then leaves an angular residual.
* Kernel. For each nuclide the lethargy gain is cut into K slices of the lab cosine
  mu0; within a slice the outgoing direction follows the exact azimuthally averaged
  redistribution between mu bins. Everything is non-negative and conserves particles
  (loss only below the cutoff), so analog and residual random walks on this chain are
  well defined.
* Transport. Flat source per cell and per direction bin; first-collision
  probabilities are exact for that discretization, including all reflective images
  (closed form for the round trip), and record whether the neutron collides with its
  original direction or the mirrored one.

States are z = (cell, energy bin, mu bin); arrays have shape (..., Nc, Ne, Nm). The
methods collisions, pmap, apply_B, kmap, forward and adjoint have the same meaning as in
lattice.SlabLattice, so theory.analyze works unchanged.
"""
from __future__ import annotations

import numpy as np
from dataclasses import dataclass

from .physics import slbw_doppler, U238_RES, U238_SIGMA_P, U238_A
from .lattice import fuel_widths

CASMO8 = [1.0e7, 8.21e5, 5.53e3, 4.0, 0.625, 0.28, 0.14, 0.058, 1.0e-5]


# ---------------------------------------------------------------------------- energy
@dataclass
class Grid2:
    """Lethargy grid from E_max down to E_min (bin 0 highest). No thermal pool."""
    E_max: float = 1.0e7
    E_min: float = 1.0e-5
    segments: tuple = ((1.0e5, 0.05), (300.0, 0.02), (0.625, 0.003), (1.0e-5, 0.05))

    def __post_init__(self):
        edges = [0.0]
        for E_lo, du in self.segments:
            top = np.log(self.E_max / E_lo)
            n = max(1, int(np.ceil((top - edges[-1]) / du - 1e-9)))
            edges.extend(list(np.linspace(edges[-1], top, n + 1)[1:]))
        self.u_edges = np.array(edges)
        self.du = np.diff(self.u_edges)
        self.u_mid = 0.5 * (self.u_edges[1:] + self.u_edges[:-1])
        self.E = self.E_max * np.exp(-self.u_mid)
        self.E_edges = self.E_max * np.exp(-self.u_edges)
        self.n = len(self.du)

    def group_index(self, edges_eV):
        edges = np.asarray(edges_eV, float)
        gi = np.searchsorted(-edges, -self.E, side="right") - 1
        return np.clip(gi, 0, len(edges) - 2)


def nuclides2(grid: Grid2, T_fuel=900.0):
    """Cross sections [b] on the grid: dict name -> (A, sig_s, sig_c, sig_f, nu)."""
    E = grid.E
    nsub = 9
    ue = grid.u_edges
    sub = (np.arange(nsub) + 0.5) / nsub
    Esub = grid.E_max * np.exp(-(ue[:-1, None] + sub[None, :] * np.diff(ue)[:, None]))
    scs = np.zeros_like(Esub)
    sss = np.zeros_like(Esub)
    for E0, Gn, Gg in U238_RES:
        c, s = slbw_doppler(Esub, E0, Gn, Gg, U238_A, T_fuel, U238_SIGMA_P)
        scs += c
        sss += s
    v = np.sqrt(0.0253 / E)
    ss8 = np.maximum(U238_SIGMA_P + sss.mean(axis=1), 0.3)
    sc8 = scs.mean(axis=1) + 2.68 * v
    sf8 = np.where(E > 1.4e6, 0.30, 0.0)
    sf5 = np.maximum(585.0 * v, 1.2)
    sc5 = np.maximum(99.0 * v, 0.25)
    c, _ = slbw_doppler(Esub, 1.056, 2.4, 31.0, 237.0, T_fuel, 10.0)
    z = np.zeros_like(E)
    return {
        "U238": (U238_A, ss8, sc8, sf8, 2.6),
        "U235": (233.0, np.full_like(E, 12.0), sc5, sf5, 2.43),
        "O16": (15.86, np.full_like(E, 3.8), z.copy(), z.copy(), 0.0),
        "C12": (11.9, np.full_like(E, 4.74), 3.4e-3 * v, z.copy(), 0.0),
        "Na23": (22.8, np.full_like(E, 3.2), 0.53 * v, z.copy(), 0.0),
        "Pu240_trace": (237.0, z.copy(), c.mean(axis=1), z.copy(), 0.0),
    }


def watt_chi2(grid: Grid2, a=0.988e6, b=2.249e-6):
    from scipy.integrate import quad
    f = lambda E: np.exp(-E / a) * np.sinh(np.sqrt(b * E))
    chi = np.zeros(grid.n)
    for k in range(grid.n):
        lo, hi = grid.E_edges[k + 1], grid.E_edges[k]
        if hi > 1e2:
            chi[k] = quad(f, lo, hi, limit=50)[0]
    return chi / chi.sum()


# ---------------------------------------------------------------------------- kinematics
def mu_cm_of_mu_lab(muL, A):
    """Inverse of mu_lab = (1 + A mu_c)/sqrt(A^2 + 2 A mu_c + 1) for A > 1."""
    muL = np.asarray(muL, float)
    return (muL ** 2 - 1.0 + muL * np.sqrt(A * A - 1.0 + muL ** 2)) / A


def mu_lab_of_mu_cm(muc, A):
    return (1.0 + A * muc) / np.sqrt(A * A + 2.0 * A * muc + 1.0)


def angle_transfer(muc_lo, muc_hi, A, mu_edges, n_mu0=24, n_mu=48):
    """A[k, m', m]: probability that a neutron with direction uniformly distributed in
    mu bin m' leaves in bin m, after an elastic scattering whose centre-of-mass cosine is
    uniform in slice k = [muc_lo[k], muc_hi[k]] (uniform azimuth). Exact up to quadrature."""
    K, Nm = len(muc_lo), len(mu_edges) - 1
    t = (np.arange(n_mu0) + 0.5) / n_mu0
    muc = muc_lo[:, None] + (muc_hi - muc_lo)[:, None] * t[None, :]          # (K, n0)
    mu0 = mu_lab_of_mu_cm(muc, A)
    s = (np.arange(n_mu) + 0.5) / n_mu
    mup = mu_edges[:-1, None] + np.diff(mu_edges)[:, None] * s[None, :]        # (Nm, n1)
    c = mu0[:, :, None, None] * mup[None, None]                                # (K,n0,Nm,n1)
    sw = np.sqrt(np.clip((1 - mu0 ** 2)[:, :, None, None] * (1 - mup ** 2)[None, None], 0, None))
    out = np.zeros((K, Nm, Nm))
    edge = mu_edges
    F_prev = None
    for b in range(Nm + 1):
        tt = edge[b]
        with np.errstate(divide="ignore", invalid="ignore"):
            arg = np.where(sw > 1e-14, (tt - c) / np.where(sw > 1e-14, sw, 1.0), np.sign(tt - c) * 2.0)
        F = 1.0 - np.arccos(np.clip(arg, -1.0, 1.0)) / np.pi                   # P(mu <= tt)
        if b == 0:
            F = np.zeros_like(F)
        if b == Nm:
            F = np.ones_like(F)
        if F_prev is not None:
            out[:, :, b - 1] = (F - F_prev).mean(axis=(1, 3))
        F_prev = F
    out = np.maximum(out, 0.0)
    return out / out.sum(axis=2, keepdims=True)


def transfer_slices(grid: Grid2, A, K, nsub=8):
    """Tk[e, k, w]: probability that elastic scattering of a neutron in bin e (averaged over
    nsub lethargy sub-points) has its lab cosine in slice k and lands in bin e + w.
    Slices are equal-width in mu_lab on [-1, 1]. Mass below the last bin is lost (cutoff)."""
    alpha = ((A - 1.0) / (A + 1.0)) ** 2
    bL = np.linspace(1.0, -1.0, K + 1)                       # mu_lab, decreasing with gain
    muc = mu_cm_of_mu_lab(bL, A)
    ratio = ((1 + alpha) + (1 - alpha) * muc) / 2.0          # E/E' at each slice boundary
    gain = -np.log(np.clip(ratio, 1e-300, None))             # increasing with k
    lo, hi = gain[:-1], gain[1:]                              # slice k: [lo_k, hi_k]
    eps = -np.log(alpha)
    ue = grid.u_edges
    n = grid.n
    # window width
    W = int(np.ceil(eps / grid.du.min())) + 2
    W = min(W, n)
    Tk = np.zeros((n, K, W))
    sub = (np.arange(nsub) + 0.5) / nsub
    for s in sub:
        u0 = ue[:-1] + s * grid.du                            # (n,)
        for w in range(W):
            e = np.arange(n) + w
            ok = e < n
            eo = np.where(ok, e, n - 1)
            a = np.maximum(u0[:, None] + lo[None, :], ue[eo][:, None])
            b = np.minimum(u0[:, None] + hi[None, :], ue[eo + 1][:, None])
            m = (np.exp(-(a - u0[:, None])) - np.exp(-(b - u0[:, None]))) / (1 - alpha)
            m = np.where((b > a) & ok[:, None], m, 0.0)
            Tk[:, :, w] += m / nsub
    # the centre-of-mass cosine range of each slice (for the angular table)
    return Tk, muc[1:], muc[:-1]


# ---------------------------------------------------------------------------- transport
def angular_cp(dx, sig_t, mu):
    """Exact flat-source first-collision probabilities on the reflected slab, per direction.

    Returns Ps, Pf with shape (Ne, Nm, Nc, Nc): probability that a neutron emitted uniformly
    in cell i with direction bin m first collides in cell j with direction m (Ps) or with the
    mirrored direction Nm-1-m (Pf, after an odd number of reflections)."""
    Nc, Ne = sig_t.shape
    Nm = len(mu)
    tau = sig_t * dx[:, None]
    Ps = np.zeros((Ne, Nm, Nc, Nc))
    Pf = np.zeros((Ne, Nm, Nc, Nc))
    for m in range(Nm):
        am = abs(mu[m])
        x = tau / am                                          # (Nc, Ne)
        col = -np.expm1(-x)
        with np.errstate(divide="ignore", invalid="ignore"):
            esc = np.where(x > 1e-12, col / np.where(x > 1e-12, x, 1.0), 1.0 - 0.5 * x)
        loop = 1.0 / (-np.expm1(-2.0 * x.sum(axis=0)))       # (Ne,)
        for i in range(Nc):
            Ps[:, m, i, i] += 1.0 - esc[i]
            if mu[m] > 0:
                seq = [(j, 0) for j in range(i + 1, Nc)] + [(j, 1) for j in range(Nc - 1, -1, -1)] \
                    + [(j, 0) for j in range(0, i + 1)]
            else:
                seq = [(j, 0) for j in range(i - 1, -1, -1)] + [(j, 1) for j in range(0, Nc)] \
                    + [(j, 0) for j in range(Nc - 1, i - 1, -1)]
            gap = np.zeros(Ne)
            for j, fl in seq:
                c = esc[i] * np.exp(-gap) * col[j] * loop
                if fl:
                    Pf[:, m, i, j] += c
                else:
                    Ps[:, m, i, j] += c
                gap = gap + x[j]
    return Ps, Pf


@dataclass
class Spec2:
    name: str
    fuel_half: float
    mod_half: float
    moderator: str = "graphite"
    mod_density: float = 1.70
    enrich: float = 0.03
    n_fuel: int = 7
    n_mod: int = 16
    rim_ratio: float = 0.03
    mod_ratio: float = 12.0         # width of the outermost moderator cell / innermost
    T_fuel: float = 900.0
    trace_density: float = 1e-10


# g30 slab analogue: same fuel mean chord as the 0.4096 cm pin (4V/S = 0.82 cm) and the same
# moderator-to-fuel volume ratio as the 3.0 cm pitch (about 16).
PRESETS2 = {
    "g30slab": Spec2("g30slab", fuel_half=0.2048, mod_half=3.28),
    "graphite": Spec2("graphite", fuel_half=0.41, mod_half=1.9),
    "fast": Spec2("fast", fuel_half=0.35, mod_half=0.25, moderator="sodium", mod_density=0.85,
                  enrich=0.20, n_mod=6, mod_ratio=3.0),
}


class AngularSlab:
    def __init__(self, spec: Spec2, Nm=12, K=16, grid: Grid2 | None = None):
        self.spec = spec
        self.grid = g = grid or Grid2()
        self.Nm, self.K = Nm, K
        self.mu_edges = np.linspace(-1.0, 1.0, Nm + 1)
        self.mu = 0.5 * (self.mu_edges[1:] + self.mu_edges[:-1])
        wf = fuel_widths(spec.fuel_half, spec.n_fuel, spec.rim_ratio)
        wm = np.geomspace(1.0, spec.mod_ratio, spec.n_mod)
        wm = wm / wm.sum() * spec.mod_half
        self.dx = np.concatenate([wf, wm])
        self.Nc = Nc = len(self.dx)
        self.fuel = np.arange(spec.n_fuel)
        self.mod = np.arange(spec.n_fuel, Nc)
        self.x_edges = np.concatenate([[0.0], np.cumsum(self.dx)])
        self.x_mid = 0.5 * (self.x_edges[1:] + self.x_edges[:-1])
        self.V = self.dx.copy()
        nuc = nuclides2(g, spec.T_fuel)
        self.nuc = nuc
        NA = 0.6022
        N = {k: np.zeros(Nc) for k in nuc}
        n_u = 10.4 * NA / (238.0 * (1 - spec.enrich) + 235.0 * spec.enrich + 32.0)
        N["U235"][self.fuel] = n_u * spec.enrich
        N["U238"][self.fuel] = n_u * (1 - spec.enrich)
        N["O16"][self.fuel] = 2 * n_u
        if spec.moderator == "graphite":
            N["C12"][self.mod] = spec.mod_density * NA / 12.011
        elif spec.moderator == "sodium":
            N["Na23"][self.mod] = spec.mod_density * NA / 22.99
        else:
            raise ValueError("v2 supports graphite and sodium moderators (hydrogen needs an unbounded kernel)")
        self.N = N
        self.N_trace = np.zeros(Nc)
        self.N_trace[self.fuel] = spec.trace_density * n_u
        act = [k for k in ("U238", "U235", "O16", "C12", "Na23") if N[k].any()]
        self.active = act
        mac = lambda k, i: N[k][:, None] * nuc[k][i][None, :]
        self.Ss = {k: mac(k, 1) for k in act}
        self.Sc = {k: mac(k, 2) for k in act}
        self.Sf = {k: mac(k, 3) for k in act}
        self.sig_t = sum(self.Ss[k] + self.Sc[k] + self.Sf[k] for k in act)
        self.nu_sig_f = sum(nuc[k][4] * self.Sf[k] for k in act)
        groups = {"heavy": ["U238", "U235"], "O16": ["O16"], "C12": ["C12"], "Na23": ["Na23"]}
        self.kernels = []
        for kname, members in groups.items():
            members = [m for m in members if m in act]
            if not members:
                continue
            A = nuc[members[0]][0]
            Tk, mc_lo, mc_hi = transfer_slices(g, A, K)
            Aang = angle_transfer(mc_lo, mc_hi, A, self.mu_edges)
            S = sum(self.Ss[m] for m in members) / self.sig_t
            cells = np.nonzero(S.max(axis=1) > 0)[0]
            D = np.einsum("ek,kab->eab", Tk[:, :, 0], Aang)                  # self-scatter (Ne, Nm, Nm)
            self.kernels.append(dict(name=kname, A=A, Tk=Tk, Aang=Aang, S=S[cells], cells=cells,
                                     W=Tk.shape[2], D=D))
        self.Ps, self.Pf = angular_cp(self.dx, self.sig_t, self.mu)
        tot = self.Ps.sum(axis=3) + self.Pf.sum(axis=3)
        self.cp_err = float(np.abs(tot - 1).max())
        self.chi = watt_chi2(g)

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _flip(x):
        return x[..., ::-1]

    def _coll_e(self, Qe, e):
        """Collisions at energy e from emission Qe (..., Nc, Nm)."""
        return (np.einsum("mij,...im->...jm", self.Ps[e], Qe)
                + self._flip(np.einsum("mij,...im->...jm", self.Pf[e], Qe)))

    def _pmap_e(self, se, e):
        return (np.einsum("mij,...jm->...im", self.Ps[e], se)
                + np.einsum("mij,...jm->...im", self.Pf[e], self._flip(se)))

    def _self_fwd(self, Ce, e):
        out = np.zeros_like(Ce)
        for k in self.kernels:
            out[..., k["cells"], :] += k["S"][:, e, None] * (Ce[..., k["cells"], :] @ k["D"][e])
        return out

    def _self_adj(self, ue, e):
        out = np.zeros_like(ue)
        for k in self.kernels:
            out[..., k["cells"], :] += k["S"][:, e, None] * (ue[..., k["cells"], :] @ k["D"][e].T)
        return out

    def _emit(self, k, Ce, e):
        """Emission (..., nc, w, Nm) for w = 1..W-1 below bin e, from collisions Ce at e."""
        X = k["S"][:, e, None] * Ce[..., k["cells"], :]                       # (..., nc, Nm)
        Y = np.einsum("...cm,kmn->...ckn", X, k["Aang"])                     # (..., nc, K, Nm)
        return np.einsum("...ckn,kw->...cwn", Y, k["Tk"][e, :, 1:])

    def _gather(self, k, u, e, w0=1):
        """sum_k sum_w Tk[e,k,w] sum_m A[k,m',m] u(c, e+w, m) for w >= w0 (..., nc, Nm)."""
        W = k["W"]
        hi = min(e + W, self.grid.n)
        U = u[..., k["cells"], e + w0:hi, :]                                  # (..., nc, w, Nm)
        T = k["Tk"][e, :, w0:w0 + U.shape[-2]]                                # (K, w)
        V = np.einsum("...cwm,kw->...ckm", U, T)
        return np.einsum("...ckm,kpm->...cp", V, k["Aang"])

    # ------------------------------------------------------------------ operators
    def collisions(self, Q):
        return (np.einsum("emij,...iem->...jem", self.Ps, Q)
                + self._flip(np.einsum("emij,...iem->...jem", self.Pf, Q)))

    def pmap(self, s):
        return (np.einsum("emij,...jem->...iem", self.Ps, s)
                + np.einsum("emij,...jem->...iem", self.Pf, self._flip(s)))

    def kernel_fwd(self, C):
        out = np.zeros_like(C)
        n = self.grid.n
        for e in range(n):
            Ce = C[..., :, e, :]
            out[..., :, e, :] += self._self_fwd(Ce, e)
            for k in self.kernels:
                Z = self._emit(k, Ce, e)
                hi = min(e + k["W"], n)
                out[..., k["cells"], e + 1:hi, :] += Z[..., :hi - e - 1, :]
        return out

    def apply_B(self, Q):
        return self.kernel_fwd(self.collisions(Q))

    def kmap(self, f):
        out = np.zeros_like(f)
        for e in range(self.grid.n):
            for k in self.kernels:
                out[..., k["cells"], e, :] += k["S"][:, e, None] * self._gather(k, f, e, w0=0)
        return out

    def forward(self, q, tol=1e-13, maxit=200):
        q = np.asarray(q, float)
        acc = q.copy()
        Q = np.zeros_like(acc)
        C = np.zeros_like(acc)
        n = self.grid.n
        for e in range(n):
            ae = acc[..., :, e, :]
            Qe = ae.copy()
            for it in range(maxit):
                Ce = self._coll_e(Qe, e)
                Qn = ae + self._self_fwd(Ce, e)
                d = np.abs(Qn - Qe).max()
                Qe = Qn
                if d <= tol * max(np.abs(Qn).max(), 1e-300):
                    break
            Q[..., :, e, :] = Qe
            Ce = self._coll_e(Qe, e)
            C[..., :, e, :] = Ce
            for k in self.kernels:
                Z = self._emit(k, Ce, e)
                hi = min(e + k["W"], n)
                acc[..., k["cells"], e + 1:hi, :] += Z[..., :hi - e - 1, :]
        return Q, C

    def adjoint(self, s, tol=1e-13, maxit=200):
        s = np.asarray(s, float)
        u = np.zeros_like(s)
        Ku = np.zeros_like(s)
        n = self.grid.n
        for e in range(n - 1, -1, -1):
            known = np.zeros(s.shape[:-3] + (self.Nc, self.Nm))
            for k in self.kernels:
                known[..., k["cells"], :] += k["S"][:, e, None] * self._gather(k, u, e, w0=1)
            src = s[..., :, e, :] + known
            ue = self._pmap_e(src, e)
            for it in range(maxit):
                un = self._pmap_e(src + self._self_adj(ue, e), e)
                d = np.abs(un - ue).max()
                ue = un
                if d <= tol * max(np.abs(un).max(), 1e-300):
                    break
            u[..., :, e, :] = ue
            Ku[..., :, e, :] = known + self._self_adj(ue, e)
        return u, Ku

    # ------------------------------------------------------------------ eigenproblem
    def fission_source(self):
        nf = len(self.fuel)
        q = np.zeros((nf, self.Nc, self.grid.n, self.Nm))
        for a, c in enumerate(self.fuel):
            q[a, c, :, :] = self.chi[:, None] / self.Nm
        _, C = self.forward(q)
        prod = (C.sum(-1) * (self.nu_sig_f / self.sig_t)[None]).sum(axis=2)[:, self.fuel]
        w, v = np.linalg.eig(prod.T)
        i = np.argmax(w.real)
        s = np.abs(v[:, i].real)
        s /= s.sum()
        self.k_inf = float(w[i].real)
        qq = np.zeros((self.Nc, self.grid.n, self.Nm))
        qq[self.fuel] = s[:, None, None] * self.chi[None, :, None] / self.Nm
        self.q = qq
        return qq, self.k_inf

    # ------------------------------------------------------------------ responses
    def responses(self):
        st = self.sig_t
        fuel = np.zeros(self.Nc, bool)
        fuel[self.fuel] = True
        rim = np.zeros(self.Nc, bool)
        rim[self.fuel[-1]] = True
        iso = lambda a: np.repeat(a[:, :, None], self.Nm, axis=2)
        R = {}
        R["U238 capture, fuel"] = iso(self.Sc["U238"] / st * fuel[:, None])
        R["U238 capture, rim cell"] = iso(self.Sc["U238"] / st * rim[:, None])
        R["fission, fuel"] = iso(sum(self.Sf[k] for k in self.active) / st * fuel[:, None])
        R["nu-fission (production)"] = iso(self.nu_sig_f / st * fuel[:, None])
        tr = self.nuc["Pu240_trace"][2][None, :] * self.N_trace[:, None] / st
        R["trace 1.06 eV absorber"] = iso(tr * fuel[:, None])
        return R


# ---------------------------------------------------------------------------- low order
class LowOrderAng:
    """Consistent multigroup field on the angular lattice (production-like).

    weighting "EQ": exact collapse with the true angular emission (the low order then
                    reproduces every region-group emission rate exactly);
              "P0": as EQ but the first-collision probabilities are collapsed as if the
                    emission were isotropic (what a multigroup code with isotropic
                    scattering sources assumes); region-group rates are then slightly off.
    regions: array mapping each cell to a flat-source region.
    lift: "region" (exact angle-integrated energy shape per region, as production's
          per-region lifts), "material", or "flat" (per lethargy).
    The field is isotropic: Q0(c, e, m) = Q_LO[R, g] * V_c/V_R * lift(e) / Nm.
    """

    def __init__(self, L: AngularSlab, Q_ho, C_ho, q, edges=CASMO8, regions=None,
                 weighting="EQ", lift="region"):
        self.L = L
        g = L.grid
        Nc, Ne, Nm = L.Nc, g.n, L.Nm
        self.gi = g.group_index(edges)
        self.G = G = int(self.gi.max()) + 1
        self.reg = np.arange(Nc) if regions is None else np.asarray(regions)
        NR = self.NR = int(self.reg.max()) + 1
        Vr = np.bincount(self.reg, weights=L.V, minlength=NR)
        Qi, Ci = Q_ho.sum(-1), C_ho.sum(-1)
        Rsum = lambda a: np.array([[a[np.ix_(self.reg == R, self.gi == gg)].sum() for gg in range(G)]
                                   for R in range(NR)])
        # first-collision probabilities region -> region per group
        if weighting == "EQ":
            wq = Q_ho
        elif weighting == "P0":
            wq = np.repeat(Qi[:, :, None] / Nm, Nm, axis=2)
        else:
            raise ValueError(weighting)
        # per source region: collisions by destination region
        Pg = np.zeros((G, NR, NR))
        for R in range(NR):
            sel = (self.reg == R)
            src = np.zeros_like(wq)
            src[sel] = wq[sel]
            cR = L.collisions(src).sum(-1)                           # (Nc, Ne)
            for gg in range(G):
                es = self.gi == gg
                tot = wq[np.ix_(sel, es)].sum()
                if tot > 0:
                    Pg[gg, R, :] = np.bincount(self.reg, weights=cR[:, es].sum(1), minlength=NR) / tot
        self.P_RG = Pg
        # scattering per collision, region-group to group (angle-integrated, exact collapse)
        X = np.zeros((NR, G, G))
        for k in L.kernels:
            Ttot = k["Tk"].sum(axis=1)                               # (Ne, W)
            for ci, c in enumerate(k["cells"]):
                R = self.reg[c]
                rate = k["S"][ci] * Ci[c]                            # (Ne,)
                for w in range(k["W"]):
                    e_out = np.arange(Ne) + w
                    ok = e_out < Ne
                    np.add.at(X[R], (self.gi[ok], self.gi[e_out[ok]]), rate[ok] * Ttot[ok, w])
        CRG = Rsum(Ci)
        self.S_RG = X / np.where(CRG > 0, CRG, 1.0)[:, :, None]
        n = NR * G
        B = np.einsum("gRs,sgh->shRg", Pg, self.S_RG).reshape(n, n)
        qRG = Rsum(q.sum(-1))
        QLO = np.linalg.solve(np.eye(n) - B, qRG.reshape(-1)).reshape(NR, G)
        self.Q_LO, self.QRG_true = QLO, Rsum(Qi)
        self.weak_err = float(np.abs(QLO - self.QRG_true).sum() / self.QRG_true.sum())
        # lift
        if lift == "region":
            base = np.array([Qi[self.reg == self.reg[c]].sum(0) for c in range(Nc)])
        elif lift == "material":
            base = np.zeros((Nc, Ne))
            for mat in (L.fuel, L.mod):
                base[mat] = Qi[mat].sum(0)[None]
        elif lift == "flat":
            base = np.repeat(g.du[None], Nc, axis=0)
        else:
            raise ValueError(lift)
        base = np.maximum(base, 1e-300)
        lam = np.zeros((Nc, Ne))
        for gg in range(G):
            sel = self.gi == gg
            lam[:, sel] = base[:, sel] / base[:, sel].sum(1, keepdims=True)
        vfrac = L.V / Vr[self.reg]
        Q0i = QLO[self.reg][:, self.gi] * vfrac[:, None] * lam
        self.Q0 = np.repeat(Q0i[:, :, None] / Nm, Nm, axis=2)
        self.label = f"{weighting}/{lift}/{NR} regions"

    def residual(self, q):
        return q + self.L.apply_B(self.Q0) - self.Q0
