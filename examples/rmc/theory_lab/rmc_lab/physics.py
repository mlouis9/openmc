"""Nuclear data and energy-transfer kernels for the slab-lattice laboratory.

The laboratory is a deliberately small, fully analyzable stand-in for a pincell:

* energies from 10 MeV down to a thermal cutoff E_th, on a lethargy grid that is
  fine below 300 eV (where the U-238 resonances that matter live) and coarse above;
* below E_th every neutron joins one thermal state per cell (a one-group thermal pool
  with Maxwellian-averaged cross sections and isotropic within-pool scattering);
* elastic scattering off stationary targets, isotropic in the centre-of-mass frame,
  so the lethargy gain on nuclide A has density exp(-du)/(1-alpha) on [0, ln 1/alpha]
  (the same scattering model as the production RMC code);
* U-238 resolved resonances (single-level Breit-Wigner, Doppler broadened with the
  Faddeeva function, including potential-resonance interference); U-235 1/v plus a
  constant fast fission cross section; H, O, C constant scattering.

Nothing here is meant to be a nuclear data library. The numbers are close enough to
ENDF/B for the physics to have the right shape (resonance self-shielding, rim effect,
1/E slowing down, thermal disadvantage), and every operator is exact on the grid, so
every quantity of the theory can be computed exactly and compared with Monte Carlo.
"""
from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from scipy.special import wofz

K_B = 8.617333e-5  # eV/K
BARN = 1e-24

# U-238 s-wave resonances (E0 [eV], Gamma_n [meV], Gamma_gamma [meV]); approximate
# ENDF/B-VIII values for the resonances that dominate thermal-reactor capture.
U238_RES = np.array([
    [6.674, 1.476, 23.0],
    [20.87, 10.09, 22.9],
    [36.68, 33.55, 22.9],
    [66.03, 24.18, 23.3],
    [80.75, 1.865, 23.0],
    [102.56, 70.81, 23.4],
    [116.9, 25.38, 22.9],
    [145.66, 0.86, 23.0],
    [165.29, 3.37, 23.0],
    [189.68, 169.4, 23.0],
    [208.51, 51.07, 23.0],
    [237.38, 26.68, 23.0],
    [273.66, 25.47, 23.0],
    [291.0, 16.4, 23.0],
])
U238_SIGMA_P = 9.0       # potential scattering [b]
U238_A = 236.0           # mass ratio to the neutron (238.05/1.0087)


def slbw_doppler(E, E0, Gn, Gg, A, T, sigma_p, g=1.0):
    """Doppler-broadened single-level Breit-Wigner capture and elastic cross sections.

    Uses psi = sqrt(pi) xi/2 Re w(xi(x+i)/2) and chi = sqrt(pi) xi Im w(...),
    with x = 2(E-E0)/Gamma and xi = Gamma/Delta, Delta = sqrt(4 E0 kT/A).
    """
    Gn = Gn * 1e-3
    Gg = Gg * 1e-3
    G = Gn + Gg
    # peak cross section sigma_0 = 4 pi lambdabar^2 g Gn/G, lambdabar^2 in barns:
    # 4 pi lambdabar^2 = 2.608e6 ((A+1)/A)^2 / E0 [b]
    s0 = 2.608e6 * ((A + 1.0) / A) ** 2 / E0 * g * Gn / G
    Delta = np.sqrt(4.0 * E0 * K_B * T / A)
    xi = G / Delta
    x = 2.0 * (E - E0) / G
    w = wofz(xi * (x + 1j) / 2.0)
    psi = np.sqrt(np.pi) * xi / 2.0 * w.real
    chi = np.sqrt(np.pi) * xi * w.imag
    sig_c = s0 * (Gg / G) * psi
    # interference coefficient sigma_0 * 2R/lambdabar = 2 sqrt(sigma_0 sigma_p g Gn/G)
    sig_s = s0 * (Gn / G) * psi + 2.0 * np.sqrt(s0 * sigma_p * g * Gn / G) * chi
    return sig_c, sig_s


@dataclass
class EnergyGrid:
    """Lethargy grid: index 0 is the highest energy, the last index is the thermal pool."""
    E_max: float = 1.0e7
    E_th: float = 0.625
    du_fine: float = 0.003
    E_fine_top: float = 300.0
    du_mid: float = 0.02
    E_mid_top: float = 1.0e5
    du_fast: float = 0.05

    def __post_init__(self):
        u_th = np.log(self.E_max / self.E_th)
        u_mid = np.log(self.E_max / self.E_mid_top)
        u_fine = np.log(self.E_max / self.E_fine_top)
        edges = [0.0]
        for top, du in ((u_mid, self.du_fast), (u_fine, self.du_mid), (u_th, self.du_fine)):
            n = max(1, int(np.ceil((top - edges[-1]) / du - 1e-9)))
            edges.extend(list(np.linspace(edges[-1], top, n + 1)[1:]))
        self.u_edges = np.array(edges)                 # lethargy edges, increasing
        self.du = np.diff(self.u_edges)
        self.u_mid = 0.5 * (self.u_edges[1:] + self.u_edges[:-1])
        self.E = self.E_max * np.exp(-self.u_mid)        # representative energies
        self.E_edges = self.E_max * np.exp(-self.u_edges)
        self.n_slow = len(self.du)                       # slowing-down bins
        self.n = self.n_slow + 1                         # + thermal pool
        self.thermal = self.n - 1

    def group_index(self, edges_eV):
        """Map each bin (and the thermal pool) to a coarse group with the given
        energy edges (descending, eV). The thermal pool is always its own last group."""
        edges = np.asarray(edges_eV, dtype=float)
        gi = np.searchsorted(-edges, -self.E, side="right") - 1
        gi = np.clip(gi, 0, len(edges) - 2)
        return np.concatenate([gi, [len(edges) - 1]])


@dataclass
class Nuclide:
    name: str
    A: float                       # mass ratio to neutron
    sig_s: np.ndarray              # elastic scattering per bin [b] (thermal pool last)
    sig_c: np.ndarray              # capture
    sig_f: np.ndarray              # fission
    nu: float = 0.0

    @property
    def alpha(self):
        return ((self.A - 1.0) / (self.A + 1.0)) ** 2

    @property
    def sig_a(self):
        return self.sig_c + self.sig_f


def make_nuclides(grid: EnergyGrid, T_fuel=900.0, T_mod=600.0, n_res=None):
    """Build the laboratory's nuclides on the grid. Thermal-pool values are
    Maxwellian averages at T_mod for 1/v absorbers (factor sqrt(pi)/2 sqrt(T0/T))."""
    E = grid.E
    th = grid.thermal
    n = grid.n
    mx = np.sqrt(np.pi) / 2.0 * np.sqrt(293.6 / T_mod)

    def arr(slow, thermal):
        a = np.empty(n)
        a[:th] = slow
        a[th] = thermal
        return a

    # --- U-238 ---
    res = U238_RES if n_res is None else U238_RES[:n_res]
    sc = np.zeros_like(E)
    ss = np.full_like(E, U238_SIGMA_P)
    # broaden on a sub-grid and average over each bin (the bins are close to the
    # Doppler width at the lowest resonance, so point values would alias)
    nsub = 9
    ue = grid.u_edges
    sub = (np.arange(nsub) + 0.5) / nsub
    Usub = ue[:-1, None] + sub[None, :] * np.diff(ue)[:, None]
    Esub = grid.E_max * np.exp(-Usub)
    scs = np.zeros_like(Esub)
    sss = np.zeros_like(Esub)
    for E0, Gn, Gg in res:
        c, s = slbw_doppler(Esub, E0, Gn, Gg, U238_A, T_fuel, U238_SIGMA_P)
        scs += c
        sss += s
    sc = scs.mean(axis=1)
    ss = ss + sss.mean(axis=1)
    ss = np.maximum(ss, 0.3)                    # interference dips cannot go negative
    sc += 2.68 * np.sqrt(0.0253 / E)            # 1/v background
    sf8 = np.where(E > 1.4e6, 0.30, 0.0)
    u238 = Nuclide("U238", U238_A, arr(ss, 9.0), arr(sc, 2.68 * mx), arr(sf8, 0.0), nu=2.6)

    # --- U-235 (1/v plus fast plateau, no resolved resonances) ---
    sf5 = np.maximum(585.0 * np.sqrt(0.0253 / E), 1.2)
    sc5 = np.maximum(99.0 * np.sqrt(0.0253 / E), 0.25)
    u235 = Nuclide("U235", 233.0, arr(np.full_like(E, 12.0), 15.0),
                   arr(sc5, 99.0 * mx), arr(sf5, 585.0 * mx), nu=2.43)

    h1 = Nuclide("H1", 0.9992, arr(np.full_like(E, 20.4), 30.0),
                 arr(0.332 * np.sqrt(0.0253 / E), 0.332 * mx), arr(np.zeros_like(E), 0.0))
    o16 = Nuclide("O16", 15.86, arr(np.full_like(E, 3.8), 3.8),
                  arr(np.zeros_like(E), 1.9e-4), arr(np.zeros_like(E), 0.0))
    c12 = Nuclide("C12", 11.9, arr(np.full_like(E, 4.74), 4.74),
                  arr(3.4e-3 * np.sqrt(0.0253 / E), 3.4e-3 * mx), arr(np.zeros_like(E), 0.0))
    na23 = Nuclide("Na23", 22.8, arr(np.full_like(E, 3.2), 3.2),
                   arr(0.53 * np.sqrt(0.0253 / E), 0.53 * mx), arr(np.zeros_like(E), 0.0))
    # trace epithermal resonance absorber (a Pu-240-like 1.056 eV resonance) used only
    # as a response; its density is too small to change the flux
    c, _ = slbw_doppler(Esub, 1.056, 2.4, 31.0, 237.0, T_fuel, 10.0)
    sct = c.mean(axis=1)
    trace = Nuclide("Pu240_trace", 237.0, arr(np.zeros_like(E), 0.0),
                    arr(sct, 290.0 * mx), arr(np.zeros_like(E), 0.0))
    return {nuc.name: nuc for nuc in (u238, u235, h1, o16, c12, na23, trace)}


def watt_chi(grid: EnergyGrid, a=0.988e6, b=2.249e-6):
    """Watt fission spectrum integrated over each bin (thermal pool gets nothing)."""
    from scipy.integrate import quad
    f = lambda E: np.exp(-E / a) * np.sinh(np.sqrt(b * E))
    chi = np.zeros(grid.n)
    Ee = grid.E_edges
    for k in range(grid.n_slow):
        lo, hi = Ee[k + 1], Ee[k]
        if hi < 1e2:
            continue
        chi[k] = quad(f, lo, hi, limit=50)[0]
    return chi / chi.sum()


def elastic_transfer(grid: EnergyGrid, A: float) -> np.ndarray:
    """Dense transfer matrix T[k, m] = probability that elastic scattering of a
    neutron at the centre of bin k sends it to bin m (m >= k; the last column is
    the thermal pool). Lethargy gain has density exp(-du)/(1-alpha) on [0, eps].

    Within the thermal pool the scattering stays in the pool: T[th, th] = 1.
    """
    n = grid.n
    th = grid.thermal
    alpha = ((A - 1.0) / (A + 1.0)) ** 2
    eps = np.inf if alpha <= 0 else -np.log(alpha)
    ue = grid.u_edges
    T = np.zeros((n, n))
    norm = 1.0 - alpha
    for k in range(grid.n_slow):
        u0 = grid.u_mid[k]
        top = u0 + eps
        # bins m >= k with lower edge below top
        m_hi = np.searchsorted(ue, top, side="left")  # first edge >= top
        lo_e = np.maximum(ue[k:min(m_hi, grid.n_slow)], u0)
        hi_e = np.minimum(ue[k + 1:min(m_hi, grid.n_slow) + 1], top)
        p = (np.exp(-(lo_e - u0)) - np.exp(-(hi_e - u0))) / norm
        T[k, k:k + len(p)] = np.maximum(p, 0.0)
        # the remainder (beyond the last slowing-down edge) enters the thermal pool
        T[k, th] = max(0.0, 1.0 - T[k, :th].sum())
    T[th, th] = 1.0
    return T
