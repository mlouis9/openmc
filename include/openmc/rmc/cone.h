//! \file cone.h
//! \brief Analytic in-fuel correction C of the low-order control's scattering
//! emission (the "cone" control).
//!
//! Inside the fuel cylinder of a pincell the low-order angular flux is
//! modelled as the transport of the fuel's flat isotropic emission q(E) plus
//! an isotropic inflow psi_b(E) from the moderator,
//!   psi_m(x, W, E) = psi_b e^{-S l} + q (1 - e^{-S l}) / S,
//! with l the backward chord from x to the fuel surface along -W and S the
//! fuel's CE total cross section. Its elastic collision (all fuel nuclides,
//! isotropic centre-of-mass scattering, stationary targets) integrates over
//! the incident energies of the kinematic window and the azimuth of the cone
//! W.u = mu_L(E, E'):
//!   K psi_m(x, u, E') = sum_n int dE N_n s_n(E) / ((1 - a_n) E) <psi_m>_phi.
//! The table T(E', rho, |u_z|, psi) of K psi_m (rotationally symmetric, psi
//! the angle between the horizontal part of u and the radial direction) is
//! built once, and the correction is
//!   C(x, u, E') = lam [T(E', rho, |u_z|, psi) - S_r(E')],
//! with S_r the average of T over fuel region r (positions and directions),
//! so that C has no region-and-energy mean. C = 0 outside the fuel and
//! outside [E_lo, E_hi). The control's scattering emission is a_s (Q_F,s + C):
//! any C keeps the method exact, provided it is used consistently by the
//! add-back (state term and backward lines) and by the first-flight constants.

#ifndef OPENMC_RMC_CONE_H
#define OPENMC_RMC_CONE_H

#include <algorithm>
#include <cstdint>

#include "openmc/position.h"
#include "openmc/vector.h"

namespace openmc {
namespace rmc {

struct ConeTable {
  bool on {false};
  double R {0.4096};
  double lam {1.0};
  double E_lo {1.0}, E_hi {1.0e5};
  int32_t fuel_mat {-1};
  int NE {0}, nr {0}, nz {0}, nps {0};
  double lnE0 {0.0}, dlnE {1.0};
  vector<float> T;             //!< [NE][nr][nz][nps]
  vector<int> reg_fuel;        //!< field region -> fuel index or -1
  int n_fuel {0};
  vector<float> S;             //!< [NE][n_fuel] region averages of T
  //! First-moment (P1) part of the correction, any region and energy:
  //!   C_1(x, u, E) = lam_p1 3 u . q1(r, i) / (4 pi V_r dE_i),
  //! with q1 the field's first-moment emission (K1 J, region-integrated per
  //! bin i of p1_edges). It is part of the same C and is consumed by the same
  //! terms (the add-back's state term and lines, and its own first-flight
  //! constants, p1_first_flight), so any q1 keeps the method exact.
  bool p1 {false};
  double lam_p1 {1.0};
  vector<double> p1_edges;     //!< [nb + 1]
  vector<double> p1_c;         //!< [R][nb][3] 3 q1 / (4 pi V dE)
  //! optional second-moment part (15/2) u^T Q2 u / (4 pi V dE), Q2 traceless
  //! from (xx, yy, xy, xz, yz): [R][nb][5] already scaled
  vector<double> p2_c;
  int64_t p1_R {0};
  int p1_nb {0};
  bool active() const { return on || p1; }
  //! true if any part of C can be nonzero at E in material m
  bool covers(double E, int32_t m) const
  {
    return (on && m == fuel_mat && E >= E_lo && E < E_hi) ||
           (p1 && p1_nb > 0 && E >= p1_edges.front() && E < p1_edges.back());
  }
  //! C at (x, u, E') in field region r (0 outside the fuel or range)
  double eval(Position x, Direction u, double E, int64_t region) const;
  //! the cone part alone, and the first-moment part alone
  double eval_cone(Position x, Direction u, double E, int64_t region) const;
  double eval_p1(Direction u, double E, int64_t region) const;
  //! bin of E in p1_edges (-1 outside), and the first-moment part at a known bin
  int p1_bin(double E) const
  {
    if (!p1 || !(E >= p1_edges.front() && E < p1_edges.back()))
      return -1;
    const int i = static_cast<int>(std::upper_bound(p1_edges.begin(), p1_edges.end(), E) - p1_edges.begin()) - 1;
    return std::clamp(i, 0, p1_nb - 1);
  }
  double eval_p1_bin(Direction u, int i, int64_t region) const
  {
    if (i < 0 || region < 0 || region >= p1_R)
      return 0.0;
    const size_t k = static_cast<size_t>(region) * p1_nb + i;
    const double* c = &p1_c[k * 3];
    double v = u.x * c[0] + u.y * c[1] + u.z * c[2];
    if (!p2_c.empty()) {
      const double* d = &p2_c[k * 5];
      v += d[0] * (u.x * u.x - u.z * u.z) + d[1] * (u.y * u.y - u.z * u.z) +
           2.0 * (d[2] * u.x * u.y + d[3] * u.x * u.z + d[4] * u.y * u.z);
    }
    return lam_p1 * v;
  }
  //! table position (rho node coordinate)
  double rho_node(double rho) const;
};

ConeTable& cone_table();

//==============================================================================
//! Lattice model of the low-order angular flux used as a control variate in
//! the add-back's line quadrature. In the unfolded square lattice of pins
//! (pitch P, radius R) the flux arriving at x along W at energy E is the CE
//! flat-source transport of each material's average emission q_m(E) along the
//! backward ray through its first segments (graphite and fuel chords) until
//! the optical depth reaches tau_cut, closed by the moderator's isotropic
//! flux psi_b(E). The control at an outgoing state z = (x, u, E') is
//!   g(W) = sum_images kappa_m (a_s psi_m(x, W, E_in) - ref(E_in)),
//! kappa_m = N sigma_el(E_in) density / 2 pi with the true elastic kinematics
//! (elastic_stationary) and tabulated elastic cross sections. The lines
//! subtract g(W_line) and an independent stratified estimate of int g dW is
//! added, so the add-back stays unbiased for any model.
//==============================================================================
struct LatticeModel {
  bool on {false};
  double P {1.26}, R {0.4096}, tau_cut {4.0};
  int Mg {256};                       //!< directions of the mean of g
  int32_t fuel_mat {-1}, mod_mat {-1};
  vector<double> fe;                  //!< fine edges of the source arrays
  vector<double> qf, qg, pb;          //!< per-sr fuel, graphite emission; moderator flux
  vector<double> Ex;                  //!< union energy grid of the xs tables
  vector<double> stf, stg;            //!< fuel, graphite CE totals on Ex
  vector<int> nuc;                    //!< nuclide indices of the elastic tables
  vector<vector<double>> sel;         //!< micro elastic [b] on Ex per nuclide
  vector<int> lg;                     //!< log-uniform index table of Ex
  double lg0 {0.0}, lgd {0.0};
  void index();                       //!< builds lg after Ex is set
  void locate(double E, size_t& i, double& f) const;
  double interp(const vector<double>& y, double E) const;
  double at(const vector<double>& y, size_t i, double f) const { return y[i] + f * (y[i + 1] - y[i]); }
  double src(const vector<double>& a, double E) const;
  //! model angular flux arriving at x travelling along W (unit amplitude)
  double psi(Position x, Direction W, double E) const;
  double psi_at(Position x, Direction W, double E, size_t i, double f) const;
  int slot_of(int i_nuclide) const;
  //! the model's elastic collided emission at (x, u, E): int kappa psi dW
  //! over Mg stratified directions (unit amplitude, stationary targets)
  double kpsi(Position x, Direction u, double E, int Mg, uint64_t* seed) const;
};

LatticeModel& lattice_model();

//! Build the table. qf, pb: per-sr fuel emission and moderator inflow on the
//! field's fine bins (fine_edges, nf + 1); region_w [n_fuel][nr] the radial
//! weights of each fuel region on the rho nodes; reg_fuel [R].
void cone_build(int32_t fuel_mat, double R, double lam, double E_lo, double E_hi, int NE, int nr, int nz,
  int nps, int nphi, int nwin_heavy, int nwin_light, const double* fine_edges, int nf, const double* qf,
  const double* pb, const int* reg_fuel, int64_t n_regions, const double* region_w, int n_fuel,
  double sqrtkT, double density_mult);

//! First-flight CE rates of the source C (per unit a_s), by n points drawn
//! uniformly in the fuel cylinder (|z| < zh), isotropic, with E from the
//! table's |C| energy profile: out = [X (nu-fission), L (absorption), R_r
//! (nu-fission by field region, R of them)].
void cone_first_flight(int64_t n, uint64_t seed, double zh, double tau_max, vector<double>& out);

//! Set the first-moment part: q1 [3][R][nb] region-integrated per bin,
//! edges [nb + 1], V [R] region volumes, scale lam (on = false clears it).
void cone_p1_set(bool on, int64_t R, int nb, const double* q1, const double* edges, const double* V, double lam,
  const double* q2 = nullptr);

//! First-flight CE rates of the first-moment part (per unit a_s), by n points
//! uniform in the field's box, isotropic, with E from the bins' |q1| profile:
//! out = [X (nu-fission), L (net loss as the field's constants: absorption
//! and cutoff kill below 1 MeV), R_r (nu-fission by field region)].
void p1_first_flight(int64_t n, uint64_t seed, double tau_max, vector<double>& out);

//! Fission births of the first-moment part's first flight (per unit a_s),
//! the fission tag's share of its defect: n source points as in
//! p1_first_flight; each flight's fission production / k is concentrated in
//! one site drawn in proportion to it along the flight, where an outgoing
//! fission neutron is drawn (sampler route). Unbiased for
//! int K_f psi~[C_1] / k. Births: x [3m], E [m], u [3m], w [m] (w of a birth
//! already divided by n).
void p1_fission_births(int64_t n, uint64_t seed, double k, double tau_max, vector<double>& x,
  vector<double>& E, vector<double>& u, vector<double>& w);

} // namespace rmc
} // namespace openmc

#endif
