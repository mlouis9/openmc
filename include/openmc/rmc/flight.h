//! \file flight.h
//! \brief Forward correction flights (Stage 5): each flight carries a signed
//! parent to its next collision and returns the neutrons that collision
//! produces, with signed weights.
//!
//! Theory: docs/source/methods/rmc.rst, methods_rmc_flights.

#ifndef OPENMC_RMC_FLIGHT_H
#define OPENMC_RMC_FLIGHT_H

#include <cstdint>

#include "openmc/particle.h"
#include "openmc/rmc/bank.h"
#include "openmc/rmc/xs_probe.h"
#include "openmc/vector.h"

namespace openmc {
namespace rmc {

//! Optional track-length tally of the flights: signed flux by material and
//! energy of the flight (the uncollided flux of the parents).
struct FlightTally {
  vector<int32_t> materials; //!< indices into model::materials (bins)
  vector<double> E_edges;    //!< ascending [eV]
  vector<double> flux;       //!< [material][energy bin], signed track length

  bool active() const { return !materials.empty() && E_edges.size() > 1; }
  void reset();
};

//! Optional per-child and per-region outputs of propagate(), for exact
//! cancellation (which needs each child's parent, path length, and
//! nuclide) and for the correction tally (a collision estimator of the
//! fission rate by field region)
struct FlightAux {
  bool children {false};       //!< record the per-child arrays
  vector<int64_t> parent;      //!< [children] index of the parent in the bank
  vector<double> path;         //!< [children] flight path length [cm]
  vector<int> nuclide;         //!< [children] index into data::nuclides
  vector<double> E_in;         //!< [children] energy at the collision [eV]
  vector<double> u_in;         //!< [3 * children] direction at the collision
  vector<int> mt;              //!< [children] MT of the sampled reaction
  vector<double> region_fission; //!< [R] signed sum of w Sigma_f / Sigma_t
                                 //!< at collisions (if sized to R)
  vector<double> region_nu_fission; //!< [R] the same with nu Sigma_f
  //! [R] track-length estimate of the flights' nu-fission (along each
  //! flight's straight path up to its collision), and the expected-value
  //! estimate (int nu Sigma_f exp(-tau) ds along the whole straight path,
  //! with roulette every ev_rr_tau optical depths): both sized to R to enable
  vector<double> region_nf_tl, region_nf_ev;
  //! [R] the expected-value estimate along each site's own direction only
  //! (equal to region_nf_ev unless the conditional directions are on)
  vector<double> region_nf_ev0;
  //! the row (lattice scaling, see Row): [pin * R + r] the expected-value
  //! regional QOI per pin, and [(pin * R + r) * NX + x] the responses' (sized
  //! by the caller to enable; their sums over pins are region_nf_ev and
  //! region_x_ev)
  vector<double> pin_nf_ev, pin_x_ev;
  //! [R] collision estimate of the nu-fission of the completion region's
  //! flights (every collision of a flight that starts below the completion
  //! energy, see completion())
  vector<double> region_nf_comp;
  //! [children] collision index within the flight's history at which the
  //! child was emitted (0: the flight's first collision)
  vector<int> ncol;
  double ev_rr_tau {4.0}, ev_rr_p {0.25};
  //! per-flight records (diagnostics): parent index, collision estimates
  //! nu Sigma_f / Sigma_t and Sigma_a / Sigma_t at the collision (0 if the
  //! flight leaked), field region of the collision, flight energy
  vector<int64_t> f_parent;
  vector<double> f_p, f_a, f_E;
  vector<int64_t> f_region;
  //! twin physics (twin()): per flight, the optical-depth change dtau of the
  //! twin composition up to the collision (or along the whole flight if it
  //! leaked), and the twin's nu Sigma_f and Sigma_a at the collision, both
  //! over the reference Sigma_t; the twin's expected-value regional
  //! nu-fission [R]
  vector<double> f_dt, f_pt, f_at;
  //! twin: per flight, the loss per unit weight booked by the collision's
  //! outcome beyond Sigma_a / Sigma_t (the kill weight below the energy
  //! cutoff, less the gain factor - 1 of multiplying scatterings), and the
  //! collision nuclide (-1 if none)
  vector<double> f_x;
  vector<int> f_nuc;
  vector<double> region_nf_ev_t;
  //! [R * NX] expected-value tallies of the responses (responses()), the
  //! reference's and (twin) the twin's; sized by propagate when responses
  //! are set and the path tally is on
  vector<double> region_x_ev, region_x_ev_t;
  //! exact balancing (child_cells()): [pin][material class][NE + 1] the
  //! expected signed weight of the flights' children given the flown sites,
  //! scattering children by energy bin and, in the last entry, all fission
  //! children; sized by the caller to enable (one pin unless the row is on)
  vector<double> child_cells;
};

//! Coarse cells of the children's expected nets (exact balancing). A flight's
//! child is a zero-mean draw about its expectation given the flown site; the
//! expectation per cell is an integral along the site's straight path,
//! accumulated with the expected-value path tally: collision probability per
//! segment times the outcome's cell probabilities at the segment's material
//! (elastic scattering through elastic_below(), nu-fission over k).
struct ChildCells {
  bool on {false};
  vector<double> edges;   //!< [NE + 1] ascending [eV], the first at the energy cutoff or below
  vector<int> mclass;     //!< [n_materials] class of each material
  vector<int> rclass;     //!< [field regions] class of each region instead (the pins of a lattice), or empty
  int M {1};              //!< number of classes
  int NE() const { return static_cast<int>(edges.size()) - 1; }
};
ChildCells& child_cells();

//! Whether as many flights as particles means one flight of every particle with its own weight (a bank of unequal weights), instead of a
//! choice by |w| with equal weights
bool& flight_once();

//! The child of one collision by cell (flight.cpp); shared with the field's correction parts
void collision_cells(XsProbe& probe, int32_t m, double E, double k, const ChildCells& cc, double* q);

//! Coarse cells of the cone correction's first flights, filled by cone_first_flight() while child_cells() is on:
//! [2][class][NE + 1], the expected children (births at k = 1) and the correction's own emission
vector<double>& cone_cells();

//! Twin composition for correlated statepoints: the twin differs from the
//! loaded model by dN (atoms/b-cm) of nuclide nuc in material mat. With
//! ratio vectors set (one entry per bank particle: its reference and twin
//! weights over the weight it flies with), the flights also record the
//! twin's likelihood data and score both expected-value tallies.
struct TwinSpec {
  bool on {false};
  int32_t mat {-1};
  int nuc {-1};
  double dN {0.0};
  //! several nuclides (when set, they replace nuc and dN): the twin differs
  //! by dNs[j] atoms/b-cm of nuclide nucs[j]; every nuclide belongs to mat
  std::vector<int> nucs;
  std::vector<double> dNs;
  std::vector<double> ratio_r, ratio_t;
  //! sum_j dN_j sigma_j of the micro data at the probe's last state, for
  //! sigma the total (0), nu-fission (1) or absorption (2)
  double dsig(const Particle& p, int which) const
  {
    auto one = [&](int n, double d) {
      const auto& mi = p.neutron_xs(n);
      return d * (which == 0 ? mi.total : (which == 1 ? mi.nu_fission : mi.absorption));
    };
    if (nucs.empty())
      return one(nuc, dN);
    double s = 0.0;
    for (size_t j = 0; j < nucs.size(); ++j)
      s += one(nucs[j], dNs[j]);
    return s;
  }
};
TwinSpec& twin();

//! Parent selection of propagate(): multinomial by |w| (default) or
//! systematic (one shared uniform offset, flight j at (j + u) W / n), which
//! flies every equal-weight parent exactly once when n equals the bank size
bool& flight_systematic();
std::vector<uint64_t>& flight_keys();

//! Analog completion region: a flight that starts below E_c continues its
//! history through its scatterings while it stays below E_c (its fission
//! births and any scattering back above E_c end it and are its children),
//! and such flights are drawn imp times more often than their |w| (each
//! carrying 1 / imp of the unit weight). E_c = 0: off.
struct Completion {
  double E_c {0.0};
  double imp {1.0};
};
Completion& completion();

//! Diagnostics of one propagate() call
struct FlightStats {
  int64_t flights {0};
  int64_t leaked {0};
  int64_t captured {0};
  int64_t scattered {0};
  int64_t fissions {0};
  int64_t collisions {0}; //!< all collisions (more than flights with history)
  double W_abs {0.0}; //!< sum |w| of the parents
  //! Collision estimates over all collisions (signed): absorption
  //! sum w Sigma_a / Sigma_t, nu-fission sum w nu Sigma_f / Sigma_t, and the
  //! analog gain of multiplying scatterings sum w (yield - 1)
  double absorption {0.0};
  double nu_fission {0.0};
  double multiplied {0.0};
};

//==============================================================================
//! Propagates a signed bank by N analog flights. Flight j selects parent i
//! with probability |w_i| / W_abs, flies it from (r_i, Omega_i) at E_i to its
//! next collision (or out through a vacuum boundary), and at the collision:
//!
//! - chooses a nuclide m with probability Sigma_t,m / Sigma_t;
//! - with probability sigma_s,m / sigma_t,m, scatters with OpenMC's
//!   scatter(): one child, tag s, weight factor its realized yield (the
//!   particle's weight after the call times one plus the integer-yield
//!   copies it banked, which share its outgoing state);
//! - otherwise, with probability sigma_f,m / sigma_a,m, fissions: one child
//!   from sample_fission_neutron(), tag f, weight factor nu_m(E_i) / k;
//! - otherwise captures: no child.
//!
//! The child's weight is sgn(w_i) W_abs / N times its factor. The expected
//! children of parent i are w_i Sigma_P(E_i) / Sigma_t(E_i) times the
//! normalized production law, by tag. No OpenMC tallies, roulette, or fission
//! bank are touched.
//==============================================================================

//==============================================================================
//! Tables and outputs of the martingale (Bellman) control of analog histories.
//! For Q quantities of interest scored by the collision estimator
//! s_q = nu Sigma_f / Sigma_t at collisions in the regions mapped to q, the
//! control subtracts from each history's score the zero-mean sum of
//! Delta = V(Y_{j+1}) - E[V(Y_{j+1}) | Y_j] over its transitions, with
//!  - pre-flight value Vf[region, bin, q] (tabulated, isotropic),
//!  - pre-collision value Vc(x, E) = s_q(x, E) + p_s(x, E) U[region, bin, q]
//!    (scattering probability p_s pointwise, U tabulated),
//! the flight expectation of Vc 1{tau < tau_max} computed exactly along the
//! straight path, and the collision expectation of Vf after the outcome
//! estimated by p_s times the mean of Vf over m_extra independent
//! scattering outcomes drawn by OpenMC's scatter() (exchangeable with the
//! realized one, so Delta has zero mean exactly for any tables).
//==============================================================================
struct BellmanTables {
  int Q {0}, R {0}, NE {0};
  vector<double> E_edges;  //!< [NE + 1] ascending [eV]
  vector<int> region_q;    //!< [R] quantity scored in a region, or -1
  vector<double> Vf, U;    //!< [(R * NE) * Q]
  double tau_max {6.0};
  int m_extra {4};
  double gate_lo {0.0}, gate_hi {1e300}; //!< collisions controlled only in [lo, hi)
  bool control {true};
  bool learn {true};
  bool dir_mode {false}; //!< Vf := exact flight expectation (direction-resolved), m traces per collision
  // outputs (accumulated)
  vector<double> raw, ctl;          //!< [Q] sums over histories
  double raw_k {0}, raw_k2 {0}, ctl_k {0}, ctl_k2 {0}, src_k {0}, src_k2 {0}; //!< per-history totals
  vector<double> sum_f, sum_u;      //!< [(R * NE) * Q] sums of returns
  vector<double> cnt_f, cnt_u;      //!< [R * NE] counts
  int64_t n_segments {0};
  double* h_raw {nullptr}; //!< optional [n * Q] per-history raw scores
  double* h_ctl {nullptr}; //!< optional [n * Q] per-history controlled scores
  void reset_outputs();
};

//! Bank entries whose expected-value path tally propagate() skips (nonzero),
//! because their first flight was booked by ev_first_flight before the comb.
//! Ignored unless its size equals the bank's.
vector<int8_t>& ff_skip();
void set_expect_mode(int p1, int tally);
//! Data of the traced trial importance: adjoint emission qdag [R, G], MG total
//! cross sections st [n_model_materials, G], tail importance H [R, G], group
//! edges [G + 1] (ascending), optical length tau_max of each trace
void set_vr_trace(int64_t R, int G, const double* qdag, int n_mat, const double* st,
  const double* H, const double* edges, double tau_max);
//! u(x, Omega, E) = int_0^tau_max e^{-tau} qdag_g(x + s Omega) ds + e^{-tau_max} H
double vr_trace_u(Position x, Direction u, double E);
//! The lane adjoint along a line (patch 0099); vr_trace_u dispatches to it when set
void set_lane_line(int slot, int64_t R, int NL, const int* off, int G, const double* phid,
  int nF, const double* fine, const int* gof, int n_mat, int Lmax, const double* P, double scale,
  double tau_rr, double rr_p);
void lane_line_off();
void set_lane_flat(const double* u, int64_t n);
double lane_line_u(Position x, Direction u, double E);

class FlightPropagator {
public:
  FlightPropagator();

  //! Analog histories from the positive bank in (n of them, parents by w),
  //! fission children appended to out with weight W / n times nu / k; the
  //! raw and controlled collision estimates and the learning sums go into bt.
  FlightStats bellman(const SignedBank& in, int64_t n, double k,
    uint64_t seed, SignedBank& out, BellmanTables& bt);

  //! \param in       Parents (not modified)
  //! \param n        Number of flights
  //! \param k        Eigenvalue dividing fission production
  //! \param seed     Base seed; flight j uses its own stream
  //! \param out      Children are appended
  //! \param tally    Optional track-length tally (accumulated)
  //! \param aux      Optional per-child records and region tallies
  //! \param history  If true, a flight continues through its scatterings
  //!                 until it is captured, causes fission, or leaks, so
  //!                 that only fission children are banked; otherwise it
  //!                 ends at its first collision and banks the emission
  //!                 there (scattering or fission)
  FlightStats propagate(const SignedBank& in, int64_t n, double k,
    uint64_t seed, SignedBank& out, FlightTally* tally = nullptr,
    FlightAux* aux = nullptr, bool history = false);

  //! Expected-value pass of the importance control of the eigenvalue. For
  //! each site i of in (unit weight), along its straight path to the first
  //! collision (traced with roulette at every rr_tau optical depths, survival
  //! rr_p, so the result is unbiased), the expected collision-estimated
  //! nu-fission production (out[5i]) and absorption (out[5i+1]) of one flight,
  //! and unbiased estimates of the expected importance of its scattering
  //! (out[5i+2]) and fission (out[5i+3]) children under h[region * G + group]
  //! (group by edges, ascending), whose outgoing groups are estimated from J
  //! shadow collisions per cell instance met, drawn by the same collision
  //! routine as the flights; out[5i+4] is h of the site itself.
  void expect(const SignedBank& in, double k, const double* h, int G,
    const double* edges, int J, double rr_tau, double rr_p, uint64_t seed,
    double* out);
  void expect_multi(const SignedBank& in, double k, const double* h, int G, int C,
    const double* edges, int J, double rr_tau, double rr_p, uint64_t seed, double* out,
    const int32_t* qmap = nullptr, int Q = 0, double* out_tally = nullptr);

  //! Traced trial importance (patch 0097): for each site of in, out_u its own
  //! u(z) and out_e an unbiased estimate of the expected importance of its
  //! children, sum over M collision points sampled along its CE flight and J
  //! children each of u(child) times the child's weight factor, u traced by
  //! vr_trace_u (MG characteristic of the adjoint emission set by
  //! set_vr_trace)
  void expect_trace(const SignedBank& in, double k, int M, int J, uint64_t seed,
    double* out_u, double* out_e);

  //! Conditioned first flight: for each site of in, its weight times the
  //! expected-value regional nu-fission of its first flight along its own
  //! direction (uncollided attenuation integrated along the straight path,
  //! roulette every rr_tau optical depths with survival rr_p, so unbiased),
  //! summed into out[R].
  void ev_first_flight(const SignedBank& in, double rr_tau, double rr_p,
    uint64_t seed, double* out);

private:
  //! Outcome of the collision at the probe's state, for direction u
  struct Collision {
    int kind {0}; //!< 0 capture, 1 scatter, 2 fission
    int nuclide {-1};
    int mt {0};
    double factor {0.0};
    double E {0.0};
    Direction u;
  };
  Collision collide(Direction u, double k, uint64_t* seed);
  //! Outgoing energy of a scattering at the probe's state (nuclide by its
  //! scattering cross section), or -1 if killed below the cutoff
  double scatter_energy(Direction u, uint64_t* seed, Direction* u_out = nullptr);

  Particle g_; //!< geometry particle
  XsProbe probe_;
};

} // namespace rmc
} // namespace openmc

#endif // OPENMC_RMC_FLIGHT_H
