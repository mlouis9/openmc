//! \file correction.h
//! \brief Kernels of the correction tallies and of exact cancellation:
//! the field's CE reaction rate by region from backward characteristics,
//! the fission emission density of a nuclide, and the near point kernel of
//! an isotropic parent's next collision.
//!
//! Theory: docs/source/methods/rmc.rst, methods_rmc_tallies and
//! methods_rmc_cancellation.

#ifndef OPENMC_RMC_CORRECTION_H
#define OPENMC_RMC_CORRECTION_H

#include <cstdint>

#include "openmc/particle.h"
#include "openmc/position.h"
#include "openmc/rmc/backward.h"
#include "openmc/rmc/field.h"
#include "openmc/rmc/mg_control.h"
#include "openmc/rmc/tracer.h"
#include "openmc/rmc/xs_probe.h"
#include "openmc/vector.h"

namespace openmc {
namespace rmc {

//! The field part of the correction tally: for each region R, unbiased
//! estimates of X_{y,R} = int_R int int Sigma_f psi_y dE dOmega dV and the
//! same with nu Sigma_f, where psi_y = G Q_y is the CE angular flux of
//! emission component y in {s, f} (a = 1, no 1/k). Points are uniform in
//! the field's box, one isotropic direction each with a backward CE trace,
//! and n_E incident energies drawn from the region's lifted MG flux
//! (log-uniform where the region has none).
//! With MG tables, the same points also score the MG nu-fission rate of the
//! MG flux on the same backward paths (a control variate whose mean can be
//! computed once to high precision): nu_fission_mg, and the sum of squares
//! of the per-point difference nu_fission - nu_fission_mg.
void set_field_tally_capture(int on);
void set_field_tally_box(const double* lo, const double* hi);

struct FieldTallyResult {
  vector<double> fission;       //!< [R][2]
  vector<double> nu_fission;    //!< [R][2]
  vector<double> fission_sq;    //!< [R][2] sum of squares of per-point scores
  vector<double> nu_fission_mg; //!< [R][2] (with MG tables)
  vector<double> diff_sq;       //!< [R][2] (with MG tables)
};

struct KernelScratch;

//! A physical emission record of the bank, for grouped cancellation at
//! fission births (deterministic-mixture estimator): the law its departure
//! energy and direction are drawn from.
struct EmissionRecord {
  Position r;
  int kind {-1};   //!< 0: isotropic direction at the sampled energy E
                   //!< 1: stationary-target elastic scattering off nuclide
                   //!<    `nuclide` at incident (E, u)
  double E {0.0};  //!< departure energy (kind 0) or incident energy (kind 1)
  Direction u;     //!< incident direction (kind 1)
  int nuclide {-1};
  double w {0.0};  //!< signed weight
  double m {1.0};  //!< expected number of flights of this record
};

//! Connection sums of a record to a fission candidate at x (nuclide l,
//! emitted energy E_f): over the reflected straight paths shorter than d_max,
//!   q = sum a(d) exp(-tau(e)) / r^2 sigma_f,l(x, e) chi_l(E_f | e),
//!   J = w sum a(d) exp(-tau(e)) / r^2 nu_l(e) / k sigma_f,l(x, e) chi_l(E_f | e),
//! with a the record's angular density at the departure direction d of the
//! path and e the departure energy that goes with it. Only paths shorter
//! than d_max are counted: the grouped estimator applies to candidates whose
//! own flight was shorter than d_max, and the others keep ordinary weights.
void connection(const FrozenField& field, const EmissionRecord& rec, Position x,
  int32_t mat, double sqrtkT, double dm, int l, double E_f, double d_max,
  double k, KernelScratch& tracer, XsProbe& probe, double& q, double& J);

//! Density with which a realized particle rec (site r, direction u, energy
//! E) produces the outgoing state (y, E2, u2) after two elastic collisions
//! with nuclide nuc off a stationary target, the first on its own path within
//! s_max, the second at y after a flight shorter than d_max, both in material
//! mat_c and both above E_min (per unit volume, energy and solid angle).
//! A parent particle with a known smooth law: fixed site r; energy from
//! [E_lo, E_hi) with density table row (table, region) of a [2][R][F] table
//! on the fine grid (table < 0: uniform); direction uniform in bin (imu, iph)
//! of n_mu x n_phi bins of (z cosine, azimuth), or isotropic (n_mu <= 0)
struct SmoothParent {
  Position r;
  double E_lo, E_hi;
  int table;
  int64_t region, n_regions;
  int n_mu, n_phi, imu, iph;
  // table == -2: a fission birth, energy law chi(E | E_f) of nuclide nuc_f
  // in material mat_f (its emission law, smooth in E)
  double E_f {0.0};
  int nuc_f {-1};
  int32_t mat_f {-1};
};

//! Density of (y, E2, u2) from one flight (shorter than d_max) and one
//! stationary elastic collision with nuclide nuc at y (material mat_y)
double one_collision_density(const SmoothParent& par, Position y, double E2,
  Direction u2, int nuc, int32_t mat_y, double d_max, double E_min,
  const double* dens, const vector<double>& fine, Position lo, Position hi,
  KernelScratch& tr, XsProbe& probe, double* abs_total = nullptr);

//! two_collision_density for any nuclides (first collision nuc1 on the
//! record's path in any material holding it, second nuc2 at y in mat_y)
//! Grouped two-collision sums (num = sum_j w_j K_j, den = sum_j |w_j| K_j)
//! over member[offset[c]:offset[c+1]] for every candidate, with each
//! record's path traced once; n_eval returns the number of feasible pairs.
//! Lanes of the long-ray residual, kept as exact-cancellation records for
//! the children of its points. A lane is one ray at one incident energy E;
//! along its scored part the signed density of elastic emissions (per unit
//! length, per steradian of the emission direction) is
//!   c Sigma_el,n1(E) (psi_CE(s) - ref(s)) p(mu1)/2pi,
//! and the absolute density the points are actually drawn with is the same
//! with |psi_CE - psi_b| + |psi_b - ref| (separate draws) or |psi_CE - ref|
//! (shared draw), c = C0 / p_E(E). Chunks of consecutive segments are the
//! records.
struct LaneSeg {
  Position p;      //!< start of the scored part of the segment
  Direction u;
  double len;
  int32_t mat;
  double sce, qce, pce;  //!< CE: Sigma_t, q/Sigma_t, psi at p
  double sb, qb, pb;     //!< band: Sigma_k, q_k/Sigma_k, psi_k at p (no g_k)
  double ref;            //!< control at the segment (with g_k / 4pi)
};
struct LaneChunk {
  int64_t a, b;    //!< segments [a, b) of LaneStore::segs
  double E, c, gk, len;
  int merge;
  int64_t region;  //!< region of its first segment
  int64_t ray {-1};  //!< ray of the long-ray call
  int k {-1};        //!< energy index on the ray
  int lane {-1}, kb {-1}, g {-1}, fi {-1};  //!< band lane, band, group, fine bin of E
};
struct LaneStore {
  vector<LaneSeg> segs;
  vector<LaneChunk> chunks;
  //! the long-ray call's context, to evaluate the hybrid far-part amplitude
  //! anywhere on a chunk (lane_far_terms): amplitudes, band library slot,
  //! control (copied), hybrid depth and skip range, path table in use
  double a_s {1.0}, a_f {1.0};
  int64_t epoch {0};  // distinct for every stored lane context
  int slot {1}, NL {0};
  vector<double> phi;
  double hyb_d {0.0};
  bool hyb_t1 {false}, table {false};
  int32_t skip_m {-1};
  double skip_lo {0.0}, skip_hi {0.0};
  void clear()
  {
    segs.clear();
    chunks.clear();
  }
};
//! The far-part integrands of a lane record at distance t along segment L of
//! chunk ch: a1 (T1 part, psi_CE - psi_b - delta psi_d with the hybrid) and
//! a2 (T2 part, psi_b - g psi~_d with the hybrid, psi_b - control without),
//! exactly as long_ray_residual forms them at a site there (forward.cpp)
void lane_far_terms(const LaneStore& st, const LaneChunk& ch, const LaneSeg& L, double t,
  double& a1, double& a2);
//! Per-candidate image labels of the exact kernels (unfolded end point of
//! the candidate's own last flight; set for one grouped-sums call)
extern thread_local const double* tc_label;
vector<double>& tc_labels();

//! slot 0: the latest long-ray call's lanes; slot 1: the call before
LaneStore& lane_store(int slot);

//! Grouped sums for the elastic children of lane points: num = sum_j f_j,
//! den = sum_j a_j over the chunks member[offset[c]:offset[c+1]] of store
//! slot (signed and absolute densities of each candidate, as for
//! two_collision_group_sums).
void lane_group_sums(int64_t n_cand, const double* y, const double* E2,
  const double* u2, const int32_t* nuc1, const int32_t* nuc2, const int32_t* mat_c,
  const int64_t* offset, const int64_t* member, int slot, double d_max, double E_min,
  Position lo, Position hi, double* num, double* den);

void two_collision_group_sums(int64_t n_cand, const double* y, const double* E2,
  const double* u2, const int32_t* nuc1, const int32_t* nuc2, const int32_t* mat_c,
  const int64_t* offset, const int64_t* member, int64_t n_rec, const double* rec_r,
  const double* rec_u, const double* rec_E, const double* rec_w, double s_max,
  double d_max, double E_min, Position lo, Position hi, double* num, double* den,
  int64_t* n_eval);

double two_collision_general(const EmissionRecord& rec, Position y, double E2,
  Direction u2, int nuc1, int nuc2, int32_t mat_y, double s_max, double d_max,
  double E_min, Position lo, Position hi, KernelScratch& tr, XsProbe& probe);
double two_collision_density(const EmissionRecord& rec, Position y, double E2,
  Direction u2, int nuc, int32_t mat_c, double s_max, double d_max,
  double E_min, Position lo, Position hi, KernelScratch& tr, XsProbe& probe);

//! Candidate weight W = sum_j J_j / sum_j m_j q_j over the group's records.
//! Returns false (and leaves W) if the denominator is not positive.
bool grouped_fission_weight(const FrozenField& field,
  const vector<EmissionRecord>& group, Position x, int l, double E_f,
  double d_max, double k, KernelScratch& tracer, XsProbe& probe, double& W);

//! Netting bins of the forward residual: zone of every field region; energy
//! bin of every fine bin of the lifts; the lift's mass fraction of every
//! energy bin within its group, [2 tags][materials][n_ebin] (tag s for
//! scattering output, tag f for fission output); direction bins n_mu x n_phi.
struct ForwardBins {
  const int32_t* zone {nullptr};
  int n_zone {0};
  int n_mu {2}, n_phi {4};
  const int32_t* fine2e {nullptr};
  int n_ebin {0};
  const double* frac {nullptr};
};

//! The field's first-collision emission by netting bin from forward rays:
//! CE minus multigroup deposits on the same rays (diff) and the multigroup
//! deposits (low), per source tag; [2 * n_bins] each, n_bins = 2 * n_zone *
//! n_ebin * n_mu * n_phi. With mg_only, only the multigroup deposits, with
//! every source group carried exactly by each ray. n_out forced scatterings
//! and n_out_f forced fissions (n_out if 0) per material and source energy.
void forward_residual_bins(const FrozenField& field, const MGTables& mg,
  int64_t n_rays, int n_E, int n_out, double cutoff, uint64_t seed,
  const ForwardBins& fb, bool mg_only, double* diff, double* low,
  int n_out_f = 0);

//! First-collision rates of the field's emission by forward rays integrated
//! analytically: rate[2 * tag + x], x = 0 nu-fission production, 1 net loss
//! (absorption less the gain of multiplying scatterings). n_E energies per
//! ray; n_E <= 64. var: variance of each mean.
void field_first_flight_rates(const FrozenField& field, int64_t n_rays,
  int n_E, const TailOptions& tail, uint64_t seed, double du, double sigma_e,
  double rate[4], double var[4], const MGTables* mg = nullptr,
  double mg_rate[4] = nullptr, double diff_var[4] = nullptr,
  const double* eta = nullptr, double eta_f = 0.0, int n_out = 1,
  double worth[4] = nullptr);

//! CE nu-fission production of the field's first-flight flux per source tag,
//! X_y = <nu Sigma_f, G Q_y>, by backward points drawn from the field's own
//! lifted MG fission rate (region, group, energy within the group), n_E
//! energies per point on one isotropic path. var: variance of each mean.
void field_fission_production(const FrozenField& field, const MGTables& mg,
  int64_t n_points, int n_E, const TailOptions& tail, uint64_t seed,
  double X[2], double var[2], int score = 0,
  double du = 0.0, double sigma_e = 1.0, int classes = 16);

void field_reaction_tally(const FrozenField& field, int64_t n_points,
  int n_E, const TailOptions& tail, uint64_t seed, FieldTallyResult& out,
  const MGTables* mg = nullptr);

//! Outgoing-energy density [1/eV] of one fission neutron of nuclide
//! i_nuclide at incident energy E_in, as sample_fission() and
//! sample_fission_neutron() produce it: partial fission reactions weighted
//! by their cross sections. The probe's last total() call must be at E_in
//! in a material containing the nuclide.
double fission_chi(int i_nuclide, const XsProbe& probe, double E_out);

//! Density per unit volume, at x, of the next-collision site of a parent at
//! xp flying isotropically at energy E, restricted to flight paths shorter
//! than d_max: sum over the images of xp under the problem's reflective
//! box faces within d_max of x of exp(-tau) / (4 pi d^2), tau the optical
//! depth at E along the reflected path from x toward the image. Multiply by
//! Sigma_t(x) for the collision density. Only reflective boxes are
//! supported (lo, hi its faces).
//! Scratch geometry particle for near_kernel()
struct KernelScratch {
  Particle p;
  Particle& scratch() { return p; }
};

double near_kernel(Position x, Position xp, double E, double d_max,
  Position lo, Position hi, KernelScratch& scratch, XsProbe& probe,
  SegmentList& seg);

} // namespace rmc
} // namespace openmc

#endif // OPENMC_RMC_CORRECTION_H
