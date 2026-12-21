//! Continuous correlated forward residual for a homogeneous reflective box.
#ifndef OPENMC_RMC_FORWARD_H
#define OPENMC_RMC_FORWARD_H

#include <map>

#include "openmc/rmc/bank.h"
#include "openmc/rmc/mg_control.h"

namespace openmc {
namespace rmc {

//! Sample a CE-minus-reconstructed-MG residual, then the analytic MG-field
//! remainder. Only one spatially uniform region/material in a reflective
//! box is supported. There is no source projection or cancellation.
//! part: 0 full residual, 1 CE production, 2 MG production, 3 CE-MG,
//! 4 analytic MG-field remainder. Diagnostics: sums CE, MG, |difference|,
//! |remainder|, number of null samples. Fission includes 1/k.
void forward_homogeneous(const FrozenField& field, const MGTables& mg,
  Tag tag, int64_t n, const double a[2], double b, double k, uint64_t seed,
  SignedBank& out, double diagnostics[5], int part = 0);

//! A preliminary RESOLVE energy representation (Mylotte and Forget): per
//! material index m and group g, an orthonormal basis of flux-per-lethargy
//! functions U (n fine bins x L lanes, piecewise constant on the bins given
//! by edges), with the eigenvalues D of the projected total cross section,
//! so that the uncollided flux in m attenuates lane by lane, exp(-D_k l).
//! Crossing matrices map lane coefficients between materials; source
//! vectors give the lane coefficients of a region's emission lift.
struct ResolveBlock {
  vector<double> edges; //!< n + 1 ascending energies [eV]
  int n {0}, L {0};
  vector<double> U, D;  //!< U row-major n x L
  //! Optional band structure (subgroup libraries): band of every bin, band
  //! lethargy widths, and per band its bins with the cumulative draw weights
  //! (lethargy width times a per-bin weight, the elastic cross section)
  vector<int> band;
  vector<double> band_mass;
  vector<vector<int>> band_bins;
  vector<vector<double>> band_cdf;
};
struct ResolveLibrary {
  int n_mat {0}, n_groups {0};
  vector<ResolveBlock> block; //!< index m * n_groups + g
  std::map<int64_t, vector<double>> cross;  //!< key (from, to, g): L_to x L_from
  std::map<int64_t, vector<double>> source; //!< key (region, tag, g): L of the region's material
  //! Cumulative band masses a_k of each source (band libraries), built lazily
  mutable std::map<int64_t, vector<double>> source_cdf;
  void clear()
  {
    block.clear();
    cross.clear();
    source.clear();
    source_cdf.clear();
    n_mat = n_groups = 0;
  }
  const ResolveBlock* get(int m, int g) const
  {
    if (m < 0 || m >= n_mat || g < 0 || g >= n_groups)
      return nullptr;
    const auto& b = block[static_cast<size_t>(m) * n_groups + g];
    return b.L > 0 ? &b : nullptr;
  }
  static int64_t cross_key(int from, int to, int g)
  {
    return (static_cast<int64_t>(from) * 1000 + to) * 100 + g;
  }
  static int64_t source_key(int64_t region, int tag, int g)
  {
    return (region * 10 + tag) * 100 + g;
  }
};
//! Library slots: 0 the partner, 1 the proposal bands (forward_points part
//! 8). With slot -1, the slot selected by resolve_select() (for loading).
ResolveLibrary& resolve_library(int slot = -1);
void resolve_select(int slot);

//! Points of the continuous correlated forward residual (forward_points)
struct ForwardPoints {
  vector<Position> r;
  vector<Direction> u;
  vector<double> E;
  vector<int64_t> region;
  vector<int32_t> material;
  vector<double> w_ce, w_mg; //!< the two terms of the signed weight
  vector<int> group_in;      //!< source group
  vector<Position> src;      //!< source site of the point's ray
  vector<int64_t> src_region;
  vector<int> src_tag;       //!< source tag (field emission s or f)
  vector<double> factor;     //!< the ray's source weight (w = factor * density ratio)
  vector<double> dist;       //!< path length from the source site to the point
  //! Sums of the weights by channel: key ((nuclide + 2) * 1000 + MT) * 100 +
  //! material * 10 + outgoing group. CE: nuclide index and MT (2 elastic, 18
  //! fission, others non-elastic). Multigroup (nuclide -1): MT 990 the
  //! elastic share, 991 the remainder, 992 fission.
  std::map<int64_t, double> channel;
  void add(int nuclide, int mt, int32_t material, int group, double w)
  {
    if (group < 0 || material < 0)
      return;
    channel[((static_cast<int64_t>(nuclide) + 2) * 1000 + mt) * 100 + material * 10 + group] += w;
  }
  void clear()
  {
    channel.clear();
    r.clear();
    u.clear();
    E.clear();
    region.clear();
    src.clear();
    src_region.clear();
    src_tag.clear();
    factor.clear();
    dist.clear();
    material.clear();
    w_ce.clear();
    w_mg.clear();
    group_in.clear();
  }
};

//! The field's first-collision emission of one tag, CE minus a multigroup
//! reconstruction, as signed points on any field (see forward.cpp). part 0:
//! the density part (CE stationary elastic or fission against the paired
//! multigroup emission); 1: CE non-elastic scattering, unpaired; 2: the
//! unpaired share of the multigroup scattering. lambda: probability of the CE
//! component of the mixture proposal. Diagnostics: sums of w_ce, w_mg,
//! |w_ce - w_mg|, |w_ce| + |w_mg|, null samples, paths without collision;
//! then (part 0, weighted like w) for alternative multigroup partners:
//! |CE - m1s|, |CE - m1|, |CE - p1|, |CE - p0|, |p0 - MG|, |p1 - p0|,
//! |m1 - p1|, m1, m1s, p0 - MG. m1s and m1 apply the CE kernel to the
//! multigroup-attenuated group flux, with the source region's emission lift
//! or the collision region's flux lift; p1 and p0 are the P0+P1 and P0
//! Legendre truncations of m1 in the incident-outgoing cosine (tag s); for
//! tag f, p0 is m1 averaged over the incident energy. Part 4 also gives
//! |CE - pn| (16): pn is the multigroup partner with a P1 elastic transfer,
//! (1 + 3 mu mubar(g -> g')), mubar from OpenMC's elastic sampling.
//! Part 5: the RESOLVE partner (the CE law applied to the uncollided flux
//! carried in RESOLVE lanes); diagnostics 17-19: |CE - partner| with the
//! exact angular law, its P1, P3 (and 20: P7) truncation (tag s). Part 6
//! banks the P3 partner, part 7 the exact one without the moment diagnostics.
//! Part 8 (tag s): as part 7 with a third proposal component drawn from the
//! band (subgroup) library of slot 1, with probability 0.45 (CE: lambda, MG:
//! the rest).
//! Source-group weights u_g of forward_points (empty: 1): groups are drawn in
//! proportion to the emission times u_g and the points weighted by 1 / u_g
vector<double>& forward_group_weights();

//! Source energies of forward_points drawn partly by the first-collision
//! fission yield: beta, the mixing probability (0: off), and a bit mask of
//! the source tags (bit 0: s, bit 1: f) of the points it applies to
struct ForwardEnergyImportance {
  double beta = 0.0;
  int tags = 0;
};
ForwardEnergyImportance& forward_energy_importance();

//! A forward point's ray, as a record for exact cancellation
struct PointRay {
  Position x0;
  int64_t r0;
  int y, g;
  double factor;
};

//! Densities, per unit volume, energy and solid angle at (x, Eo, uo), with
//! which the elastic point sampler (part 8, tag s) produces a point from the
//! source site of pr (direction isotropic, source energy integrated): T the
//! target (CE minus band partner) and Q the proposal; rays within d_max.
//! Uses the context of the last forward_points(tag s, part 8) call.
void point_ray_density(const FrozenField& field, const MGTables& mg, const PointRay& pr,
  Position x, double Eo, Direction uo, double d_max, double& T, double& Q);

void forward_points(const FrozenField& field, const MGTables& mg, Tag tag, int part,
  int64_t n, const double a[2], double k, double lambda, uint64_t seed,
  ForwardPoints& out, double diagnostics[24]);

//! Band first-flight sweep (see forward.cpp): region-integrated uncollided
//! flux of the field's emission in every band of the band library in slot.
//! Phi is [regions][offset[G]], band k of group g at offset[g] + k.
//! tags: bit 0 the field's tag-s emission, bit 1 tag f (3: both); 0: the
//! external source band_external_source(), [regions][bands] per unit volume.
//! With band_moment_centroids() set ([R x 3]), also tallies the transient
//! parts' first spatial moments about them and the currents into
//! band_moments() (Mx, J: [R x NL x 3] each, region-integrated).
void band_sweep(const FrozenField& field, int slot, int64_t n_rays, double dead,
  double active, uint64_t seed, vector<double>& Phi, vector<int>& offset, int n_sample = 0,
  int tags = 3);
vector<double>& band_external_source();
vector<double>& resolve_adjoint_source();
vector<double>& resolve_adjoint_flux();
int& resolve_adjoint_n();
//! Hybrid near sweep in continuous energy: the depth-d control is swept with
//! the CE total cross section and CE source at the lane energy (the band
//! sweep then only serves the T1/T2 bookkeeping), instead of the band sweep
//! plus its tangent-linear CE correction (needs hyb_t1)
bool& hyb_ce_mode();
//! Add-back sums every elastic image of the material at x (else one label)
bool& hyb_all_images();
int& lr_lhs();
class XsProbe;
//! Capture (absorption - fission) of nuclide lr_qoi_capture_nuclide() in material m [1/cm] at the probe's last total() state
double qoi_capture_macro(XsProbe& probe, int32_t m, double dm);
int& lr_qoi_capture_nuclide();
//! RESOLVE lanes of the QOI's low part on the long rays (patch 0099): library slot,
//! lane offsets and the frozen field's lane source per tag [2 x R x NL] per unit solid angle
struct QoiLanes {
  bool on {false};
  int slot {2}, NL {0};
  int64_t R {0};
  vector<int> off;
  vector<double> q;
};
QoiLanes& qoi_lanes();
//! geometric control lanes (round 15): NC one-group proxy channels swept on the long rays'
//! segments with Sigma_t [NC][R] and isotropic source per unit solid angle [NC][R] per field
//! region; their scored track integrals are cheap controls of the QOI lanes' sampling error,
//! whose means are a property of the geometry and of these fixed proxies alone
struct GeomControl {
  bool on {false};
  //! proxy-only sweep (the geometry file): skip the field's MG and QOI lanes and
  //! accumulate the scored length per region in gc_len
  bool only {false};
  int NC {0};
  int64_t R {0};
  vector<double> sig, q;
};
GeomControl& geom_control();
double& lr_qoi_seconds(); //!< thread-seconds spent in tally-only QOI records (summed over threads) //!< QOI response = capture of this nuclide (-1: nu-fission)
bool& lr_qoi_fissile(); //!< tally-only records only in regions with nu-fission
int& lr_qoi_K();   //!< tally-only energies per long ray (pins' difference term)
vector<double>& lr_qoi_cdf();
vector<double>& resolve_current(); //!< [3][R][NL] current of the last resolve_sweep (when on)
bool& resolve_current_on();
bool& resolve_moment2_on(); //!< with the current, also M = int (Omega Omega - I/3) psi: comps 3..7 = xx, yy, xy, xz, yz //!< their own cumulative proposal over the rays' fine bins (empty: the rays')
//! multigroup lanes carried by band_sweep alongside the bands (set with the
//! long rays' MG totals): totals [n_mat][G] and the last sweep's
//! region-integrated MG flux [R][G]
struct BandMg {
  vector<double> st;
  int n_mat {0}, G {0};
  vector<double> phi;
};
BandMg& band_mg();   //!< long rays: 1 energy LHS, 2 direction LHS (bit mask)

//! RESOLVE lane sweep (see forward.cpp): as band_sweep with the external
//! source, for a library whose lanes are the eigenvectors of a common
//! orthonormal basis per group in each material (block (m, g): U, D), with
//! the crossing matrices (from, to, g) applied to the angular flux whenever
//! the ray changes material. The source q [regions][offset[G]] is per unit
//! volume in the region's own material lanes; Phi is returned in the same
//! lanes, region-integrated.
void resolve_sweep(const FrozenField& field, int slot, int64_t n_rays, double dead,
  double active, uint64_t seed, vector<double>& Phi, vector<int>& offset);

//! Long-ray forward residual (terms T1 and T2 of the four-term split of
//! B Q^F - Q^F; see forward.cpp, long_ray_residual).
vector<double>& band_moment_centroids();
std::pair<vector<double>, vector<double>>& band_moments();
//! Collisions of given incident states with OpenMC's own routines: for each
//! state (x, E, u, tag), the production of the tag at x (fission / k) and one
//! draw of the outgoing state (sampler route, all channels).
void collide_states(int64_t n, const double* x, const double* E, const double* u,
  const int* tag, double k, uint64_t seed, double* production, double* E_out,
  double* u_out);
struct LongRayOptions {
  int64_t n_rays {0};
  int K {1};               //!< incident energies per ray
  int n_sites {1};         //!< collision sites per energy
  double tau_dead {30.0};  //!< optical depth of the dead zone (both lanes)
  double dead_max {500.0}; //!< cap on the dead length [cm]
  double active {200.0};   //!< scored length [cm]
  double a_s {1.0}, a_f {1.0}, k {1.0};
  uint64_t seed {1};
  int slot {1};            //!< band library
  const double* phi_cv {nullptr}; //!< [R x NL] band flux per unit volume (control)
  const double* e_edges {nullptr}; //!< incident-energy proposal: bin edges
  const double* e_cdf {nullptr};   //!< and cumulative probabilities (n_e)
  int n_e {0};
  int merge {1};           //!< 1: share the draw when T1, T2 differ in sign
  //! Shaped control (optional): per region and lane, the gradient of the
  //! band scalar flux density [R x NL x 3] about the region's reference
  //! point x_R (centroid [R x 3]) and the current density j [R x NL x 3];
  //! the control at (x, Omega) is g_k/4pi (phi + grad.(x - x_R) + 3 j.Omega)
  const double* phi_grad {nullptr};
  const double* phi_cur {nullptr};
  const double* centroid {nullptr};
  //! First-moment control of the fission tag only (optional): current
  //! density j [R x NL x 3] of the control per region and lane. T2 of tag f
  //! subtracts g_k/4pi 3 j.Omega at the ray's direction as well; fission
  //! emission does not depend on the incident direction, so the image of the
  //! subtracted term is exactly zero and nothing is added back
  const double* f_cur {nullptr};
  //! > 0: keep the lanes as exact-cancellation records (lane_store(0), the
  //! previous call's moved to slot 1), cut into chunks of about this length
  double chunk_len {0.0};
  //! != 0: draw the sites (and outgoing states) from this stream instead,
  //! so that the lanes are those of `seed` (gates)
  uint64_t site_seed {0};
  //! T1 only (T2 sampled elsewhere, e.g. band_ray_t2)
  bool t1_only {false};
  //! hybrid forward control (scattering sites): the T2 control is the band
  //! flux swept over the last hyb_d cm upstream from the flat control, and,
  //! with hyb_t1, the T1 control is its tangent-linear prediction over the
  //! same depth. The dead length is raised to at least hyb_d. The add-back
  //! is backward_residual_s with the same hyb_d and hyb_t1.
  double hyb_d {0.0};
  bool hyb_t1 {false};
  //! the hybrid control is not applied (plain flat control) at sites of
  //! material hyb_skip_m with lane energy in [hyb_skip_lo, hyb_skip_hi)
  int32_t hyb_skip_m {-1};
  double hyb_skip_lo {0.0}, hyb_skip_hi {0.0};
  //! carve-out backward mode: scattering sites emit their T1 + T2 only inside
  //! the skip region (material hyb_skip_m, lane energy in [lo, hi)), and
  //! backward_residual_s leaves those incident states out of its trace
  bool carve_rays {false};
  //! site position within the chosen segment from a mixture of a uniform
  //! and the two exponentials of the lanes' fluxes (proportional to their
  //! parts of the site-density integrand), instead of uniform
  bool site_expo {false};
  // site density proportional to a bound on the residual integrand
  // |psi_CE - psi_b| + |psi_b - phi| on each segment (plus site_eps times the
  // flux bound, so that the density is positive wherever the flux is),
  // instead of to the flux itself
  bool site_res {false};
  double site_eps {0.05};
  // a site point of |weight| above split_w emits ceil(|w| / split_w)
  // independent outgoing draws of weight w / n each (0: one draw)
  double split_w {0.0};
  //! > 0: lanes whose site-weight bound C0 M / (p_E n_sites) exceeds site_wref
  //! get ceil(bound / site_wref) times n_sites sites (at most site_nmax times)
  double site_wref {0.0};
  int site_nmax {16};
  //! Multigroup lanes on the same rays (optional): total cross sections
  //! [mg_n_mat x mg_G] by material index and group. Each ray then also sweeps
  //! the frozen field's group emission of each tag at unit amplitude with these
  //! cross sections (flat source, isotropic) and tallies, over its scored
  //! part, int psi_g ds per (tag, region, group) and the realized track length
  //! per region. The field is not updated.
  const double* mg_st {nullptr};
  int mg_n_mat {0}, mg_G {0};
  //! the multigroup lanes ride on every mg_stride-th ray only
  int mg_stride {1};
  //! paired rays: dead + active + dead traced once, swept in both directions
  int pair {0};
};
struct LongRayPoints {
  vector<Position> r;
  vector<Direction> u;
  vector<double> E, w, w1, w2;
  vector<int> tag, term;   //!< term 1 (T1), 2 (T2), 3 (shared draw)
  vector<int> nuc, kind;   //!< nuclide and channel kind of the outgoing draw
  vector<int64_t> chunk;   //!< lane chunk of the site (-1 without lanes)
  vector<double> pb, rf;   //!< psi_b g_k and the control at the site (diagnostics)
  vector<int> lane;        //!< band lane of the site's energy
  vector<Direction> ui;    //!< incident (ray) direction at the site
  //! the lanes' own tallies: field CE production X = int nu Sigma_f psi_CE
  //! and net loss L = int (Sigma_t - scattering production) psi_CE of the
  //! field's uncollided flux at the call's amplitudes (unbiased, scored
  //! parts), and per (lane's band, region) the band-flux track integrals
  //! int psi_k ds (for a running control flux)
  double X {0.0}, L {0.0};
  vector<int32_t> tl_lane;
  vector<int64_t> tl_region;
  vector<double> tl_value, tl_pE;
  //! per (lane, region): CE production nu-Sigma_f psi_CE and the same CE
  //! production density times the lane's band flux, over the scored length
  vector<double> tl_fce, tl_fb, tl_fr;   // tl_fr: the flat control's production
  double sites_drawn {0.0};
  vector<double> tl_ck;   //!< C0 k / p(E) of each lane record (deterministic lane production)
  vector<double> tl_E, tl_m0, tl_m1, tl_pf;   //!< lane energy, MG track integrals of its group (tags s, f), CE production / k
  vector<int64_t> ray, region;
  //! per source tag at unit amplitude: CE production and net loss of the
  //! field's uncollided flux on the scored parts (X = a_s Xt[0] + a_f Xt[1])
  double Xt[2] {}, Lt[2] {};
  //! T1 diagnostics per tag: sum |w1 - w1_lin| with w1_lin the first-order
  //! (tangent-linear) part of psi_CE - psi_b in the within-band deviations
  //! of Sigma_t and of the source along the lane, and sum |w1_lin|
  double t1lin[4] {};
  //! multigroup lanes: [2 x R x G] int psi_g ds (unit amplitude per tag) and
  //! [R] realized scored track length
  vector<double> mg_I, mg_len;
  //! RESOLVE lanes of the QOI (patch 0099): [2 x R x NL] int psi_l ds per tag and,
  //! per tally-only record, the lanes' flux per unit energy at E (tags s, f)
  vector<double> ql_I, tl_ml0, tl_ml1;
  //! geometric control lanes: [NC x R] int psi_c ds on the scored parts
  vector<double> gc_I, gc_len;
  vector<double> lane_E, lane_M;   //!< per lane: energy and total site mass M
  double stats[16] {};     //!< [tag][term]: sum w, sum |w| (tags s, f; terms 1, 2)
  double dead_mean {0.0};
  void clear()
  {
    r.clear(); u.clear(); E.clear(); w.clear(); w1.clear(); w2.clear();
    tag.clear(); term.clear(); ray.clear(); region.clear();
    nuc.clear(); kind.clear(); chunk.clear(); pb.clear(); rf.clear(); lane.clear(); ui.clear();
    X = L = 0.0; Xt[0] = Xt[1] = Lt[0] = Lt[1] = 0.0; t1lin[0] = t1lin[1] = t1lin[2] = t1lin[3] = 0.0; mg_I.clear(); mg_len.clear(); lane_E.clear(); lane_M.clear(); tl_lane.clear(); tl_region.clear(); tl_value.clear(); tl_pE.clear(); tl_fce.clear(); tl_fb.clear(); tl_fr.clear(); tl_ck.clear(); sites_drawn = 0.0; tl_E.clear(); tl_m0.clear(); tl_m1.clear(); tl_pf.clear(); ql_I.clear(); tl_ml0.clear(); tl_ml1.clear(); gc_I.clear(); gc_len.clear();
    std::fill(std::begin(stats), std::end(stats), 0.0);
    dead_mean = 0.0;
  }
};
void long_ray_residual(const FrozenField& field, const LongRayOptions& o, LongRayPoints& out);

//! Common-outgoing-state diagnostic of the elastic (tag s) residual terms.
//! Outgoing states z = (x, E', Omega') are drawn with x uniform in the box,
//! E' from the proposal (e_edges, e_cdf) and Omega' isotropic. At each z and
//! for each M in Ms, M incident directions (stratified Fibonacci with a random
//! rotation, or iid) are traced backward from x on the unfolded line; for
//! every nuclide of the material at x the elastic image energy E* of
//! (E', Omega_m . Omega') fixes the CE lane and its band lane, both integrated
//! to the dead length (optical depth >= tau_dead). With q = 1/4pi and the
//! stationary-target kernel kappa = N sigma_el(E*) p(mu0)/2pi,
//!   T1(z) = (4pi/M) sum_m sum_A kappa (psi_CE - g_k psi_b)
//!   T2(z) = (4pi/M) sum_m sum_A kappa g_k (psi_b - phi_cv/4pi)
//! and, for each depth d, the remainder and add-back of the truncated control
//! psi~_d (exact band transport over the first d cm of the line, closed by
//! the control flux of the region where it stops):
//!   R_d(z) = (4pi/M) sum kappa g_k (psi_b - psi~_d),
//!   A_d(z) = (4pi/M) sum kappa g_k (psi~_d - phi_cv/4pi).
//! acc receives, per M (index i, stride 4 + 2 n_depth): mean over z of
//! |T1|/p, |T2|/p, |T1 + T2|/p, (T1 + T2)/p, then |R_d|/p and |A_d|/p.
//! With M = 1 the means equal the forward long rays' sum |w| of the terms.
struct BackQuadOptions {
  int64_t n_z {0};
  vector<int> Ms;
  vector<double> depths;
  double tau_dead {30.0}, dead_max {500.0};
  double a_s {1.0}, a_f {1.0};
  const double* phi_cv {nullptr}; //!< [R x NL] band flux per unit volume
  const double* e_edges {nullptr};
  const double* e_cdf {nullptr};
  int n_e {0};
  uint64_t seed {1};
  int slot {1};
  bool iid {false};
  //! fast path: one nuclide label per direction (probability proportional
  //! to its kernel), near-to-far accumulation traced on demand, and a joint
  //! Russian-roulette tail for the CE and band lanes at every rr_tau of band
  //! optical depth (survival rr_p, weight 1/rr_p); no depth controls
  bool fast {false};
  double rr_tau {4.0}, rr_p {0.5};
  //! seconds spent in the M loops (output)
  double* t_out {nullptr};
};
void backward_quadrature_diag(const FrozenField& field, const BackQuadOptions& o, vector<double>& acc);

//! Backward estimate of the scattering (tag s, elastic) residual at given
//! outgoing states z_i = (x_i, E'_i, Omega'_i):
//!   r_s(z) = sum_m w_m kappa (psi_CE - g_k phi_ref)              [M traced directions]
//!          + [K_el phi~](z)                                       [J untraced directions]
//!          - b_s Q_s(z)
//! with phi_ref = phi_cv(region of x, lane(E*)) / 4 pi the control (any band
//! flux per region; the band partner of T1, T2 cancels in the per-direction
//! sum). Traced lines: one nuclide label per direction (probability by
//! kappa), CE lane near to far on demand, Russian roulette every rr_tau of
//! band optical depth on the difference from the control. The add-back
//! K_el phi~ is estimated by J independent stratified directions with one
//! label each (no tracing). out[i*4 + 0..3] = r_s, sampled part, add-back,
//! - b_s Q_s.
struct BackResOptions {
  int M {16}, J {64};
  //! incident_nearpart: chord-exponential positions (fraction of the
  //! exponential part, < 0: off) and maximum chord length traced
  double chord_alpha {-1.0};
  double chord_max {50.0};
  double a_s {1.0}, a_f {1.0}, b_s {1.0};
  const double* phi_cv {nullptr}; //!< [R x NL] control band flux per unit volume
  double rr_tau {2.0}, rr_p {0.5}, dead_max {500.0};
  uint64_t seed {1};
  int slot {1};
  //! hybrid add-back mode (hyb_d > 0): out[1] is the common-state estimate of
  //! K(g_k psi~_d + dpsi_d - phi~) over M directions, the depth-d band sweep
  //! from the flat control plus (hyb_t1) its tangent-linear CE correction;
  //! no flat add-back and no field term (out[2] = out[3] = 0)
  double hyb_d {0.0};
  bool hyb_t1 {false};
  //! incident cosines from a density proportional (half) to the elastic
  //! kernel's total kappa(mu) on mu_is cosine bins, half uniform (0: the
  //! stratified uniform directions)
  int mu_is {0};
  //! the hybrid control is not applied (plain flat control) at sites of
  //! material hyb_skip_m with lane energy in [hyb_skip_lo, hyb_skip_hi)
  int32_t hyb_skip_m {-1};
  double hyb_skip_lo {0.0}, hyb_skip_hi {0.0};
};
void backward_residual_s(const FrozenField& field, const BackResOptions& o, int64_t n,
  const double* x, const double* u, const double* E, vector<double>& out);

//! Per-state options of the next backward_residual_s call with n states:
//! line counts (count[i] lines for state i, else o.M), rotation uniforms
//! of the stratified line set (rot[3 i .. 3 i + 2], else drawn), and the
//! per-state estimate of the line mean's variance (var_out[i]).
struct LineOptions {
  int64_t n {-1};
  const int* count {nullptr};
  const double* rot {nullptr};
  double* var_out {nullptr};
};
LineOptions& lineopt();
void stratified_directions_u(int J, double x1, double x2, double x3, vector<Direction>& out);

//! Incident-first near part of the hybrid control (forward-backward hybrid):
//! at n incident states (x, E, Omega) drawn by the caller from a density that
//! does not depend on Omega, one outgoing state z = (E', Omega') is drawn from
//! OpenMC's scattering law, and the near-part integrand
//!   A(x, E, Omega) = g_k psi~_d + dpsi_d - phi~/4pi   (depth hyb_d, as in
//! backward_residual_s's hybrid mode) is averaged over the M rotations of
//! Omega about Omega' (fixed mu0, so E and the kernel density are unchanged).
//! With reflect, also over the M rotations of the reflected direction
//! Omega_R = Omega - 2 mu0 Omega' at the elastic image energy E2 of E' at
//! -mu0 (same nuclide). Per state, out[14 i + ...]: 0 E', 1-3 Omega', 4
//! scattering production S(E), 5 A(Omega) alone, 6 mean A over the rotations,
//! 7 kappa(E, mu0), 8 kappa(E2, -mu0), 9 E2, 10 Sigma_el(E), 11 Sigma_el(E2),
//! 12 mean A over the reflected rotations, 13 1 if valid; with chord
//! positions (chord_alpha >= 0, x given as a uniform point of the region):
//! 14-16 the drawn incident position, 17 sum over the rotations of L p_t
//! (chord length times position density along it), 18 the same over the
//! reflected rotations at the lane of E2.
void incident_nearpart(const FrozenField& field, const BackResOptions& o, int64_t n,
  const double* x, const double* u, const double* E, int reflect, vector<double>& out);

//! T2 = K(psi_b - phi/4pi) on long rays that carry every band (or n_sample
//! bands per group, Horvitz-Thompson weighted), and the band-flux tally of
//! the same rays (local part in closed form, as band_sweep) for a running
//! control. Sites are drawn over (segment, band, position) in proportion to
//! a bound of the band production proxy times |psi_k - phi_k/4pi|, the
//! incident energy within the band from g_k (flat in lethargy), and the
//! outgoing state from OpenMC's routines at that energy and the ray's
//! direction: weight C Sigma_t(E) (psi_k - phi_k/4pi) / density. Unbiased for
//! any phi (phi_cv [R x NL] per unit volume).
struct BandT2Options {
  int64_t n_rays {1};
  int n_sites {64};        //!< sites per ray
  int n_sample {0};        //!< bands per group per ray (0: all)
  double tau_dead {30.0}, dead_max {500.0}, active {200.0};
  double a_s {1.0}, a_f {1.0}, k {1.0};
  uint64_t seed {1};
  int slot {1};
  const double* phi_cv {nullptr};
};
void band_ray_t2(const FrozenField& field, const BandT2Options& o, LongRayPoints& out,
  vector<double>& Phi, double& dead_out);
void band_pair_diag(bool on);
void transient_diag_reset();
const double* transient_diag_acc();
void band_transient_diag(const FrozenField& field, const BandT2Options& o, int mode, int n_dir);

//! T2 on all-band rays with (a) both orientations of each chord (dead zones
//! at both ends, one trace) scored at a common site and outgoing state:
//! elastic outcomes off a stationary target are weighted by the sum of the
//! two orientations' signed densities over the sum of their proposal
//! densities (image energies, labels nuclide and kinematic case), fission
//! outcomes by the two orientations at the drawn incident energy (label);
//! and (b) a control psi_h per fine subcell (region x pitch grid in x, y),
//! band and real spherical harmonics up to order h_order, subtracted at each
//! site in place of phi/4pi; the rays also tally the track moments of every
//! subcell (for a lagged control). The add-back K(psi_h - phi/4pi) is
//! sampled elsewhere.
struct BandT2POptions : BandT2Options {
  int pair {0};            //!< 0 forward only; 1 paired (MIS); 2 both orientations, unpaired
  int h_order {-1};        //!< spherical-harmonic order of the control (-1: flat phi/4pi)
  int h_tally {-1};        //!< order of the moment tally (-1: none)
  double h_pitch {0.0};
  int h_ngx {0}, h_ngy {0};
  int64_t h_ncell {0};
  const int64_t* h_map {nullptr}; //!< [R, ngx, ngy] -> subcell or -1
  int h_nclass {0};
  const int* h_class {nullptr};   //!< band class of every lane (-1: flat)
  //! [ncell, nclass, (h_order+1)^2]: the control is phi_k/4pi times
  //! sqrt(4 pi) sum_a b_a Y_a(Omega) (b_0 = 1, others 0: flat); the tally
  //! is [ncell, nclass, (h_tally+1)^2] of sum over the class's lanes of the
  //! track integrals of psi_k Y_a
  const double* h_coef {nullptr};
};
void band_ray_t2p(const FrozenField& field, const BandT2POptions& o, LongRayPoints& out,
  vector<double>& Hmom, double& dead_out);
const vector<double>& band_pair_result();

} // namespace rmc
} // namespace openmc
#endif
