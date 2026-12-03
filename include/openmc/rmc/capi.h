//! \file capi.h
//! \brief C API for residual Monte Carlo (RMC), called from Python through
//! openmc.lib.rmc.
//!
//! Every function returns 0 on success or a negative OpenMC error code, with
//! the message available from openmc_get_err_msg(). Only C types cross this
//! boundary.

#ifndef OPENMC_RMC_CAPI_H
#define OPENMC_RMC_CAPI_H

#include <cstdint>

extern "C" {

//! Load the frozen field. Requires an initialized CE model (openmc_init).
//! An empty volume_file loads it unnormalized, for computing volumes.
int openmc_rmc_field_load(
  const char* field_file, const char* lift_file, const char* volume_file);

//! Release the loaded field.
int openmc_rmc_field_free();

//! Number of regions in the loaded field.
int openmc_rmc_field_n_regions(int64_t* n);

//! Locate n points; region[i] = -1 where the field is zero.
//! \param xyz  [n][3] global coordinates
int openmc_rmc_field_locate(int64_t n, const double* xyz, int64_t* region);

//! Evaluate Q_t for n (region, energy) pairs; tag 0 = s, 1 = f.
int openmc_rmc_field_evaluate(
  int64_t n, const int64_t* region, const double* E, int tag, double* out);

//! Field mass <1, Q_t>; tag 0 = s, 1 = f.
int openmc_rmc_field_mass(int tag, double* mass);

//! Region volumes [cm^3] by locating uniform points. Regions on a
//! source-region mesh are sampled with n_per_voxel points in every voxel of
//! their mesh; regions without a mesh (or outside it) with n_box points in the
//! ray source box (n_box may be 0 if there are none). volume and count (hits)
//! have openmc_rmc_field_n_regions() entries.
int openmc_rmc_field_region_volumes(int64_t n_per_voxel, int64_t n_box,
  uint64_t seed, double* volume, int64_t* count);

//! Run OpenMC's random ray solver (a full power iteration with the
//! <random_ray> settings) inside this continuous-energy process, with the
//! multigroup tables of the field file named in <rmc>. Requires an
//! initialized continuous-energy model with an <rmc> element and a
//! <random_ray> element, and no simulation in progress. Defined in
//! src/rmc/random_ray_capi.cpp.
int openmc_rmc_run_random_ray();

//! Random ray one batch at a time in a CE process
//! (src/rmc/random_ray_capi.cpp). The same requirements as
//! openmc_rmc_run_random_ray(), forward eigenvalue only. Random ray stays the
//! solver type until openmc_rmc_sweep_finalize().
int openmc_rmc_sweep_init();
//! Run n batches of the power iteration, exactly as the whole solve does.
int openmc_rmc_sweep_iterate(int n);
//! Record active segments in the given source regions (by index) in later
//! batches; n = 0 stops recording, n < 0 records every existing region.
int openmc_rmc_sweep_set_recording(int64_t n, const int64_t* regions);
//! Number of segments recorded in the last batch.
int openmc_rmc_sweep_n_records(int64_t* n);
//! The last batch's records, ordered by ray and position along it:
//! region [n], u [n][3], length [n] (cm), psi_bar [n][G] (4 pi psi, groups
//! in descending energy as random ray stores them).
int openmc_rmc_sweep_records(
  int64_t* region, double* u, double* length, double* psi_bar);
//! Number of source regions and groups.
int openmc_rmc_sweep_n_regions(int64_t* n, int* n_groups);
//! Per region: key, the volume [cm^3] the solver used, and the latest scalar
//! flux iterate [R][G] (descending energy); and the latest k.
int openmc_rmc_sweep_regions(int32_t* cell_id, int32_t* instance,
  int32_t* mesh_id, int64_t* mesh_bin, double* volume, double* phi, double* k);
//! End the solve: finalize the simulation and restore the solver type.
int openmc_rmc_sweep_finalize();

//! Trace one backward path with rmc::CharacteristicTracer on the loaded
//! field (src/rmc/tracer_capi.cpp). Output arrays hold max_segments entries;
//! n receives the number used. material is an index into model::materials.
int openmc_rmc_trace(const double* r, const double* u, int max_segments, int* n,
  double* length, int32_t* material, int64_t* region, int* ends_in_vacuum);

//! Production evaluators and OpenMC's samplers on a scratch particle
//! (src/rmc/production_capi.cpp). i_nuclide indexes data::nuclides.
//! Fission (first fission reaction): outgoing-energy density and CDF.
int openmc_rmc_fission_density(int i_nuclide, double E_in, int64_t n,
  const double* E_out, double* density, double* cdf);
//! n outgoing energies from sample_fission_neutron().
int openmc_rmc_sample_fission_energy(
  int i_nuclide, double E_in, int64_t n, uint64_t seed, double* E_out);
//! Stationary-target elastic: incident energy and density for each
//! outgoing (E, mu0) (rmc::elastic_stationary).
int openmc_rmc_elastic_image(int i_nuclide, double kT, int64_t n,
  const double* E, const double* mu0, double* E_in, double* density);
//! Outgoing (E, mu0) from elastic_scatter() for each incident energy.
int openmc_rmc_sample_elastic(int i_nuclide, double kT, int64_t n,
  const double* E_in, uint64_t seed, double* E_out, double* mu0);
//! A ContinuousTabular law from group "law" of an HDF5 file (for tests):
//! density and CDF at n outgoing energies, and n_samples samples.
int openmc_rmc_tabular_law(const char* path, double E_in, int64_t n,
  const double* E_out, double* density, double* cdf, int64_t n_samples,
  uint64_t seed, double* samples);

//! Backward characteristic and cross-section probe (src/rmc/backward_capi.cpp)
//! Macroscopic total cross section [1/cm] of a material at n energies.
int openmc_rmc_xs_total(int32_t material_id, int64_t n, const double* E,
  double sqrtkT, double density_mult, double* sigma_t);
//! CE angular flux at r for incident direction -u at n_E energies, due to
//! the loaded field a_s Q_s + a_f Q_f, with tail 0 (vacuum), 1 (roulette with
//! the given cutoff), or 2 (fixed length). Fails if the path reaches
//! max_segments without ending.
int openmc_rmc_backward_psi(const double* r, const double* u, int n_E,
  const double* E, double a_s, double a_f, int tail, double cutoff,
  double length, int64_t max_segments, uint64_t seed, double* psi,
  int64_t* n_segments);

//! Residual samples (src/rmc/residual_capi.cpp)
//! Total, elastic, and nu-fission macroscopic cross sections of a material.
int openmc_rmc_xs(int32_t material_id, int64_t n, const double* E,
  double sqrtkT, double density_mult, double* total, double* elastic,
  double* nu_fission);

//! Configuration of the residual sampler (rmc::ResidualOptions); enums as
//! integers in their declaration order
typedef struct {
  int directions;   //!< 0 isotropic, 1 sweep
  int n_directions; //!< J
  int control;      //!< 0/1
  int n_control_directions;
  int control_energy; //!< 0 exact, 1 same_energy
  int sampler_route;  //!< 0/1
  int tail;           //!< 0 vacuum, 1 roulette, 2 fixed_length
  double cutoff;
  double length;
  int64_t max_segments;
  int voxel_mode; //!< 0 box, 1 volume, 2 fissionable, 3 tabulated
  const double* voxel_weights;
  int64_t n_voxel_weights;
  int weights_per_volume;
  double beta;
  double E_min;
  double E_max;
  int incident_mode; //!< 0 log_uniform, 1 flux
  double beta_in;
  double Ein_min;
  double Ein_max;
  // Sampler route (rmc::SamplerOptions)
  int all_sampler;     //!< 0/1: every channel on the sampler route
  int n_energies;      //!< K incident energies per direction
  int common_numbers;  //!< 0/1: the K draws share a random number stream
  int sampler_control; //!< 0 none, 1 region (flux-difference)
  int region_samples;  //!< M_II forward samples of the region term
  int net;             //!< 0/1: one outgoing state carries the net (biased)
  // Tabulated outgoing-energy proposal (rmc::OutgoingOptions::table)
  const double* E_table_edges;
  int64_t n_E_table_edges;
  const double* E_table; //!< [n_regions * (n_E_table_edges - 1)]
  int64_t n_E_table;
  // Forward-cone directions (rmc::ResidualOptions::cone_*)
  double cone_fraction;
  double cone_kappa;
  double cone_E0;
  double cone_E1;
  // Skin destinations (rmc::VoxelOptions::skin_*)
  double skin_fraction;
  double skin_x;
  double skin_y;
  double skin_radius;
  double skin_dmin;
  // Diagnostics: fixed destinations and outgoing states (n_fixed of them)
  const double* fixed_r;
  const double* fixed_E;
  const double* fixed_u;
  int64_t n_fixed;
  // Learned cosine directions (rmc::ResidualOptions::mu_*)
  double mu_fraction;
  const double* mu_E_edges;
  int64_t n_mu_E_edges;
  int mu_n_bins;
  const double* mu_table;
  int64_t n_mu_table;
  // Isotropic-flux control (rmc::ResidualOptions::flux_control)
  int flux_control;
  int flux_quadrature;
  double flux_control_Emin;
  double flux_control_local_Emax;
  int n_outgoing; //!< outgoing states per destination (tag s)
  double image_roulette; //!< rmc::ResidualOptions::image_roulette
  // Tabulated incident-energy proposal (rmc::IncidentOptions::table)
  const double* Ein_table_edges;
  int64_t n_Ein_table_edges;
  const double* Ein_table; //!< [n_materials * (n_Ein_table_edges - 1)]
  int64_t n_Ein_table;
} openmc_rmc_residual_config;

//! Draw the records of n samples of tag (0 = s, 1 = f) with the loaded
//! field; they are kept until the next call. n_records counts density-branch
//! and sampler-route records.
int openmc_rmc_residual_sample(const openmc_rmc_residual_config* cfg, int tag,
  int64_t n, uint64_t seed, int keep_directions, int64_t* n_records);
//! Copy the kept records: r, u [n][3]; E, density, tag, sampler, kind (0
//! density branch, 1 sampler route on a path, 2 region term), channel
//! (rmc::ChannelKind, -1 for density records) [n]; terms [8][n] (C_s, C_f,
//! M_s, M_f, R_s, R_f, U, Z).
int openmc_rmc_residual_records(double* r, double* u, double* E,
  double* density, int* tag, int* sampler, int* kind, int* channel,
  double* terms);
//! Per-direction CE and MG estimates of the last call (keep_directions)
int openmc_rmc_residual_directions(int64_t* n, double* ce, double* mg);
//! Weights for scalars [a_s, a_f, b_s, b_f, k, c, lambda], N samples per tag;
//! terms [8][n] as openmc_rmc_residual_records
int openmc_rmc_residual_weights(int64_t n, const int* tag, const int* sampler,
  const double* terms, const double* density, int64_t N, const double* scalars,
  double* w);

//! Channel registry (src/rmc/channels_capi.cpp)
//! Production nu_bar Sigma [1/cm] at each energy, summed by channel kind
//! (by_kind [n][4]: elastic, thermal elastic, inelastic, fission) and by tag
//! and route (by_route [n][4]: s evaluator, s sampler, f evaluator, f sampler).
int openmc_rmc_channel_production(int32_t material_id, int64_t n,
  const double* E, double sqrtkT, double density_mult, double* by_kind,
  double* by_route);
//! n draws of the tag-s sampler route at incident (E_in, u_in): the sampler
//! production, the outgoing state, and the chosen channel kind.
int openmc_rmc_sample_sampler_route(int32_t material_id, double E_in,
  const double* u_in, double sqrtkT, double density_mult, int64_t n,
  uint64_t seed, double* production, double* E, double* u, int* kind);

//! Groups, emission, and shapes of the loaded field, and the multigroup
//! control (src/rmc/mg_control_capi.cpp)
int openmc_rmc_field_groups(int* n_groups, double* edges);
int openmc_rmc_field_emission(int64_t region, int tag, double* Q);
int openmc_rmc_field_shape(
  int64_t n, const int64_t* region, const double* E, int which, double* h);
//! MG production q^MG of tag at the outgoing energies E, from the MG angular
//! fluxes due to Q_s (q_s) and Q_f (q_f) on one MG-only backward path for
//! incident direction u_in at r; mg_s, mg_f [G] are those fluxes.
int openmc_rmc_mg_control(const double* r, const double* u_in, int64_t n_E,
  const double* E, int tag, int tail, double cutoff, double length,
  int64_t max_segments, uint64_t seed, double* q_s, double* q_f, double* mg_s,
  double* mg_f);

//! One random ray transport sweep from Q_s and one from Q_f of the loaded
//! field, with the rays of the given batch, recording every segment
//! (src/rmc/random_ray_capi.cpp). The records replace those of an earlier
//! call and serve sweep directions in openmc_rmc_residual_sample. The
//! solve's own flux iterate is unchanged; its volume accumulators are not.
int openmc_rmc_sweep_field(int64_t batch, int64_t* n_records);
//! The field sweep's segments in one field region (u [n][3], length [n],
//! psi_s, psi_f [n][G] ascending, per unit solid angle), and rho. With u
//! null, only n and rho are set.
int openmc_rmc_sweep_field_region(int64_t region, double* rho, int64_t* n,
  double* u, double* length, double* psi_s, double* psi_f);

//! Signed banks by handle, and forward flights (src/rmc/bank_capi.cpp).
//! Arrays: r, u [n][3]; E, w, tag [n] (tag 0 = s, 1 = f).
int openmc_rmc_bank_create(int64_t n, const double* r, const double* u,
  const double* E, const double* w, const int* tag, int32_t* handle);
int openmc_rmc_bank_size(int32_t handle, int64_t* n);
int openmc_rmc_bank_get(
  int32_t handle, double* r, double* u, double* E, double* w, int* tag);
int openmc_rmc_bank_free(int32_t handle);
//! n flights from bank in, children appended to bank out. With materials
//! and energy edges, flux [n_materials][n_edges - 1] receives the flights'
//! signed track length. stats [6]: flights, leaked, captured, scattered,
//! fissions, W_abs.
int openmc_rmc_propagate(int32_t in, int64_t n, double k, uint64_t seed,
  int32_t out, int n_materials, const int32_t* material_ids, int n_edges,
  const double* E_edges, double* flux, double* stats);

//! Correction tallies and exact cancellation (src/rmc/correction_capi.cpp)
//! The field's CE fission and nu-fission rates by region and source tag
//! ([R][2], y = s, f; a = 1, no 1/k) from n_points backward traces with n_E
//! energies each, and per-point sums of squares of the fission scores.
//! With use_mg, also the MG nu-fission rate of the MG flux on the same
//! paths ([R][2]) and the sum of squares of the per-point CE - MG
//! difference.
int openmc_rmc_field_tally(int64_t n_points, int n_E, int tail, double cutoff,
  uint64_t seed, double* fission, double* nu_fission, double* fission_sq,
  int use_mg, double* nu_fission_mg, double* diff_sq);
//! Fission emission density chi(E_out | E_in) [1/eV] of a nuclide (index
//! into data::nuclides) in a material that contains it.
int openmc_rmc_fission_chi(int32_t material_id, int i_nuclide, double E_in,
  int64_t n, const double* E_out, double* chi);
//! Near point kernel of an isotropic parent's next collision (correction.h)
int openmc_rmc_near_kernel(int64_t n, const double* x, const double* xp,
  const double* E, double d_max, double* out);
//! CE nu-fission production of the field's first-flight flux per source
//! tag (X[2]) and the variance of each estimate (var[2]), from n_points
//! backward points drawn from the field's lifted MG fission rate.
int openmc_rmc_field_production(int64_t n_points, int n_E, int tail,
  double cutoff, uint64_t seed, double* X, double* var,
  int score, double du, double sigma_e, int classes);
int openmc_rmc_forward_points(int tag, int part, int64_t n, const double* a,
  double k, double lambda, uint64_t seed, int64_t* n_out, double* diagnostics);
//! Source-group weights of forward_points (n = 0: none)
int openmc_rmc_forward_set_group_weights(int n, const double* u);
int openmc_rmc_forward_set_energy_importance(double beta, int tags);
int openmc_rmc_ock_sums(int64_t n_cand, const double* y, const double* E2,
  const double* u2, const int32_t* nuc_c, const int64_t* region_c,
  const int64_t* offset, const int64_t* member, int64_t n_par,
  const double* par_r, const double* par_w, const double* par_Elo,
  const double* par_Ehi, const int32_t* par_table, const int64_t* par_region,
  const int32_t* par_imu, const int32_t* par_iph, int32_t n_mu, int32_t n_phi,
  const double* dens, double d_max, double E_min, const double* par_Ef,
  const int32_t* par_nucf, int64_t n_grid, const double* grid, double* num,
  double* den);
int openmc_rmc_two_collision_sums_g(int64_t n_cand, const double* y,
  const double* E2, const double* u2, const int32_t* nuc1, const int32_t* nuc2,
  const int64_t* region_c, const int64_t* offset, const int64_t* member,
  int64_t n_rec, const double* rec_r, const double* rec_u, const double* rec_E,
  const double* rec_w, double s_max, double d_max, double E_min, double* num,
  double* den);
int openmc_rmc_forward_points_src(double* x0, int64_t* r0, int32_t* y, double* factor, double* dist);
int openmc_rmc_point_ray_sums(int64_t n_cand, const double* x, const double* E,
  const double* u, const int64_t* offset, const int64_t* member, int64_t n_rec,
  const double* rec_x0, const int64_t* rec_r0, const int32_t* rec_y,
  const int32_t* rec_g, const double* rec_factor, double d_max, double* num,
  double* den);
int openmc_rmc_two_collision_sums(int64_t n_cand, const double* y,
  const double* E2, const double* u2, const int64_t* offset,
  const int64_t* member, int64_t n_rec, const double* rec_r,
  const double* rec_u, const double* rec_E, const double* rec_w, int nuc,
  int32_t mat_c, double s_max, double d_max, double E_min, double* num,
  double* den);
//! A preliminary RESOLVE library for forward_points part 5 (see forward.h)
int openmc_rmc_resolve_select(int slot);
//! Band first-flight sweep: call with phi null to run (n_out = bands per
//! region), then with arrays [regions * n_out] and [groups + 1] to read.
int openmc_rmc_band_sweep(int slot, int64_t n_rays, double dead, double active,
  uint64_t seed, int n_sample, int tags, int64_t* n_out, double* phi, int32_t* offset);
//! External band source for band_sweep with tags 0: [regions * bands]
int openmc_rmc_band_set_source(int64_t n, const double* q);
//! band of every bin, band lethargy widths, and a per-bin weight (the draw of
//! an incident energy in a band is by lethargy width times weight)
int openmc_rmc_resolve_set_bands(int m, int g, const int32_t* band, const double* mass,
  const double* weight);
int openmc_rmc_resolve_clear(int n_mat, int n_groups);
int openmc_rmc_resolve_set_block(int m, int g, int n, int L, const double* edges,
  const double* U, const double* D);
int openmc_rmc_resolve_set_cross(int from, int to, int g, int L_to, int L_from,
  const double* R);
int openmc_rmc_resolve_set_source(int64_t region, int tag, int g, int L, const double* c);
//! Channel sums of the last forward_points call (see ForwardPoints)
int openmc_rmc_forward_channels(int64_t* n, int64_t* keys, double* sums);
int openmc_rmc_forward_points_get(double* r, double* u, double* E,
  int64_t* region, int32_t* material, double* w_ce, double* w_mg, int32_t* g_in);
int openmc_rmc_forward_residual_bins(int64_t n_rays, int n_E, int n_out,
  double cutoff, uint64_t seed, const int32_t* zone, int n_zone, int n_mu,
  int n_phi, const int32_t* fine2e, int n_ebin, const double* frac,
  int mg_only, double* diff, double* low, int n_out_f);
int openmc_rmc_field_first_flight_rates(int64_t n_rays, int n_E, double cutoff,
  uint64_t seed, double du, double sigma_e, double* rate, double* var,
  int control, double* mg_rate, double* diff_var, const double* eta,
  double eta_f, int n_out, double* worth);
//! Flights as openmc_rmc_propagate, optionally recording each child's
//! parent, path length, and nuclide (read with openmc_rmc_flight_children)
//! and a collision estimate of the fission and nu-fission rates by field
//! region ([R] each). With history nonzero a flight continues through its
//! scatterings and only fission children are banked. stats[7]: flights,
//! leaked, captured, scattered, fissions, W_abs of the parents, collisions.
int openmc_rmc_propagate_aux(int32_t in, int64_t n, double k, uint64_t seed,
  int32_t out, int children, int region_tally, int history,
  int64_t* n_children, double* region_fission, double* region_nu_fission,
  double* stats);
int openmc_rmc_flight_children(int64_t* parent, double* path, int* nuclide);
//! Incident energy, direction [3 each], and reaction MT of each child's
//! collision of the last openmc_rmc_propagate_aux call with children
int openmc_rmc_flight_children_incident(double* E_in, double* u_in, int* mt);
//! Grouped cancellation at fission births: for candidate c (site x, fissioning
//! nuclide, emitted energy E_f) and its group of emission records
//! member[offset[c] .. offset[c+1]), W = sum J_j / sum m_j q_j over reflected
//! paths shorter than d_max (rmc::grouped_fission_weight). ok[c] = 0 where
//! the denominator vanished.
int openmc_rmc_grouped_fission_weights(int64_t n_cand, const double* x,
  const int* nuclide, const double* E_f, const int64_t* offset,
  const int64_t* member, int64_t n_rec, const double* rec_r,
  const int* rec_kind, const double* rec_E, const double* rec_u,
  const int* rec_nuclide, const double* rec_w, const double* rec_m,
  double d_max, double k, double* W, int* ok);
//! Incident energy and nuclide of the sampled particles of the last
//! openmc_rmc_residual_sample call (0 and -1 on density records)
int openmc_rmc_residual_records_aux(double* E_in, int* nuclide);
//! Scattering cosine Omega' . Omega of every kept direction of the last
//! residual sample with keep_directions (same order as the CE estimates)
int openmc_rmc_residual_direction_mu(int64_t* n, double* mu);
}

#endif // OPENMC_RMC_CAPI_H
