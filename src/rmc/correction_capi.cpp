#include <utility>
#include <array>
#include <cstdio>
//! \file correction_capi.cpp
//! \brief C API for the correction tallies and exact cancellation kernels,
//! and flights with per-child and per-region outputs.

#include <algorithm>

#include "openmc/capi.h"
#include "openmc/error.h"
#include "openmc/material.h"
#include "openmc/nuclide.h"
#include "openmc/rmc/responses.h"
#include "openmc/rmc/prof.h"
#include "openmc/rmc/capi.h"
#include "openmc/rmc/forward.h"
#include "openmc/rmc/correction.h"
#include "openmc/rmc/mg_control.h"
#include "openmc/rmc/flight.h"
#include "openmc/rmc/cone.h"
#include "openmc/rmc/tracer.h"
#include "openmc/rmc/residual.h"
#include "openmc/rmc/tracer.h"

using namespace openmc;

namespace {


rmc::FlightAux last_aux;

int prepare()
{
  if (!rmc::loaded_field) {
    set_errmsg("No RMC field is loaded.");
    return OPENMC_E_ALLOCATE;
  }
  double dummy, E1 = 1.0;
  return openmc_rmc_xs_total(model::materials[0]->id(), 1, &E1, 0.16, 1.0, &dummy);
}

} // namespace

extern "C" int openmc_rmc_field_tally_box(int on, const double* lo, const double* hi)
{
  openmc::rmc::set_field_tally_box(on ? lo : nullptr, on ? hi : nullptr);
  return 0;
}

extern "C" int openmc_rmc_field_tally_capture(int on)
{
  openmc::rmc::set_field_tally_capture(on);
  return 0;
}

extern "C" int openmc_rmc_field_tally(int64_t n_points, int n_E, int tail,
  double cutoff, uint64_t seed, double* fission, double* nu_fission,
  double* fission_sq, int use_mg, double* nu_fission_mg, double* diff_sq)
{
  if (int err = prepare())
    return err;
  rmc::TailOptions opt;
  opt.mode = static_cast<rmc::Tail>(tail);
  opt.cutoff = cutoff;
  rmc::FieldTallyResult res;
  const rmc::MGTables* tables = use_mg ? &rmc::loaded_mg_tables() : nullptr;
  rmc::field_reaction_tally(
    *rmc::loaded_field, n_points, n_E, opt, seed, res, tables);
  std::copy(res.fission.begin(), res.fission.end(), fission);
  std::copy(res.nu_fission_mg.begin(), res.nu_fission_mg.end(), nu_fission_mg);
  std::copy(res.diff_sq.begin(), res.diff_sq.end(), diff_sq);
  std::copy(res.nu_fission.begin(), res.nu_fission.end(), nu_fission);
  std::copy(res.fission_sq.begin(), res.fission_sq.end(), fission_sq);
  return 0;
}

namespace {
openmc::rmc::ForwardPoints last_forward;
}

extern "C" int openmc_rmc_field_production(int64_t n_points, int n_E,
  int tail, double cutoff, uint64_t seed, double* X, double* var, int score,
  double du, double sigma_e, int classes)
{
  if (int err = prepare())
    return err;
  rmc::TailOptions opt;
  opt.mode = static_cast<rmc::Tail>(tail);
  opt.cutoff = cutoff;
  rmc::field_fission_production(*rmc::loaded_field, rmc::loaded_mg_tables(),
    n_points, n_E, opt, seed, X, var, score, du, sigma_e, classes);
  return 0;
}

extern "C" int openmc_rmc_field_first_flight_rates(int64_t n_rays, int n_E,
  double cutoff, uint64_t seed, double du, double sigma_e, double* rate,
  double* var, int control, double* mg_rate, double* diff_var,
  const double* eta, double eta_f, int n_out, double* worth)
{
  if (int err = prepare())
    return err;
  if (n_E < 1 || n_E > 64) {
    set_errmsg("n_E must be between 1 and 64.");
    return OPENMC_E_INVALID_ARGUMENT;
  }
  rmc::TailOptions opt;
  opt.cutoff = cutoff;
  rmc::field_first_flight_rates(*rmc::loaded_field, n_rays, n_E, opt, seed, du,
    sigma_e, rate, var, control ? &rmc::loaded_mg_tables() : nullptr, mg_rate,
    diff_var, eta, eta_f, n_out, worth);
  return 0;
}

extern "C" int openmc_rmc_forward_residual_bins(int64_t n_rays, int n_E,
  int n_out, double cutoff, uint64_t seed, const int32_t* zone, int n_zone,
  int n_mu, int n_phi, const int32_t* fine2e, int n_ebin, const double* frac,
  int mg_only, double* diff, double* low, int n_out_f)
{
  if (int err = prepare())
    return err;
  rmc::ForwardBins fb;
  fb.zone = zone;
  fb.n_zone = n_zone;
  fb.n_mu = n_mu;
  fb.n_phi = n_phi;
  fb.fine2e = fine2e;
  fb.n_ebin = n_ebin;
  fb.frac = frac;
  rmc::forward_residual_bins(*rmc::loaded_field, rmc::loaded_mg_tables(), n_rays,
    n_E, n_out, cutoff, seed, fb, mg_only != 0, diff, low, n_out_f);
  return 0;
}

extern "C" int openmc_rmc_forward_points(int tag, int part, int64_t n,
  const double* a, double k, double lambda, uint64_t seed, int64_t* n_out,
  double* diagnostics)
{
  if (int err = prepare())
    return err;
  try {
    rmc::forward_points(*rmc::loaded_field, rmc::loaded_mg_tables(),
      static_cast<rmc::Tag>(tag), part, n, a, k, lambda, seed, last_forward,
      diagnostics);
  } catch (const std::exception& e) {
    set_errmsg(e.what());
    return OPENMC_E_UNASSIGNED;
  }
  *n_out = static_cast<int64_t>(last_forward.E.size());
  return 0;
}

extern "C" int openmc_rmc_forward_points_src(double* x0, int64_t* r0, int32_t* y,
  double* factor, double* dist)
{
  const auto& f = last_forward;
  for (size_t i = 0; i < f.src.size(); ++i) {
    x0[3 * i] = f.src[i].x;
    x0[3 * i + 1] = f.src[i].y;
    x0[3 * i + 2] = f.src[i].z;
    r0[i] = f.src_region[i];
    y[i] = f.src_tag[i];
    factor[i] = f.factor[i];
    dist[i] = f.dist[i];
  }
  return 0;
}

extern "C" int openmc_rmc_point_ray_sums(int64_t n_cand, const double* x,
  const double* E, const double* u, const int64_t* offset, const int64_t* member,
  int64_t n_rec, const double* rec_x0, const int64_t* rec_r0, const int32_t* rec_y,
  const int32_t* rec_g, const double* rec_factor, double d_max, double* num,
  double* den)
{
  if (int err = prepare())
    return err;
  try {
    for (int64_t c = 0; c < n_cand; ++c) {
      double sn = 0.0, sd = 0.0;
      Position xc {x[3 * c], x[3 * c + 1], x[3 * c + 2]};
      Direction uc {u[3 * c], u[3 * c + 1], u[3 * c + 2]};
      for (int64_t q = offset[c]; q < offset[c + 1]; ++q) {
        int64_t j = member[q];
        if (j < 0 || j >= n_rec)
          return OPENMC_E_INVALID_ARGUMENT;
        rmc::PointRay pr {{rec_x0[3 * j], rec_x0[3 * j + 1], rec_x0[3 * j + 2]}, rec_r0[j],
          rec_y[j], rec_g[j], rec_factor[j]};
        double T, Q;
        rmc::point_ray_density(*rmc::loaded_field, rmc::loaded_mg_tables(), pr, xc, E[c], uc,
          d_max, T, Q);
        sn += rec_factor[j] * T;
        sd += Q;
      }
      num[c] = sn;
      den[c] = sd;
    }
  } catch (const std::exception& e) {
    set_errmsg(e.what());
    return OPENMC_E_UNASSIGNED;
  }
  return 0;
}

extern "C" int openmc_rmc_forward_set_group_weights(int n, const double* u)
{
  rmc::forward_group_weights().assign(u, u + n);
  return 0;
}

extern "C" int openmc_rmc_forward_set_energy_importance(double beta, int tags)
{
  rmc::forward_energy_importance().beta = beta;
  rmc::forward_energy_importance().tags = tags;
  return 0;
}

extern "C" int openmc_rmc_resolve_set_adjoint(int n_adj, int64_t n, const double* q)
{
  rmc::resolve_adjoint_n() = n_adj;
  if (n_adj > 0)
    rmc::resolve_adjoint_source().assign(q, q + n);
  else
    rmc::resolve_adjoint_source().clear();
  return 0;
}

extern "C" int openmc_rmc_resolve_get_adjoint(double* out)
{
  const auto& v = rmc::resolve_adjoint_flux();
  std::copy(v.begin(), v.end(), out);
  return 0;
}

extern "C" int openmc_rmc_resolve_sweep(int slot, int64_t n_rays, double dead,
  double active, uint64_t seed, int64_t* n_out, double* phi, int32_t* offset)
{
  if (int err = prepare())
    return err;
  static vector<double> Phi;
  static vector<int> off;
  if (!phi) {
    try {
      rmc::resolve_sweep(*rmc::loaded_field, slot, n_rays, dead, active, seed, Phi, off);
    } catch (const std::exception& e) {
      set_errmsg(e.what());
      return OPENMC_E_UNASSIGNED;
    }
    *n_out = static_cast<int64_t>(off.empty() ? 0 : off.back());
    return 0;
  }
  std::copy(Phi.begin(), Phi.end(), phi);
  std::copy(off.begin(), off.end(), offset);
  return 0;
}

extern "C" int openmc_rmc_set_hybrid_ce(int on)
{
  rmc::hyb_ce_mode() = on != 0;
  return 0;
}

extern "C" int openmc_rmc_fast_pin_setup(double x0, double x1, double y0, double y1,
  double z0, double z1, double cx, double cy, double R, int nx, int ny)
{
  if (!rmc::loaded_field) {
    set_errmsg("No field loaded.");
    return OPENMC_E_ALLOCATE;
  }
  rmc::fast_pin_setup(*rmc::loaded_field, x0, x1, y0, y1, z0, z1, cx, cy, R, nx, ny);
  return 0;
}

//! A lattice of mx x my pins of radius R in the box, every pin's cylinder at its centre; nx, ny mesh cells over the box
extern "C" int openmc_rmc_fast_lattice_setup(double x0, double x1, double y0, double y1,
  double z0, double z1, double R, int nx, int ny, int mx, int my)
{
  if (!rmc::loaded_field) {
    set_errmsg("No field loaded.");
    return OPENMC_E_ALLOCATE;
  }
  rmc::fast_pin_setup(*rmc::loaded_field, x0, x1, y0, y1, z0, z1, x0 + 0.5 * (x1 - x0) / mx, y0 + 0.5 * (y1 - y0) / my,
    R, nx, ny, mx, my);
  return 0;
}

extern "C" int openmc_rmc_fast_pin_set(int on)
{
  rmc::fast_pin().on = on != 0 && !rmc::fast_pin().region.empty();
  return 0;
}

extern "C" int openmc_rmc_fast_pin_check(int n, double L, uint64_t seed, double* out)
{
  if (!rmc::loaded_field || rmc::fast_pin().region.empty()) {
    set_errmsg("Fast path not set up.");
    return OPENMC_E_ALLOCATE;
  }
  rmc::fast_pin_check(*rmc::loaded_field, n, L, seed, out);
  return 0;
}

extern "C" int openmc_rmc_long_ray_set_lhs(int mask)
{
  rmc::lr_lhs() = mask;
  return 0;
}

extern "C" int openmc_rmc_set_hybrid_all_images(int on)
{
  rmc::hyb_all_images() = on != 0;
  return 0;
}

extern "C" int openmc_rmc_band_set_source(int64_t n, const double* q)
{
  rmc::band_external_source().assign(q, q + n);
  return 0;
}

extern "C" int openmc_rmc_band_sweep(int slot, int64_t n_rays, double dead,
  double active, uint64_t seed, int n_sample, int tags, int64_t* n_out, double* phi,
  int32_t* offset)
{
  if (int err = prepare())
    return err;
  static vector<double> Phi;
  static vector<int> off;
  if (!phi) {
    try {
      rmc::band_sweep(*rmc::loaded_field, slot, n_rays, dead, active, seed, Phi, off, n_sample, tags);
    } catch (const std::exception& e) {
      set_errmsg(e.what());
      return OPENMC_E_UNASSIGNED;
    }
    *n_out = static_cast<int64_t>(off.empty() ? 0 : off.back());
    return 0;
  }
  std::copy(Phi.begin(), Phi.end(), phi);
  std::copy(off.begin(), off.end(), offset);
  return 0;
}

extern "C" int openmc_rmc_resolve_select(int slot)
{
  if (slot < 0 || slot > 3)
    return OPENMC_E_INVALID_ARGUMENT;
  rmc::resolve_select(slot);
  return 0;
}

extern "C" int openmc_rmc_resolve_set_bands(int m, int g, const int32_t* band,
  const double* mass, const double* weight)
{
  auto& lib = rmc::resolve_library();
  if (m < 0 || m >= lib.n_mat || g < 0 || g >= lib.n_groups)
    return OPENMC_E_INVALID_ARGUMENT;
  auto& b = lib.block[static_cast<size_t>(m) * lib.n_groups + g];
  b.band.assign(band, band + b.n);
  b.band_mass.assign(mass, mass + b.L);
  b.band_bins.assign(b.L, {});
  b.band_cdf.assign(b.L, {});
  for (int j = 0; j < b.n; ++j) {
    int k = b.band[j];
    double w = std::log(b.edges[j + 1] / b.edges[j]) * (weight ? weight[j] : 1.0);
    b.band_bins[k].push_back(j);
    b.band_cdf[k].push_back((b.band_cdf[k].empty() ? 0.0 : b.band_cdf[k].back()) + w);
  }
  return 0;
}

extern "C" int openmc_rmc_resolve_clear(int n_mat, int n_groups)
{
  auto& lib = rmc::resolve_library();
  lib.clear();
  lib.n_mat = n_mat;
  lib.n_groups = n_groups;
  lib.block.assign(static_cast<size_t>(n_mat) * n_groups, rmc::ResolveBlock());
  return 0;
}

extern "C" int openmc_rmc_resolve_set_block(int m, int g, int n, int L,
  const double* edges, const double* U, const double* D)
{
  auto& lib = rmc::resolve_library();
  if (m < 0 || m >= lib.n_mat || g < 0 || g >= lib.n_groups)
    return OPENMC_E_INVALID_ARGUMENT;
  auto& b = lib.block[static_cast<size_t>(m) * lib.n_groups + g];
  b.n = n;
  b.L = L;
  b.edges.assign(edges, edges + n + 1);
  if (U)
    b.U.assign(U, U + static_cast<size_t>(n) * L);
  else
    b.U.clear(); // band library: lanes given by set_bands
  b.D.assign(D, D + L);
  return 0;
}

extern "C" int openmc_rmc_resolve_set_cross(int from, int to, int g, int L_to,
  int L_from, const double* R)
{
  rmc::resolve_library().cross[rmc::ResolveLibrary::cross_key(from, to, g)].assign(
    R, R + static_cast<size_t>(L_to) * L_from);
  return 0;
}

extern "C" int openmc_rmc_resolve_set_source(int64_t region, int tag, int g, int L,
  const double* c)
{
  auto& lib = rmc::resolve_library();
  const int64_t key = rmc::ResolveLibrary::source_key(region, tag, g);
  lib.source[key].assign(c, c + L);
  lib.source_cdf.erase(key);
  return 0;
}

extern "C" int openmc_rmc_forward_channels(int64_t* n, int64_t* keys, double* sums)
{
  *n = static_cast<int64_t>(last_forward.channel.size());
  if (keys) {
    int64_t i = 0;
    for (const auto& kv : last_forward.channel) {
      keys[i] = kv.first;
      sums[i++] = kv.second;
    }
  }
  return 0;
}

extern "C" int openmc_rmc_forward_points_get(double* r, double* u, double* E,
  int64_t* region, int32_t* material, double* w_ce, double* w_mg, int32_t* g_in)
{
  const auto& f = last_forward;
  for (size_t i = 0; i < f.E.size(); ++i) {
    r[3 * i] = f.r[i].x;
    r[3 * i + 1] = f.r[i].y;
    r[3 * i + 2] = f.r[i].z;
    u[3 * i] = f.u[i].x;
    u[3 * i + 1] = f.u[i].y;
    u[3 * i + 2] = f.u[i].z;
    E[i] = f.E[i];
    region[i] = f.region[i];
    material[i] = f.material[i];
    w_ce[i] = f.w_ce[i];
    w_mg[i] = f.w_mg[i];
    g_in[i] = f.group_in[i];
  }
  return 0;
}

extern "C" int openmc_rmc_fission_chi(int32_t material_id, int i_nuclide,
  double E_in, int64_t n, const double* E_out, double* chi)
{
  auto it = model::material_map.find(material_id);
  if (it == model::material_map.end()) {
    set_errmsg("No material with that ID.");
    return OPENMC_E_INVALID_ID;
  }
  if (int err = prepare())
    return err;
  rmc::XsProbe probe;
  probe.total(it->second, E_in, std::sqrt(294.0 * K_BOLTZMANN), 1.0);
  for (int64_t i = 0; i < n; ++i)
    chi[i] = rmc::fission_chi(i_nuclide, probe, E_out[i]);
  return 0;
}

extern "C" int openmc_rmc_near_kernel(int64_t n, const double* x,
  const double* xp, const double* E, double d_max, double* out)
{
  if (int err = prepare())
    return err;
  rmc::RowScope row_scope_;   // bank positions are row positions
  const auto& field = *rmc::loaded_field;
  rmc::KernelScratch tracer;
  rmc::XsProbe probe;
  rmc::SegmentList seg;
  for (int64_t i = 0; i < n; ++i) {
    Position a {x[3 * i], x[3 * i + 1], x[3 * i + 2]};
    Position b {xp[3 * i], xp[3 * i + 1], xp[3 * i + 2]};
    out[i] = rmc::near_kernel(a, b, E[i], d_max, field.box_lower_left(),
      field.box_upper_right(), tracer, probe, seg);
  }
  return 0;
}

namespace {
struct PathTallyCfg {
  bool on {false};
  double rr_tau {4.0}, rr_p {0.25};
};
PathTallyCfg& path_tally_cfg()
{
  static PathTallyCfg c;
  return c;
}
} // namespace

extern "C" int openmc_rmc_set_flight_path_tally(int on, double rr_tau, double rr_p)
{
  path_tally_cfg().on = on != 0;
  path_tally_cfg().rr_tau = rr_tau;
  path_tally_cfg().rr_p = rr_p;
  return 0;
}

//! The last propagate_aux() call's track-length and expected-value regional
//! nu-fission estimates [R each] (zeros if the path tally was off)
extern "C" int openmc_rmc_flight_path_tally(double* tl, double* ev)
{
  const int64_t R = rmc::loaded_field ? rmc::loaded_field->n_regions() : 0;
  for (int64_t r = 0; r < R; ++r) {
    tl[r] = r < static_cast<int64_t>(last_aux.region_nf_tl.size()) ? last_aux.region_nf_tl[r] : 0.0;
    ev[r] = r < static_cast<int64_t>(last_aux.region_nf_ev.size()) ? last_aux.region_nf_ev[r] : 0.0;
  }
  return 0;
}

extern "C" int openmc_rmc_flight_path_tally_ev0(double* ev0)
{
  const int64_t R = rmc::loaded_field ? rmc::loaded_field->n_regions() : 0;
  for (int64_t r = 0; r < R; ++r)
    ev0[r] = r < static_cast<int64_t>(last_aux.region_nf_ev0.size()) ? last_aux.region_nf_ev0[r] : 0.0;
  return 0;
}

extern "C" int openmc_rmc_propagate_aux(int32_t in, int64_t n, double k,
  uint64_t seed, int32_t out, int children, int region_tally, int history,
  int64_t* n_children, double* region_fission, double* region_nu_fission,
  double* stats);

extern "C" int openmc_rmc_ev_first_flight(int32_t in, double rr_tau, double rr_p,
  uint64_t seed, double* out);

extern "C" int openmc_rmc_flight_children_incident(
  double* E_in, double* u_in, int* mt)
{
  std::copy(last_aux.E_in.begin(), last_aux.E_in.end(), E_in);
  std::copy(last_aux.u_in.begin(), last_aux.u_in.end(), u_in);
  std::copy(last_aux.mt.begin(), last_aux.mt.end(), mt);
  return 0;
}

extern "C" int openmc_rmc_grouped_fission_weights(int64_t n_cand,
  const double* x, const int* nuclide, const double* E_f,
  const int64_t* offset, const int64_t* member, int64_t n_rec,
  const double* rec_r, const int* rec_kind, const double* rec_E,
  const double* rec_u, const int* rec_nuclide, const double* rec_w,
  const double* rec_m, double d_max, double k, double* W, int* ok)
{
  if (int err = prepare())
    return err;
  rmc::RowScope row_scope_;   // bank sites are row positions
  rmc::KernelScratch tracer;
  rmc::XsProbe probe;
  vector<rmc::EmissionRecord> group;
  for (int64_t c = 0; c < n_cand; ++c) {
    group.clear();
    for (int64_t q = offset[c]; q < offset[c + 1]; ++q) {
      int64_t j = member[q];
      if (j < 0 || j >= n_rec)
        return OPENMC_E_INVALID_ARGUMENT;
      rmc::EmissionRecord r;
      r.r = {rec_r[3 * j], rec_r[3 * j + 1], rec_r[3 * j + 2]};
      r.kind = rec_kind[j];
      r.E = rec_E[j];
      r.u = {rec_u[3 * j], rec_u[3 * j + 1], rec_u[3 * j + 2]};
      r.nuclide = rec_nuclide[j];
      r.w = rec_w[j];
      r.m = rec_m[j];
      group.push_back(r);
    }
    double w = 0.0;
    ok[c] = rmc::grouped_fission_weight(*rmc::loaded_field, group,
      {x[3 * c], x[3 * c + 1], x[3 * c + 2]}, nuclide[c], E_f[c], d_max, k,
      tracer, probe, w);
    W[c] = w;
  }
  return 0;
}

extern "C" int openmc_rmc_flight_children(
  int64_t* parent, double* path, int* nuclide)
{
  std::copy(last_aux.parent.begin(), last_aux.parent.end(), parent);
  std::copy(last_aux.path.begin(), last_aux.path.end(), path);
  std::copy(last_aux.nuclide.begin(), last_aux.nuclide.end(), nuclide);
  return 0;
}

namespace openmc {
namespace rmc {
// Defined in bank_capi.cpp: the bank behind a handle
SignedBank* bank_of(int32_t handle);
} // namespace rmc
} // namespace openmc

extern "C" int openmc_rmc_propagate_aux(int32_t in, int64_t n, double k,
  uint64_t seed, int32_t out, int children, int region_tally, int history,
  int64_t* n_children, double* region_fission, double* region_nu_fission,
  double* stats)
{
  auto* bi = rmc::bank_of(in);
  auto* bo = rmc::bank_of(out);
  if (!bi || !bo)
    return OPENMC_E_INVALID_ID;
  if (int err = prepare())
    return err;
  rmc::RowScope row_scope_;   // bank sites are row positions
  last_aux = rmc::FlightAux();
  last_aux.children = children != 0;
  const int64_t R = rmc::loaded_field->n_regions();
  if (region_tally) {
    last_aux.region_fission.assign(R, 0.0);
    last_aux.region_nu_fission.assign(R, 0.0);
    if (path_tally_cfg().on) {
      last_aux.region_nf_tl.assign(R, 0.0);
      last_aux.region_nf_ev.assign(R, 0.0);
      last_aux.region_nf_ev0.assign(R, 0.0);
      if (rmc::responses().size() > 0)
        last_aux.region_x_ev.assign(R * rmc::responses().size(), 0.0);
      if (rmc::row_on()) {
        last_aux.pin_nf_ev.assign(R * rmc::row().n, 0.0);
        if (rmc::responses().size() > 0)
          last_aux.pin_x_ev.assign(R * rmc::row().n * rmc::responses().size(), 0.0);
      }
    }
    if (path_tally_cfg().on && rmc::child_cells().on)
      last_aux.child_cells.assign(
        static_cast<size_t>(rmc::row_on() ? rmc::row().n : 1) * rmc::child_cells().M * (rmc::child_cells().NE() + 1), 0.0);
    if (rmc::completion().E_c > 0.0) {
      last_aux.region_nf_comp.assign(R, 0.0);
    }
    last_aux.ev_rr_tau = path_tally_cfg().rr_tau;
    last_aux.ev_rr_p = path_tally_cfg().rr_p;
  }
  rmc::FlightPropagator prop;
  auto st =
    prop.propagate(*bi, n, k, seed, *bo, nullptr, &last_aux, history != 0);
  *n_children = static_cast<int64_t>(last_aux.parent.size());
  if (region_tally) {
    std::copy(last_aux.region_fission.begin(), last_aux.region_fission.end(),
      region_fission);
    std::copy(last_aux.region_nu_fission.begin(),
      last_aux.region_nu_fission.end(), region_nu_fission);
  }
  stats[0] = st.flights;
  stats[1] = st.leaked;
  stats[2] = st.captured;
  stats[3] = st.scattered;
  stats[4] = st.fissions;
  stats[5] = st.W_abs;
  stats[6] = st.collisions;
  stats[7] = st.absorption;
  stats[8] = st.multiplied;
  stats[9] = st.nu_fission;
  return 0;
}

extern "C" int openmc_rmc_set_completion(double E_c, double imp)
{
  rmc::completion().E_c = E_c;
  rmc::completion().imp = imp > 0.0 ? imp : 1.0;
  return 0;
}

//! The last propagate_aux() call's completion tally [R] and the children's
//! collision indices [children]
extern "C" int openmc_rmc_flight_completion(double* comp, int* ncol)
{
  const int64_t R = rmc::loaded_field ? rmc::loaded_field->n_regions() : 0;
  for (int64_t r = 0; r < R; ++r)
    comp[r] = r < static_cast<int64_t>(last_aux.region_nf_comp.size()) ? last_aux.region_nf_comp[r] : 0.0;
  if (ncol)
    std::copy(last_aux.ncol.begin(), last_aux.ncol.end(), ncol);
  return 0;
}

extern "C" int openmc_rmc_set_twin(int on, int32_t mat, int nuc, double dN,
  const double* rr, const double* rt, int64_t n)
{
  auto& t = rmc::twin();
  t.on = on != 0;
  t.mat = mat;
  t.nuc = nuc;
  t.dN = dN;
  if (n > 0 && rr && rt) {
    t.ratio_r.assign(rr, rr + n);
    t.ratio_t.assign(rt, rt + n);
  } else {
    t.ratio_r.clear();
    t.ratio_t.clear();
  }
  return 0;
}

extern "C" int openmc_rmc_twin_records(int64_t* n, double* dt, double* pt, double* at, double* ev_t,
  int64_t R)
{
  *n = static_cast<int64_t>(last_aux.f_dt.size());
  if (!dt)
    return 0;
  std::copy(last_aux.f_dt.begin(), last_aux.f_dt.end(), dt);
  std::copy(last_aux.f_pt.begin(), last_aux.f_pt.end(), pt);
  std::copy(last_aux.f_at.begin(), last_aux.f_at.end(), at);
  for (int64_t r = 0; r < R; ++r)
    ev_t[r] = r < static_cast<int64_t>(last_aux.region_nf_ev_t.size()) ? last_aux.region_nf_ev_t[r] : 0.0;
  return 0;
}

//! Several twin nuclides (they replace the single nuclide of set_twin):
//! dN[j] atoms/b-cm of nuclide index nuc[j] (n = 0 clears)
extern "C" int openmc_rmc_set_twin_nucs(int n, const int* nuc, const double* dN)
{
  auto& t = rmc::twin();
  t.nucs.assign(nuc, nuc + n);
  t.dNs.assign(dN, dN + n);
  return 0;
}

//! Responses of the regional tallies (responses.h): n pairs (nuclide index,
//! kind) in material index mat (n = 0 clears)
extern "C" int openmc_rmc_set_responses(int32_t mat, int n, const int* nuc, const int* kind)
{
  auto& r = rmc::responses();
  r.mat = mat;
  r.more.clear();
  r.nuc.assign(nuc, nuc + n);
  r.kind.assign(kind, kind + n);
  r.elo.clear();
  r.ehi.clear();
  return 0;
}

//! Further materials that the responses set last score in (every fuel of a lattice)
extern "C" int openmc_rmc_set_response_materials(int n, const int32_t* mat)
{
  rmc::responses().more.assign(mat, mat + n);
  return 0;
}

//! Incident-energy windows [elo, ehi) of the responses set last (n = their
//! count; n = 0 clears)
extern "C" int openmc_rmc_set_response_windows(int n, const double* elo, const double* ehi)
{
  auto& r = rmc::responses();
  if (n == 0) {
    r.elo.clear();
    r.ehi.clear();
    return 0;
  }
  if (n != r.size()) {
    set_errmsg("RMC set_response_windows: one window per response");
    return OPENMC_E_INVALID_ARGUMENT;
  }
  r.elo.assign(elo, elo + n);
  r.ehi.assign(ehi, ehi + n);
  return 0;
}

extern "C" int openmc_rmc_responses_n()
{
  return rmc::responses().size();
}

//! The last propagate's expected-value response tallies [R * NX], the
//! reference's and the twin's (zeros if not scored)
extern "C" int openmc_rmc_response_tallies(int64_t RN, double* ev, double* ev_t)
{
  for (int64_t i = 0; i < RN; ++i) {
    ev[i] = i < static_cast<int64_t>(last_aux.region_x_ev.size()) ? last_aux.region_x_ev[i] : 0.0;
    ev_t[i] = i < static_cast<int64_t>(last_aux.region_x_ev_t.size()) ? last_aux.region_x_ev_t[i] : 0.0;
  }
  return 0;
}

//! Responses and the macroscopic nu-fission of material index mat at n
//! energies (cell temperature of the first instance, density 1): out [n * NX],
//! nsf [n]
extern "C" int openmc_rmc_response_eval(int32_t mat, int64_t n, const double* E, double sqrtkT,
  double* out, double* nsf)
{
  if (int err = prepare())
    return err;
  rmc::XsProbe probe;
  const int NX = rmc::responses().size();
  for (int64_t i = 0; i < n; ++i) {
    probe.total(mat, E[i], sqrtkT, 1.0);
    // the tally records' score cross section: the capture QOI's macroscopic capture when it is set
    // (forward.cpp scores pq = capture / k then), nu-fission otherwise
    nsf[i] = rmc::lr_qoi_capture_nuclide() >= 0 ? rmc::qoi_capture_macro(probe, mat, 1.0)
                                                : probe.particle().macro_xs().nu_fission;
    if (NX > 0)
      rmc::response_values(probe, mat, out + i * NX);
  }
  return 0;
}

extern "C" int openmc_rmc_twin_extra(int64_t* n, double* x, int* nuc)
{
  *n = static_cast<int64_t>(last_aux.f_x.size());
  if (!x)
    return 0;
  std::copy(last_aux.f_x.begin(), last_aux.f_x.end(), x);
  std::copy(last_aux.f_nuc.begin(), last_aux.f_nuc.end(), nuc);
  return 0;
}

extern "C" int openmc_rmc_set_flight_keys(const uint64_t* keys, int64_t n)
{
  auto& v = rmc::flight_keys();
  v.assign(keys, keys + std::max<int64_t>(n, 0));
  return 0;
}

extern "C" int openmc_rmc_set_flight_systematic(int on)
{
  rmc::flight_systematic() = on != 0;
  return 0;
}

extern "C" int openmc_rmc_flight_records(int64_t* n, int64_t* parent, double* p,
  double* a, double* E, int64_t* region)
{
  *n = static_cast<int64_t>(last_aux.f_parent.size());
  if (!parent)
    return 0;
  std::copy(last_aux.f_parent.begin(), last_aux.f_parent.end(), parent);
  std::copy(last_aux.f_p.begin(), last_aux.f_p.end(), p);
  std::copy(last_aux.f_a.begin(), last_aux.f_a.end(), a);
  std::copy(last_aux.f_E.begin(), last_aux.f_E.end(), E);
  std::copy(last_aux.f_region.begin(), last_aux.f_region.end(), region);
  return 0;
}

extern "C" int openmc_rmc_residual_records_aux(double* E_in, int* nuclide);

extern "C" int openmc_rmc_ock_sums(int64_t n_cand, const double* y,
  const double* E2, const double* u2, const int32_t* nuc_c,
  const int64_t* region_c, const int64_t* offset, const int64_t* member,
  int64_t n_par, const double* par_r, const double* par_w,
  const double* par_Elo, const double* par_Ehi, const int32_t* par_table,
  const int64_t* par_region, const int32_t* par_imu, const int32_t* par_iph,
  int32_t n_mu, int32_t n_phi, const double* dens, double d_max,
  double E_min, const double* par_Ef, const int32_t* par_nucf, int64_t n_grid,
  const double* grid, double* num, double* den)
{
  if (int err = prepare())
    return err;
  rmc::RowScope row_scope_;   // bank positions are row positions
  const auto& field = *rmc::loaded_field;
  // table laws on the field's fine grid, or on the grid given
  const vector<double> fine = n_grid > 1 ? vector<double>(grid, grid + n_grid)
                                         : field.fine_edges();
  const int64_t R = field.n_regions();
  rmc::KernelScratch tr;
  rmc::XsProbe probe;
  struct LabelReset { ~LabelReset() { rmc::tc_label = nullptr; } } label_reset;
  for (int64_t c = 0; c < n_cand; ++c) {
    double sn = 0.0, sd = 0.0;
    Position yc {y[3 * c], y[3 * c + 1], y[3 * c + 2]};
    Direction uc {u2[3 * c], u2[3 * c + 1], u2[3 * c + 2]};
    if (region_c[c] < 0 || region_c[c] >= R) {
      num[c] = den[c] = 0.0;
      continue;
    }
    int32_t mat_y = field.region_material(region_c[c]);
    rmc::tc_label = static_cast<int64_t>(rmc::tc_labels().size()) == 3 * n_cand ? &rmc::tc_labels()[3 * c] : nullptr;
    for (int64_t q = offset[c]; q < offset[c + 1]; ++q) {
      int64_t j = member[q];
      if (j < 0 || j >= n_par)
        return OPENMC_E_INVALID_ARGUMENT;
      rmc::SmoothParent p;
      p.r = {par_r[3 * j], par_r[3 * j + 1], par_r[3 * j + 2]};
      p.E_lo = par_Elo[j];
      p.E_hi = par_Ehi[j];
      p.table = par_table[j];
      p.region = par_region[j];
      p.n_regions = R;
      p.imu = par_imu[j];
      p.iph = par_iph[j];
      p.n_mu = par_imu[j] < 0 ? 0 : n_mu;
      p.n_phi = n_phi;
      if (p.table == -2) {
        p.E_f = par_Ef[j];
        p.nuc_f = par_nucf[j];
        p.mat_f = field.region_material(p.region);
        if (p.nuc_f < 0 || p.mat_f < 0)
          return OPENMC_E_INVALID_ARGUMENT;
      }
      double Ka = 0.0;
      double K = rmc::one_collision_density(p, yc, E2[c], uc, nuc_c[c], mat_y,
        d_max, E_min, dens, fine, field.box_lower_left(), field.box_upper_right(),
        tr, probe, &Ka);
      sn += par_w[j] * K;
      sd += std::abs(par_w[j]) * Ka;
    }
    num[c] = sn;
    den[c] = sd;
  }
  return 0;
}

namespace openmc { namespace rmc { int64_t last_two_collision_evals = 0; } }

extern "C" int openmc_rmc_two_collision_sums_g(int64_t n_cand, const double* y,
  const double* E2, const double* u2, const int32_t* nuc1, const int32_t* nuc2,
  const int64_t* region_c, const int64_t* offset, const int64_t* member,
  int64_t n_rec, const double* rec_r, const double* rec_u, const double* rec_E,
  const double* rec_w, double s_max, double d_max, double E_min, double* num,
  double* den)
{
  openmc::rmc::ProfScope prof_x2(7);
  if (int err = prepare())
    return err;
  rmc::RowScope row_scope_;   // bank positions are row positions
  const auto& field = *rmc::loaded_field;
  const int64_t R = field.n_regions();
  std::vector<int32_t> mat(n_cand, -1);
  for (int64_t c = 0; c < n_cand; ++c)
    if (region_c[c] >= 0 && region_c[c] < R)
      mat[c] = field.region_material(region_c[c]);
  for (int64_t q = 0; n_cand > 0 && q < offset[n_cand]; ++q)
    if (member[q] < 0 || member[q] >= n_rec)
      return OPENMC_E_INVALID_ARGUMENT;
  int64_t n_eval = 0;
  rmc::two_collision_group_sums(n_cand, y, E2, u2, nuc1, nuc2, mat.data(), offset,
    member, n_rec, rec_r, rec_u, rec_E, rec_w, s_max, d_max, E_min,
    field.box_lower_left(), field.box_upper_right(), num, den, &n_eval);
  rmc::last_two_collision_evals = n_eval;
  return 0;
}

extern "C" int64_t openmc_rmc_two_collision_evals() { return rmc::last_two_collision_evals; }
namespace openmc { namespace rmc { extern int64_t tc_stats[8]; extern double tc_time[6]; extern double tc_time_b, tc_time_s; } }
extern "C" int openmc_rmc_two_collision_set_labels(int64_t n3, const double* y)
{
  if (n3 <= 0)
    openmc::rmc::tc_labels().clear();
  else
    openmc::rmc::tc_labels().assign(y, y + n3);
  return 0;
}
extern "C" void openmc_rmc_two_collision_times_n(double* out, int n, int reset)
{
  // n <= 6: first trace, on_path, roots, second-leg OD, lane far terms,
  // path-table gather (s)
  for (int i = 0; i < std::min(n, 6); ++i)
    out[i] = openmc::rmc::tc_time[i];
  if (reset)
    for (int i = 0; i < 6; ++i)
      openmc::rmc::tc_time[i] = 0.0;
}
extern "C" void openmc_rmc_two_collision_times(double* out, int reset)
{
  openmc_rmc_two_collision_times_n(out, 4, reset);
}
extern "C" void openmc_rmc_two_collision_stats(int64_t* out, int reset)
{
  for (int i = 0; i < 8; ++i) {
    out[i] = rmc::tc_stats[i];
    if (reset)
      rmc::tc_stats[i] = 0;
  }
}

extern "C" int openmc_rmc_two_collision_sums(int64_t n_cand, const double* y,
  const double* E2, const double* u2, const int64_t* offset,
  const int64_t* member, int64_t n_rec, const double* rec_r,
  const double* rec_u, const double* rec_E, const double* rec_w, int nuc,
  int32_t mat_c, double s_max, double d_max, double E_min, double* num,
  double* den)
{
  if (int err = prepare())
    return err;
  rmc::RowScope row_scope_;   // bank positions are row positions
  const auto& field = *rmc::loaded_field;
  rmc::KernelScratch tr;
  rmc::XsProbe probe;
  for (int64_t c = 0; c < n_cand; ++c) {
    double sn = 0.0, sd = 0.0;
    Position yc {y[3 * c], y[3 * c + 1], y[3 * c + 2]};
    Direction uc {u2[3 * c], u2[3 * c + 1], u2[3 * c + 2]};
    for (int64_t q = offset[c]; q < offset[c + 1]; ++q) {
      int64_t j = member[q];
      if (j < 0 || j >= n_rec)
        return OPENMC_E_INVALID_ARGUMENT;
      rmc::EmissionRecord r;
      r.r = {rec_r[3 * j], rec_r[3 * j + 1], rec_r[3 * j + 2]};
      r.u = {rec_u[3 * j], rec_u[3 * j + 1], rec_u[3 * j + 2]};
      r.E = rec_E[j];
      double K = rmc::two_collision_density(r, yc, E2[c], uc, nuc, mat_c,
        s_max, d_max, E_min, field.box_lower_left(), field.box_upper_right(),
        tr, probe);
      sn += rec_w[j] * K;
      sd += std::abs(rec_w[j]) * K;
    }
    num[c] = sn;
    den[c] = sd;
  }
  return 0;
}

namespace {
openmc::rmc::LongRayPoints& long_ray_store()
{
  static openmc::rmc::LongRayPoints p;
  return p;
}
} // namespace

// lanes as records: chunk length (0 off) and the sites' seed (0: the lanes')
static std::array<double, 3>& long_ray_lane_opts()
{
  static std::array<double, 3> o {0.0, 0.0, 0.0};
  return o;
}

extern "C" int openmc_rmc_long_ray_set_t1_only(int on)
{
  long_ray_lane_opts()[2] = on ? 1.0 : 0.0;
  return 0;
}

// multigroup lanes on the long rays: total cross sections [n_mat x G]
static std::vector<double>& long_ray_mg_st()
{
  static std::vector<double> v;
  return v;
}
static std::array<int, 2>& long_ray_mg_dims()
{
  static std::array<int, 2> d {0, 0};
  return d;
}

static std::array<double, 8>& hybrid_opts()
{
  // ray d, ray t1, back d, back t1, skip material, skip E lo, skip E hi
  static std::array<double, 8> h {0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0};
  return h;
}

extern "C" int openmc_rmc_set_hybrid(double d_ray, int t1_ray, double d_back, int t1_back)
{
  auto& h = hybrid_opts();
  h[0] = d_ray; h[1] = t1_ray; h[2] = d_back; h[3] = t1_back;
  return 0;
}

extern "C" int openmc_rmc_set_hybrid_skip(int m, double lo, double hi)
{
  auto& h = hybrid_opts();
  h[4] = m; h[5] = lo; h[6] = hi;
  return 0;
}

static int& mu_is_opt()
{
  static int v = 0;
  return v;
}

extern "C" int openmc_rmc_set_mu_is(int J)
{
  mu_is_opt() = J;
  return 0;
}

static bool& site_expo_opt()
{
  static bool v = false;
  return v;
}

extern "C" int openmc_rmc_set_site_expo(int on)
{
  site_expo_opt() = on != 0;
  return 0;
}

static std::pair<bool, double>& site_res_opt()
{
  static std::pair<bool, double> v {false, 0.05};
  return v;
}

extern "C" int openmc_rmc_set_site_res(int on, double eps)
{
  site_res_opt() = {on != 0, eps};
  return 0;
}

static double& split_w_opt()
{
  static double v = 0.0;
  return v;
}

extern "C" int openmc_rmc_set_split_w(double w)
{
  split_w_opt() = w;
  return 0;
}

static std::pair<double, int>& site_wref_opt()
{
  static std::pair<double, int> v {0.0, 16};
  return v;
}

extern "C" int openmc_rmc_set_site_wref(double w, int nmax)
{
  site_wref_opt() = {w, nmax};
  return 0;
}

extern "C" int openmc_rmc_set_carve(int on)
{
  hybrid_opts()[7] = on;
  return 0;
}

static int& long_ray_pair()
{
  static int v = 0;
  return v;
}

extern "C" int openmc_rmc_long_ray_set_pair(int on)
{
  long_ray_pair() = on != 0;
  return 0;
}

static int& long_ray_mg_stride()
{
  static int v = 1;
  return v;
}

extern "C" int openmc_rmc_long_ray_set_mg_stride(int stride)
{
  long_ray_mg_stride() = std::max(1, stride);
  return 0;
}

extern "C" int openmc_rmc_band_sweep_mg(int64_t* n_out, double* out)
{
  const auto& b = rmc::band_mg();
  *n_out = static_cast<int64_t>(b.G > 0 ? b.phi.size() : 0);
  if (out && b.G > 0)
    std::copy(b.phi.begin(), b.phi.end(), out);
  return 0;
}

extern "C" int openmc_rmc_long_ray_set_mg(int n_mat, int G, const double* st)
{
  auto& v = long_ray_mg_st();
  {
    auto& b = rmc::band_mg();
    if (n_mat <= 0 || G <= 0 || !st) {
      b.st.clear();
      b.n_mat = b.G = 0;
    } else {
      b.st.assign(st, st + static_cast<size_t>(n_mat) * G);
      b.n_mat = n_mat;
      b.G = G;
    }
  }
  if (n_mat <= 0 || G <= 0 || !st) {
    v.clear();
    long_ray_mg_dims() = {0, 0};
    return 0;
  }
  v.assign(st, st + static_cast<size_t>(n_mat) * G);
  long_ray_mg_dims() = {n_mat, G};
  return 0;
}

extern "C" int openmc_rmc_long_ray_set_lanes(double chunk_len, uint64_t site_seed)
{
  long_ray_lane_opts()[0] = chunk_len;
  long_ray_lane_opts()[1] = static_cast<double>(site_seed);
  return 0;
}

extern "C" int openmc_rmc_long_ray_get_labels(int32_t* nuc, int32_t* kind, int64_t* chunk)
{
  auto& p = long_ray_store();
  for (size_t i = 0; i < p.w.size(); ++i) {
    nuc[i] = i < p.nuc.size() ? p.nuc[i] : -1;
    kind[i] = i < p.kind.size() ? p.kind[i] : -1;
    chunk[i] = i < p.chunk.size() ? p.chunk[i] : -1;
  }
  return 0;
}

extern "C" int openmc_rmc_long_ray_get_debug(double* pb, double* rf, int32_t* lane, double* ui)
{
  auto& p = long_ray_store();
  for (size_t i = 0; i < p.w.size(); ++i) {
    for (int j = 0; j < 3; ++j)
      ui[3 * i + j] = p.ui[i][j];
    pb[i] = p.pb[i];
    rf[i] = p.rf[i];
    lane[i] = p.lane[i];
  }
  return 0;
}

extern "C" int openmc_rmc_long_ray_get_tallies(int32_t* lane, int64_t* region, double* value,
  double* pE)
{
  auto& p = long_ray_store();
  for (size_t i = 0; i < p.tl_lane.size(); ++i) {
    lane[i] = p.tl_lane[i];
    region[i] = p.tl_region[i];
    value[i] = p.tl_value[i];
    pE[i] = p.tl_pE[i];
  }
  return 0;
}

static vector<double>& band_t2_phi()
{
  static vector<double> v;
  return v;
}

extern "C" int openmc_rmc_band_ray_t2(int64_t n_rays, int n_sites, int n_sample, double tau_dead,
  double dead_max, double active, double a_s, double a_f, double k, uint64_t seed, int slot,
  const double* phi_cv, int64_t* n_out, double* stats, double* dead_out)
{
  if (int err = prepare())
    return err;
  rmc::BandT2Options o;
  o.n_rays = n_rays; o.n_sites = n_sites; o.n_sample = n_sample; o.tau_dead = tau_dead;
  o.dead_max = dead_max; o.active = active; o.a_s = a_s; o.a_f = a_f; o.k = k; o.seed = seed;
  o.slot = slot; o.phi_cv = phi_cv;
  auto& out = long_ray_store();
  try {
    rmc::band_ray_t2(*rmc::loaded_field, o, out, band_t2_phi(), *dead_out);
  } catch (const std::exception& e) {
    set_errmsg(e.what());
    return OPENMC_E_UNASSIGNED;
  }
  *n_out = static_cast<int64_t>(out.w.size());
  for (int i = 0; i < 16; ++i)
    stats[i] = out.stats[i];
  return 0;
}

static vector<double>& band_t2p_h() { static vector<double> v; return v; }

extern "C" int openmc_rmc_band_ray_t2p(int64_t n_rays, int n_sites, double tau_dead, double dead_max,
  double active, double a_s, double a_f, double k, uint64_t seed, int slot, const double* phi_cv, int pair,
  int h_order, int h_tally, double h_pitch, int h_ngx, int h_ngy, int64_t h_ncell, const int64_t* h_map,
  int h_nclass, const int* h_class, const double* h_coef, int64_t* n_out, double* stats, double* dead_out)
{
  if (int err = prepare())
    return err;
  rmc::BandT2POptions o;
  o.n_rays = n_rays; o.n_sites = n_sites; o.n_sample = 0; o.tau_dead = tau_dead;
  o.dead_max = dead_max; o.active = active; o.a_s = a_s; o.a_f = a_f; o.k = k; o.seed = seed;
  o.slot = slot; o.phi_cv = phi_cv; o.pair = pair; o.h_order = h_order; o.h_tally = h_tally;
  o.h_pitch = h_pitch; o.h_ngx = h_ngx; o.h_ngy = h_ngy; o.h_ncell = h_ncell; o.h_map = h_map;
  o.h_coef = h_coef; o.h_nclass = h_nclass; o.h_class = h_class;
  auto& out = long_ray_store();
  try {
    rmc::band_ray_t2p(*rmc::loaded_field, o, out, band_t2p_h(), *dead_out);
  } catch (const std::exception& e) {
    set_errmsg(e.what());
    return OPENMC_E_UNASSIGNED;
  }
  *n_out = static_cast<int64_t>(out.w.size());
  for (int i = 0; i < 16; ++i)
    stats[i] = out.stats[i];
  return 0;
}

extern "C" int openmc_rmc_band_ray_t2p_h(int64_t* n, double* h)
{
  *n = static_cast<int64_t>(band_t2p_h().size());
  if (h)
    std::copy(band_t2p_h().begin(), band_t2p_h().end(), h);
  return 0;
}

extern "C" int openmc_rmc_transient_diag(int reset, int mode, int64_t n_rays, int n_dir, uint64_t seed,
  const double* phi_cv, double* acc)
{
  if (int err = prepare())
    return err;
  if (reset)
    rmc::transient_diag_reset();
  if (mode > 0) {
    rmc::BandT2Options o;
    o.n_rays = n_rays; o.seed = seed; o.phi_cv = phi_cv;
    try {
      rmc::band_transient_diag(*rmc::loaded_field, o, mode, n_dir);
    } catch (const std::exception& e) {
      set_errmsg(e.what());
      return OPENMC_E_UNASSIGNED;
    }
  }
  const double* a = rmc::transient_diag_acc();
  std::copy(a, a + 32, acc);
  return 0;
}

extern "C" int openmc_rmc_band_pair_diag(int on, int64_t* n, double* out)
{
  if (on >= 0)
    rmc::band_pair_diag(on != 0);
  const auto& v = rmc::band_pair_result();
  *n = static_cast<int64_t>(v.size());
  if (out)
    std::copy(v.begin(), v.end(), out);
  return 0;
}

extern "C" int openmc_rmc_band_ray_t2_phi(int64_t* n, double* phi)
{
  *n = static_cast<int64_t>(band_t2_phi().size());
  if (phi)
    std::copy(band_t2_phi().begin(), band_t2_phi().end(), phi);
  return 0;
}

extern "C" int openmc_rmc_lane_dump(int slot, int64_t* n_seg, int64_t* n_ch, double* seg, int64_t* ch_i,
  double* ch_d)
{
  // segments: p(3) u(3) len mat sce qce pce sb qb pb ref (15); chunks:
  // a b ray k merge (ints) and E c gk len (doubles)
  const auto& st = rmc::lane_store(slot);
  *n_seg = static_cast<int64_t>(st.segs.size());
  *n_ch = static_cast<int64_t>(st.chunks.size());
  if (!seg)
    return 0;
  for (size_t i = 0; i < st.segs.size(); ++i) {
    const auto& L = st.segs[i];
    double v[15] = {L.p.x, L.p.y, L.p.z, L.u.x, L.u.y, L.u.z, L.len, static_cast<double>(L.mat), L.sce,
      L.qce, L.pce, L.sb, L.qb, L.pb, L.ref};
    std::copy(v, v + 15, seg + 15 * i);
  }
  for (size_t i = 0; i < st.chunks.size(); ++i) {
    const auto& h = st.chunks[i];
    ch_i[5 * i] = h.a; ch_i[5 * i + 1] = h.b; ch_i[5 * i + 2] = h.ray; ch_i[5 * i + 3] = h.k;
    ch_i[5 * i + 4] = h.merge;
    ch_d[4 * i] = h.E; ch_d[4 * i + 1] = h.c; ch_d[4 * i + 2] = h.gk; ch_d[4 * i + 3] = h.len;
  }
  return 0;
}

extern "C" int openmc_rmc_lane_chunks(int slot, int64_t* n, double* E, double* x,
  int64_t* region, double* len)
{
  const auto& st = rmc::lane_store(slot);
  *n = static_cast<int64_t>(st.chunks.size());
  if (!E)
    return 0;
  for (size_t i = 0; i < st.chunks.size(); ++i) {
    const auto& ch = st.chunks[i];
    E[i] = ch.E;
    const auto& p = st.segs[ch.a].p;
    x[3 * i] = p.x;
    x[3 * i + 1] = p.y;
    x[3 * i + 2] = p.z;
    region[i] = ch.region;
    len[i] = ch.len;
  }
  return 0;
}

extern "C" int openmc_rmc_lane_sums(int64_t n_cand, const double* y, const double* E2,
  const double* u2, const int32_t* nuc1, const int32_t* nuc2, const int64_t* region_c,
  const int64_t* offset, const int64_t* member, int slot, double d_max, double E_min,
  double* num, double* den)
{
  if (int err = prepare())
    return err;
  if (rmc::row_on()) {
    set_errmsg("RMC lane_sums: the lane union is not available in the row.");
    return OPENMC_E_INVALID_ARGUMENT;
  }
  const auto& field = *rmc::loaded_field;
  std::vector<int32_t> mat(n_cand);
  for (int64_t c = 0; c < n_cand; ++c)
    mat[c] = (region_c[c] >= 0 && region_c[c] < field.n_regions()) ? field.region_material(region_c[c]) : -1;
  rmc::lane_group_sums(n_cand, y, E2, u2, nuc1, nuc2, mat.data(), offset, member, slot, d_max,
    E_min, field.box_lower_left(), field.box_upper_right(), num, den);
  return 0;
}

// shaped control of the long-ray residual: gradient, current, centroids
static std::array<vector<double>, 3>& long_ray_shape()
{
  static std::array<vector<double>, 3> s;
  return s;
}

static vector<double>& long_ray_fcur()
{
  static vector<double> v;
  return v;
}

extern "C" int openmc_rmc_long_ray_set_fcur(int64_t n3, const double* cur)
{
  auto& v = long_ray_fcur();
  if (n3 <= 0 || !cur)
    v.clear();
  else
    v.assign(cur, cur + n3);
  return 0;
}

extern "C" int openmc_rmc_long_ray_set_shape(int64_t n3, const double* grad, const double* cur,
  int64_t nr3, const double* centroid)
{
  auto& s = long_ray_shape();
  if (n3 <= 0) {
    for (auto& v : s)
      v.clear();
    return 0;
  }
  s[0].assign(grad, grad + n3);
  s[1].assign(cur, cur + n3);
  s[2].assign(centroid, centroid + nr3);
  return 0;
}

extern "C" int openmc_rmc_band_set_centroids(int64_t n3, const double* c)
{
  rmc::band_moment_centroids().assign(c, c + std::max<int64_t>(n3, 0));
  return 0;
}

extern "C" int openmc_rmc_band_moments_get(int64_t* n, double* mx, double* mj)
{
  auto& m = rmc::band_moments();
  *n = static_cast<int64_t>(m.first.size());
  if (mx) {
    std::copy(m.first.begin(), m.first.end(), mx);
    std::copy(m.second.begin(), m.second.end(), mj);
  }
  return 0;
}

extern "C" int openmc_rmc_collide_states(int64_t n, const double* x, const double* E,
  const double* u, const int32_t* tag, double k, uint64_t seed, double* production,
  double* E_out, double* u_out)
{
  if (int err = prepare())
    return err;
  std::vector<int> t(tag, tag + n);
  rmc::collide_states(n, x, E, u, t.data(), k, seed, production, E_out, u_out);
  return 0;
}

extern "C" int openmc_rmc_long_ray_residual(int64_t n_rays, int K, int n_sites, double tau_dead,
  double dead_max, double active, double a_s, double a_f, double k, uint64_t seed, int slot,
  const double* phi_cv, int n_e, const double* e_edges, const double* e_cdf, int merge,
  int64_t* n_out, double* stats)
{
  if (int err = prepare())
    return err;
  rmc::LongRayOptions o;
  o.n_rays = n_rays; o.K = K; o.n_sites = n_sites; o.tau_dead = tau_dead; o.dead_max = dead_max;
  o.active = active; o.a_s = a_s; o.a_f = a_f; o.k = k; o.seed = seed; o.slot = slot;
  o.phi_cv = phi_cv; o.n_e = n_e; o.e_edges = e_edges; o.e_cdf = e_cdf; o.merge = merge;
  o.chunk_len = long_ray_lane_opts()[0];
  o.site_seed = static_cast<uint64_t>(long_ray_lane_opts()[1]);
  o.t1_only = long_ray_lane_opts()[2] != 0.0;
  o.hyb_d = hybrid_opts()[0];
  o.hyb_t1 = hybrid_opts()[1] != 0.0;
  o.hyb_skip_m = static_cast<int32_t>(hybrid_opts()[4]);
  o.hyb_skip_lo = hybrid_opts()[5];
  o.hyb_skip_hi = hybrid_opts()[6];
  o.carve_rays = hybrid_opts()[7] != 0.0;
  o.site_expo = site_expo_opt();
  o.site_res = site_res_opt().first;
  o.site_eps = site_res_opt().second;
  o.split_w = split_w_opt();
  o.site_wref = site_wref_opt().first;
  o.site_nmax = site_wref_opt().second;
  if (!long_ray_mg_st().empty()) {
    o.mg_st = long_ray_mg_st().data();
    o.mg_n_mat = long_ray_mg_dims()[0];
    o.mg_G = long_ray_mg_dims()[1];
    o.mg_stride = long_ray_mg_stride();
    o.pair = long_ray_pair();
  }
  auto& sh = long_ray_shape();
  if (!sh[0].empty()) {
    o.phi_grad = sh[0].data();
    o.phi_cur = sh[1].data();
    o.centroid = sh[2].data();
  }
  if (!long_ray_fcur().empty())
    o.f_cur = long_ray_fcur().data();
  auto& out = long_ray_store();
  try {
    rmc::long_ray_residual(*rmc::loaded_field, o, out);
  } catch (const std::exception& e) {
    set_errmsg(e.what());
    return OPENMC_E_UNASSIGNED;
  }
  *n_out = static_cast<int64_t>(out.w.size());
  for (int i = 0; i < 16; ++i)
    stats[i] = out.stats[i];
  stats[16] = out.dead_mean;
  stats[17] = out.X;
  stats[18] = out.L;
  stats[19] = static_cast<double>(out.tl_lane.size());
  stats[20] = out.sites_drawn;
  return 0;
}

//! The last long_ray_residual's per-tag CE constants (xl: X_s, X_f, L_s, L_f
//! at unit amplitude) and, with multigroup lanes, I [2 x R x G] and len [R]
//! (pass nullptr to skip). Returns the sizes in dims (R*G*2, R).
extern "C" int openmc_rmc_long_ray_lanes(int64_t* n, double* E, double* M)
{
  auto& p = long_ray_store();
  *n = static_cast<int64_t>(p.lane_E.size());
  if (E) {
    std::copy(p.lane_E.begin(), p.lane_E.end(), E);
    std::copy(p.lane_M.begin(), p.lane_M.end(), M);
  }
  return 0;
}

extern "C" int openmc_rmc_long_ray_get_mg(double* xl, double* I, double* len, int64_t* dims)
{
  auto& p = long_ray_store();
  xl[0] = p.Xt[0]; xl[1] = p.Xt[1]; xl[2] = p.Lt[0]; xl[3] = p.Lt[1];
  for (int i = 0; i < 4; ++i)
    xl[4 + i] = p.t1lin[i];
  dims[0] = static_cast<int64_t>(p.mg_I.size());
  dims[1] = static_cast<int64_t>(p.mg_len.size());
  if (I)
    std::copy(p.mg_I.begin(), p.mg_I.end(), I);
  if (len)
    std::copy(p.mg_len.begin(), p.mg_len.end(), len);
  return 0;
}

extern "C" int openmc_rmc_long_ray_get(double* r, double* u, double* E, double* w, double* w1,
  double* w2, int32_t* tag, int32_t* term, int64_t* ray, int64_t* region)
{
  auto& p = long_ray_store();
  for (size_t i = 0; i < p.w.size(); ++i) {
    for (int j = 0; j < 3; ++j) {
      r[3 * i + j] = p.r[i][j];
      u[3 * i + j] = p.u[i][j];
    }
    E[i] = p.E[i]; w[i] = p.w[i]; w1[i] = p.w1[i]; w2[i] = p.w2[i];
    tag[i] = p.tag[i]; term[i] = p.term[i]; ray[i] = p.ray[i]; region[i] = p.region[i];
  }
  return 0;
}


extern "C" int openmc_rmc_backward_quadrature_diag2(int64_t n_z, int nM, const int* Ms, int nD,
  const double* depths, double tau_dead, double dead_max, double a_s, double a_f,
  const double* phi_cv, int n_e, const double* e_edges, const double* e_cdf, uint64_t seed,
  int slot, int iid, int fast, double rr_tau, double rr_p, double* acc, double* t_out);

extern "C" int openmc_rmc_backward_quadrature_diag(int64_t n_z, int nM, const int* Ms, int nD,
  const double* depths, double tau_dead, double dead_max, double a_s, double a_f,
  const double* phi_cv, int n_e, const double* e_edges, const double* e_cdf, uint64_t seed,
  int slot, int iid, double* acc)
{
  return openmc_rmc_backward_quadrature_diag2(n_z, nM, Ms, nD, depths, tau_dead, dead_max, a_s, a_f,
    phi_cv, n_e, e_edges, e_cdf, seed, slot, iid, 0, 4.0, 0.5, acc, nullptr);
}

extern "C" int openmc_rmc_backward_quadrature_diag2(int64_t n_z, int nM, const int* Ms, int nD,
  const double* depths, double tau_dead, double dead_max, double a_s, double a_f,
  const double* phi_cv, int n_e, const double* e_edges, const double* e_cdf, uint64_t seed,
  int slot, int iid, int fast, double rr_tau, double rr_p, double* acc, double* t_out)
{
  if (int err = prepare())
    return err;
  rmc::BackQuadOptions o;
  o.n_z = n_z;
  o.Ms.assign(Ms, Ms + nM);
  o.depths.assign(depths, depths + nD);
  o.tau_dead = tau_dead; o.dead_max = dead_max; o.a_s = a_s; o.a_f = a_f;
  o.phi_cv = phi_cv; o.n_e = n_e; o.e_edges = e_edges; o.e_cdf = e_cdf;
  o.seed = seed; o.slot = slot; o.iid = iid != 0;
  o.fast = fast != 0; o.rr_tau = rr_tau; o.rr_p = rr_p; o.t_out = t_out;
  std::vector<double> out;
  try {
    rmc::backward_quadrature_diag(*rmc::loaded_field, o, out);
  } catch (const std::exception& e) {
    set_errmsg(e.what());
    return OPENMC_E_UNASSIGNED;
  }
  std::copy(out.begin(), out.end(), acc);
  return 0;
}


extern "C" int openmc_rmc_set_line_options(int64_t n, const int* count, const double* rot, double* var_out)
{
  auto& lo = rmc::lineopt();
  lo.n = n;
  lo.count = count;
  lo.rot = rot;
  lo.var_out = var_out;
  return 0;
}

extern "C" int openmc_rmc_backward_residual_s(int64_t n, const double* x, const double* u,
  const double* E, int M, int J, double a_s, double a_f, double b_s, const double* phi_cv,
  double rr_tau, double rr_p, uint64_t seed, int slot, double* out)
{
  if (int err = prepare())
    return err;
  rmc::BackResOptions o;
  o.M = M; o.J = J; o.a_s = a_s; o.a_f = a_f; o.b_s = b_s; o.phi_cv = phi_cv;
  o.rr_tau = rr_tau; o.rr_p = rr_p; o.seed = seed; o.slot = slot;
  o.hyb_d = hybrid_opts()[2];
  o.hyb_t1 = hybrid_opts()[3] != 0.0;
  o.mu_is = mu_is_opt();
  o.hyb_skip_m = static_cast<int32_t>(hybrid_opts()[4]);
  o.hyb_skip_lo = hybrid_opts()[5];
  o.hyb_skip_hi = hybrid_opts()[6];
  std::vector<double> v;
  try {
    rmc::backward_residual_s(*rmc::loaded_field, o, n, x, u, E, v);
  } catch (const std::exception& e) {
    set_errmsg(e.what());
    return OPENMC_E_UNASSIGNED;
  }
  std::copy(v.begin(), v.end(), out);
  return 0;
}

extern "C" int openmc_rmc_incident_nearpart(int64_t n, const double* x, const double* u,
  const double* E, int M, int reflect, double a_s, double a_f, const double* phi_cv, uint64_t seed,
  int slot, double chord_alpha, double* out)
{
  if (int err = prepare())
    return err;
  rmc::BackResOptions o;
  o.M = M; o.a_s = a_s; o.a_f = a_f; o.phi_cv = phi_cv; o.seed = seed; o.slot = slot;
  o.chord_alpha = chord_alpha;
  o.hyb_d = hybrid_opts()[2];
  o.hyb_t1 = hybrid_opts()[3] != 0.0;
  o.hyb_skip_m = static_cast<int32_t>(hybrid_opts()[4]);
  o.hyb_skip_lo = hybrid_opts()[5];
  o.hyb_skip_hi = hybrid_opts()[6];
  std::vector<double> v;
  try {
    rmc::incident_nearpart(*rmc::loaded_field, o, n, x, u, E, reflect, v);
  } catch (const std::exception& e) {
    set_errmsg(e.what());
    return OPENMC_E_UNASSIGNED;
  }
  std::copy(v.begin(), v.end(), out);
  return 0;
}

extern "C" int openmc_rmc_flight_expect(int32_t in, double k, const double* h, int G,
  const double* edges, int J, double rr_tau, double rr_p, uint64_t seed, double* out)
{
  auto* bi = rmc::bank_of(in);
  if (!bi)
    return OPENMC_E_INVALID_ID;
  if (int err = prepare())
    return err;
  try {
    rmc::FlightPropagator prop;
    prop.expect(*bi, k, h, G, edges, J, rr_tau, rr_p, seed, out);
  } catch (const std::exception& e) {
    set_errmsg(e.what());
    return OPENMC_E_UNASSIGNED;
  }
  return 0;
}

extern "C" int openmc_rmc_long_ray_get_tallies2(double* fce, double* fb, double* fr)
{
  auto& p = long_ray_store();
  for (size_t i = 0; i < p.tl_fce.size(); ++i) {
    fce[i] = p.tl_fce[i];
    fb[i] = p.tl_fb[i];
    fr[i] = p.tl_fr[i];
  }
  return 0;
}

extern "C" int openmc_rmc_long_ray_get_tallies3(double* ck)
{
  auto& p = long_ray_store();
  for (size_t i = 0; i < p.tl_ck.size(); ++i)
    ck[i] = p.tl_ck[i];
  return 0;
}

extern "C" int openmc_rmc_long_ray_get_tallies4(double* E, double* m0, double* m1, double* pf)
{
  auto& p = long_ray_store();
  for (size_t i = 0; i < p.tl_E.size(); ++i) {
    E[i] = p.tl_E[i];
    m0[i] = p.tl_m0[i];
    m1[i] = p.tl_m1[i];
    pf[i] = p.tl_pf[i];
  }
  return 0;
}

extern "C" int openmc_rmc_long_ray_set_qoi_lanes(int slot, int64_t R, int NL, const int* off, int G,
  const double* q)
{
  auto& v = openmc::rmc::qoi_lanes();
  if (R <= 0) {
    v.on = false;
    return 0;
  }
  v.slot = slot;
  v.R = R;
  v.NL = NL;
  v.off.assign(off, off + G + 1);
  v.q.assign(q, q + 2 * R * NL);
  v.on = true;
  return 0;
}

extern "C" int openmc_rmc_long_ray_get_qoi_lanes(double* I, double* ml0, double* ml1, int64_t* dims)
{
  auto& p = long_ray_store();
  dims[0] = static_cast<int64_t>(p.ql_I.size());
  dims[1] = static_cast<int64_t>(p.tl_ml0.size());
  if (I)
    std::copy(p.ql_I.begin(), p.ql_I.end(), I);
  if (ml0) {
    std::copy(p.tl_ml0.begin(), p.tl_ml0.end(), ml0);
    std::copy(p.tl_ml1.begin(), p.tl_ml1.end(), ml1);
  }
  return 0;
}

extern "C" int openmc_rmc_long_ray_set_gcl(int nc, int64_t R, const double* sig, const double* q)
{
  auto& v = openmc::rmc::geom_control();
  if (nc <= 0 || R <= 0) {
    v.on = false;
    return 0;
  }
  v.NC = nc;
  v.R = R;
  v.sig.assign(sig, sig + static_cast<size_t>(nc) * R);
  v.q.assign(q, q + static_cast<size_t>(nc) * R);
  v.on = true;
  return 0;
}

extern "C" int openmc_rmc_long_ray_gcl_only(int only)
{
  openmc::rmc::geom_control().only = only != 0;
  return 0;
}

extern "C" int openmc_rmc_long_ray_get_gcl_len(double* L, int64_t* dims)
{
  auto& p = long_ray_store();
  dims[0] = static_cast<int64_t>(p.gc_len.size());
  if (L)
    std::copy(p.gc_len.begin(), p.gc_len.end(), L);
  return 0;
}

extern "C" int openmc_rmc_long_ray_get_gcl(double* I, int64_t* dims)
{
  auto& p = long_ray_store();
  dims[0] = static_cast<int64_t>(p.gc_I.size());
  if (I)
    std::copy(p.gc_I.begin(), p.gc_I.end(), I);
  return 0;
}

extern "C" int openmc_rmc_prof_get(double* out)
{
  for (int i = 0; i < 16; ++i) {
    out[i] = openmc::rmc::prof().t[i];
    out[16 + i] = static_cast<double>(openmc::rmc::prof().n[i]);
  }
  return 0;
}

extern "C" int openmc_rmc_prof_reset()
{
  openmc::rmc::prof() = openmc::rmc::Prof {};
  return 0;
}

extern "C" int openmc_rmc_long_ray_set_qoi_k(int k)
{
  openmc::rmc::lr_qoi_K() = k;
  return 0;
}

extern "C" int openmc_rmc_resolve_current_on(int on)
{
  // 1: the current; 2: the current and the traceless second moment
  openmc::rmc::resolve_current_on() = on != 0;
  openmc::rmc::resolve_moment2_on() = on >= 2;
  return 0;
}

extern "C" int64_t openmc_rmc_resolve_current_size()
{
  return static_cast<int64_t>(openmc::rmc::resolve_current().size());
}

extern "C" int openmc_rmc_resolve_current_get(double* out)
{
  const auto& v = openmc::rmc::resolve_current();
  std::copy(v.begin(), v.end(), out);
  return 0;
}

extern "C" int openmc_rmc_long_ray_set_qoi_cdf(const double* cdf, int n)
{
  auto& v = openmc::rmc::lr_qoi_cdf();
  v.assign(cdf, cdf + (n > 0 ? n : 0));
  return 0;
}

extern "C" int openmc_rmc_long_ray_set_qoi_fissile(int on)
{
  openmc::rmc::lr_qoi_fissile() = on != 0;
  return 0;
}

extern "C" double openmc_rmc_long_ray_qoi_seconds(int reset)
{
  const double v = openmc::rmc::lr_qoi_seconds();
  if (reset)
    openmc::rmc::lr_qoi_seconds() = 0.0;
  return v;
}

extern "C" int openmc_rmc_long_ray_set_qoi_capture(const char* nuclide)
{
  if (!nuclide || !*nuclide) {
    openmc::rmc::lr_qoi_capture_nuclide() = -1;
    return 0;
  }
  auto it = openmc::data::nuclide_map.find(nuclide);
  if (it == openmc::data::nuclide_map.end())
    return -1;
  openmc::rmc::lr_qoi_capture_nuclide() = it->second;
  return 0;
}

static double* bellman_gate()
{
  static double g[3] = {0.0, 1e300, 0.0};
  return g;
}

static double** bellman_dump()
{
  static double* d[2] = {nullptr, nullptr};
  return d;
}

extern "C" int openmc_rmc_bellman_dump(double* h_raw, double* h_ctl)
{
  bellman_dump()[0] = h_raw;
  bellman_dump()[1] = h_ctl;
  return 0;
}

extern "C" int openmc_rmc_bellman_gate(double lo, double hi, int dir_mode)
{
  bellman_gate()[0] = lo;
  bellman_gate()[1] = hi;
  bellman_gate()[2] = dir_mode;
  return 0;
}

//! Analog histories with the martingale (Bellman) control, see
//! BellmanTables in flight.h. kst = [sum raw_k, sum raw_k^2, sum ctl_k,
//! sum ctl_k^2, segments]; stats as openmc_rmc_propagate_aux.
extern "C" int openmc_rmc_bellman(int32_t in, int64_t n, double k,
  uint64_t seed, int32_t out, int Q, int R, int NE, const double* E_edges,
  const int* region_q, const double* Vf, const double* U, double tau_max,
  int m_extra, int control, int learn, double* raw, double* ctl, double* kst,
  double* sum_f, double* sum_u, double* cnt_f, double* cnt_u, double* stats)
{
  auto* bi = rmc::bank_of(in);
  auto* bo = rmc::bank_of(out);
  if (!bi || !bo)
    return OPENMC_E_INVALID_ID;
  if (int err = prepare())
    return err;
  static rmc::BellmanTables bt;
  bt.Q = Q;
  bt.R = R;
  bt.NE = NE;
  bt.E_edges.assign(E_edges, E_edges + NE + 1);
  bt.region_q.assign(region_q, region_q + R);
  const size_t C = static_cast<size_t>(R) * NE * Q;
  bt.control = control != 0;
  bt.learn = learn != 0;
  if (bt.control) {
    bt.Vf.assign(Vf, Vf + C);
    bt.U.assign(U, U + C);
  }
  bt.tau_max = tau_max;
  bt.m_extra = m_extra;
  bt.h_raw = bellman_dump()[0];
  bt.h_ctl = bellman_dump()[1];
  bt.dir_mode = bellman_gate()[2] != 0.0;
  bt.gate_lo = bellman_gate()[0];
  bt.gate_hi = bellman_gate()[1];
  bt.reset_outputs();
  rmc::FlightPropagator prop;
  auto st = prop.bellman(*bi, n, k, seed, *bo, bt);
  std::copy(bt.raw.begin(), bt.raw.end(), raw);
  std::copy(bt.ctl.begin(), bt.ctl.end(), ctl);
  kst[0] = bt.raw_k;
  kst[1] = bt.raw_k2;
  kst[2] = bt.ctl_k;
  kst[3] = bt.ctl_k2;
  kst[4] = static_cast<double>(bt.n_segments);
  kst[5] = bt.src_k;
  kst[6] = bt.src_k2;
  if (bt.learn) {
    std::copy(bt.sum_f.begin(), bt.sum_f.end(), sum_f);
    std::copy(bt.sum_u.begin(), bt.sum_u.end(), sum_u);
    std::copy(bt.cnt_f.begin(), bt.cnt_f.end(), cnt_f);
    std::copy(bt.cnt_u.begin(), bt.cnt_u.end(), cnt_u);
  }
  stats[0] = st.flights;
  stats[1] = st.leaked;
  stats[2] = st.captured;
  stats[3] = st.scattered;
  stats[4] = st.fissions;
  stats[5] = st.W_abs;
  stats[6] = st.collisions;
  return 0;
}

//==============================================================================
// Cone correction of the control (cone.h)
//==============================================================================

extern "C" int openmc_rmc_cone_build(int32_t fuel_mat, double R, double lam, double E_lo, double E_hi,
  int NE, int nr, int nz, int nps, int nphi, int nwin_heavy, int nwin_light, const double* fine_edges,
  int nf, const double* qf, const double* pb, const int* reg_fuel, int64_t n_regions,
  const double* region_w, int n_fuel, double sqrtkT, double density_mult)
{
  if (int err = prepare())
    return err;
  rmc::cone_build(fuel_mat, R, lam, E_lo, E_hi, NE, nr, nz, nps, nphi, nwin_heavy, nwin_light, fine_edges,
    nf, qf, pb, reg_fuel, n_regions, region_w, n_fuel, sqrtkT, density_mult);
  return 0;
}

extern "C" int openmc_rmc_cone_set(int on, double lam)
{
  auto& t = rmc::cone_table();
  if (on && t.T.empty())
    return OPENMC_E_INVALID_ARGUMENT;
  t.on = on != 0;
  t.lam = lam;
  return 0;
}

//! C at points (region by a one-segment trace)
extern "C" int openmc_rmc_cone_eval(int64_t n, const double* x, const double* u, const double* E, double* out)
{
  if (int err = prepare())
    return err;
  if (!rmc::loaded_field)
    return OPENMC_E_INVALID_ARGUMENT;
  rmc::CharacteristicTracer tr(*rmc::loaded_field);
  rmc::SegmentList ch;
  const auto& t = rmc::cone_table();
  for (int64_t i = 0; i < n; ++i) {
    Position p {x[3 * i], x[3 * i + 1], x[3 * i + 2]};
    Direction d {u[3 * i], u[3 * i + 1], u[3 * i + 2]};
    tr.begin(p, d);
    tr.extend(1, ch);
    out[i] = (ch.size() && ch.region[0] >= 0) ? t.eval(p, d, E[i], ch.region[0]) : 0.0;
  }
  return 0;
}

extern "C" int openmc_rmc_cone_first_flight(int64_t n, uint64_t seed, double zh, double tau_max, double* out)
{
  if (int err = prepare())
    return err;
  vector<double> v;
  rmc::cone_first_flight(n, seed, zh, tau_max, v);
  std::copy(v.begin(), v.end(), out);
  return 0;
}

//! First-moment part of the correction (cone.h): q1 [3][R][nb], edges [nb + 1], V [R]
extern "C" int openmc_rmc_cone_p1_set(int on, int64_t R, int nb, const double* q1, const double* edges,
  const double* V, double lam, const double* q2)
{
  if (int err = prepare())
    return err;
  rmc::cone_p1_set(on != 0, R, nb, q1, edges, V, lam, q2);
  return 0;
}

extern "C" int openmc_rmc_p1_first_flight(int64_t n, uint64_t seed, double tau_max, double* out)
{
  if (int err = prepare())
    return err;
  vector<double> v;
  rmc::p1_first_flight(n, seed, tau_max, v);
  std::copy(v.begin(), v.end(), out);
  return 0;
}

//! fission births of the first-moment part (cone.h); the arrays are kept
//! until the next call: openmc_rmc_p1_births_get copies them
static std::vector<double> p1b_x, p1b_E, p1b_u, p1b_w;
extern "C" int64_t openmc_rmc_p1_fission_births(int64_t n, uint64_t seed, double k, double tau_max)
{
  if (int err = prepare())
    return -1;
  rmc::p1_fission_births(n, seed, k, tau_max, p1b_x, p1b_E, p1b_u, p1b_w);
  return static_cast<int64_t>(p1b_w.size());
}

extern "C" int openmc_rmc_p1_births_get(double* x, double* E, double* u, double* w)
{
  std::copy(p1b_x.begin(), p1b_x.end(), x);
  std::copy(p1b_E.begin(), p1b_E.end(), E);
  std::copy(p1b_u.begin(), p1b_u.end(), u);
  std::copy(p1b_w.begin(), p1b_w.end(), w);
  return 0;
}

extern "C" int openmc_rmc_cone_shape(int* dims)
{
  const auto& t = rmc::cone_table();
  dims[0] = t.NE;
  dims[1] = t.nr;
  dims[2] = t.nz;
  dims[3] = t.nps;
  dims[4] = t.n_fuel;
  return 0;
}

//! copy the table out (get != 0) or in (get == 0; the table must have been
//! built with the same shape, or shape the arrays: dims as cone_shape)
extern "C" int openmc_rmc_cone_tables(int get, float* T, float* S)
{
  auto& t = rmc::cone_table();
  if (get) {
    std::copy(t.T.begin(), t.T.end(), T);
    std::copy(t.S.begin(), t.S.end(), S);
  } else {
    std::copy(T, T + t.T.size(), t.T.begin());
    std::copy(S, S + t.S.size(), t.S.begin());
  }
  return 0;
}

extern "C" int openmc_rmc_lmodel_build(double P, double R, double tau_cut, int Mg, int32_t fuel_mat,
  int32_t mod_mat, const double* fe, int nf, const double* qf, const double* qg, const double* pb,
  const double* Ex, int64_t nx, const double* stf, const double* stg, int n_nuc, const int* nuc,
  const double* sel)
{
  auto& m = rmc::lattice_model();
  m = rmc::LatticeModel();
  m.P = P;
  m.R = R;
  m.tau_cut = tau_cut;
  m.Mg = Mg;
  m.fuel_mat = fuel_mat;
  m.mod_mat = mod_mat;
  m.fe.assign(fe, fe + nf + 1);
  m.qf.assign(qf, qf + nf);
  m.qg.assign(qg, qg + nf);
  m.pb.assign(pb, pb + nf);
  m.Ex.assign(Ex, Ex + nx);
  m.stf.assign(stf, stf + nx);
  m.stg.assign(stg, stg + nx);
  m.nuc.assign(nuc, nuc + n_nuc);
  m.sel.resize(n_nuc);
  for (int k = 0; k < n_nuc; ++k)
    m.sel[k].assign(sel + static_cast<size_t>(k) * nx, sel + static_cast<size_t>(k + 1) * nx);
  m.index();
  m.on = true;
  return 0;
}

extern "C" int openmc_rmc_lmodel_set(int on, int Mg, double tau_cut)
{
  auto& m = rmc::lattice_model();
  if (on && m.Ex.empty())
    return OPENMC_E_INVALID_ARGUMENT;
  m.on = on != 0;
  if (Mg > 0)
    m.Mg = Mg;
  if (tau_cut > 0)
    m.tau_cut = tau_cut;
  return 0;
}

extern "C" int openmc_rmc_lmodel_psi(int64_t n, const double* x, const double* u, const double* E, double* out)
{
  const auto& m = rmc::lattice_model();
  for (int64_t i = 0; i < n; ++i)
    out[i] = m.psi({x[3 * i], x[3 * i + 1], x[3 * i + 2]}, {u[3 * i], u[3 * i + 1], u[3 * i + 2]}, E[i]);
  return 0;
}

extern "C" int openmc_rmc_lmodel_kpsi(int64_t n, const double* x, const double* u, const double* E, int Mg,
  uint64_t seed, double* out)
{
  const auto& m = rmc::lattice_model();
  for (int64_t i = 0; i < n; ++i) {
    uint64_t s = future_seed(static_cast<uint64_t>(i) * 7919ULL + 3, seed);
    out[i] = m.kpsi({x[3 * i], x[3 * i + 1], x[3 * i + 2]}, {u[3 * i], u[3 * i + 1], u[3 * i + 2]}, E[i], Mg, &s);
  }
  return 0;
}

extern "C" int openmc_rmc_ev_first_flight(int32_t in, double rr_tau, double rr_p,
  uint64_t seed, double* out)
{
  auto* bi = rmc::bank_of(in);
  if (!bi || !rmc::loaded_field)
    return -1;
  rmc::FlightPropagator prop;
  prop.ev_first_flight(*bi, rr_tau, rr_p, seed, out);
  return 0;
}

extern "C" int openmc_rmc_vr_trace_set(int64_t R, int G, const double* qdag, int n_mat,
  const double* st, const double* H, const double* edges, double tau_max)
{
  openmc::rmc::set_vr_trace(R, G, qdag, n_mat, st, H, edges, tau_max);
  return 0;
}

extern "C" int openmc_rmc_lane_line_set(int slot, int64_t R, int NL, const int* off, int G,
  const double* phid, int nF, const double* fine, const int* gof, int n_mat, int Lmax, const double* P,
  double scale, double tau_rr, double rr_p)
{
  if (R <= 0) {
    openmc::rmc::lane_line_off();
    return 0;
  }
  openmc::rmc::set_lane_line(slot, R, NL, off, G, phid, nF, fine, gof, n_mat, Lmax, P, scale, tau_rr, rr_p);
  return 0;
}

extern "C" int openmc_rmc_lane_flat_set(const double* u, int64_t n)
{
  openmc::rmc::set_lane_flat(u, n);
  return 0;
}

extern "C" int openmc_rmc_vr_trace_u(int64_t n, const double* r, const double* u,
  const double* E, double* out)
{
  for (int64_t i = 0; i < n; ++i)
    out[i] = openmc::rmc::vr_trace_u({r[3 * i], r[3 * i + 1], r[3 * i + 2]},
      {u[3 * i], u[3 * i + 1], u[3 * i + 2]}, E[i]);
  return 0;
}

extern "C" int openmc_rmc_flight_expect_trace(int32_t in, double k, int M, int J,
  uint64_t seed, double* out_u, double* out_e)
{
  auto* bi = rmc::bank_of(in);
  if (!bi)
    return OPENMC_E_INVALID_ID;
  if (int err = prepare())
    return err;
  try {
    rmc::FlightPropagator prop;
    prop.expect_trace(*bi, k, M, J, seed, out_u, out_e);
  } catch (const std::exception& e) {
    set_errmsg(e.what());
    return OPENMC_E_UNASSIGNED;
  }
  return 0;
}

extern "C" int openmc_rmc_set_expect_mode(int p1, int tally)
{
  openmc::rmc::set_expect_mode(p1, tally);
  return 0;
}

extern "C" int openmc_rmc_flight_expect_multi(int32_t in, double k, const double* h, int G, int C,
  const double* edges, int J, double rr_tau, double rr_p, uint64_t seed, double* out,
  const int32_t* qmap, int Q, double* out_tally)
{
  auto* bi = rmc::bank_of(in);
  if (!bi)
    return OPENMC_E_INVALID_ID;
  if (int err = prepare())
    return err;
  try {
    rmc::FlightPropagator prop;
    prop.expect_multi(*bi, k, h, G, C, edges, J, rr_tau, rr_p, seed, out, qmap, Q, out_tally);
  } catch (const std::exception& e) {
    set_errmsg(e.what());
    return OPENMC_E_UNASSIGNED;
  }
  return 0;
}

//! The row (lattice scaling): n pins of pitch P along x from x0 (n = 1: off).
//! The fast pin path must be on, and P its cell width.
extern "C" int openmc_rmc_set_row(int n, double P, double x0)
{
  const auto& fp = rmc::fast_pin();
  if (n > 1 && (!fp.on || std::abs(fp.x1 - fp.x0 - P) > 1e-9 * P || std::abs(fp.x0 - x0) > 1e-9 * P)) {
    set_errmsg("RMC set_row: the row needs the fast pin path with x0 and pitch P equal to its cell.");
    return OPENMC_E_INVALID_ARGUMENT;
  }
  rmc::row() = {n > 1 ? n : 1, P, x0};
  return 0;
}

extern "C" int openmc_rmc_row_n() { return rmc::row().n; }

//! The last propagate_aux() call's per-pin expected-value tallies:
//! ev [n_pin * R], x [n_pin * R * NX] (either may be null)
extern "C" int openmc_rmc_pin_tallies(double* ev, double* x)
{
  if (ev)
    std::copy(last_aux.pin_nf_ev.begin(), last_aux.pin_nf_ev.end(), ev);
  if (x)
    std::copy(last_aux.pin_x_ev.begin(), last_aux.pin_x_ev.end(), x);
  return 0;
}

//! Exact balancing: the coarse cells of the children's expected nets
//! (ChildCells). edges [NE + 1] ascending, mclass [n_materials]; NE = 0 turns it off
extern "C" int openmc_rmc_set_child_cells(int NE, const double* edges, int n_mat, const int* mclass)
{
  auto& c = rmc::child_cells();
  c.on = NE > 0;
  c.edges.clear();
  c.mclass.clear();
  c.rclass.clear();
  c.M = 1;
  if (!c.on)
    return 0;
  if (n_mat != static_cast<int>(model::materials.size()))
    return OPENMC_E_INVALID_SIZE;
  c.edges.assign(edges, edges + NE + 1);
  c.mclass.assign(mclass, mclass + n_mat);
  c.M = 1 + *std::max_element(c.mclass.begin(), c.mclass.end());
  return 0;
}

//! After set_child_cells: the class of every field region in place of the materials'
extern "C" int openmc_rmc_set_child_regions(int64_t n, const int* rclass)
{
  auto& c = rmc::child_cells();
  if (!c.on || !rmc::loaded_field || n != rmc::loaded_field->n_regions())
    return OPENMC_E_INVALID_SIZE;
  c.rclass.assign(rclass, rclass + n);
  c.M = 1 + *std::max_element(c.rclass.begin(), c.rclass.end());
  return 0;
}

//! Coarse cells of the last cone_first_flight() (flight.h, cone_cells); returns the number of entries
extern "C" int openmc_rmc_get_cone_cells(int n, double* out)
{
  const auto& v = rmc::cone_cells();
  std::copy(v.begin(), v.begin() + std::min<size_t>(v.size(), std::max(n, 0)), out);
  return static_cast<int>(v.size());
}

//! Expected child cells of the last propagate_aux() call,
//! [pin][class][NE + 1]; returns the number of entries (copied up to n)
extern "C" int openmc_rmc_set_flight_once(int on)
{
  rmc::flight_once() = on != 0;
  return 0;
}

extern "C" int openmc_rmc_get_child_cells(int n, double* out)
{
  const auto& v = last_aux.child_cells;
  std::copy(v.begin(), v.begin() + std::min<size_t>(v.size(), std::max(n, 0)), out);
  return static_cast<int>(v.size());
}
