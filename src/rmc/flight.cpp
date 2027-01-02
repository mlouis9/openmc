#include "openmc/rmc/flight.h"
#include "openmc/rmc/tracer.h"
#include "openmc/rmc/capi.h"
#include "openmc/rmc/field.h"
#include "openmc/rmc/forward.h"
#include "openmc/rmc/production.h"
#include "openmc/rmc/prof.h"
#include "openmc/rmc/residual.h"
#include "openmc/rmc/responses.h"

#include <algorithm>
#include <cmath>
#include <memory>

#include <fmt/format.h>

#include "openmc/cell.h"
#include "openmc/constants.h"
#include "openmc/error.h"
#include "openmc/geometry.h"
#include "openmc/material.h"
#include "openmc/nuclide.h"
#include "openmc/physics.h"
#include "openmc/random_lcg.h"
#include "openmc/reaction.h"

namespace openmc {
namespace rmc {

// Conditional expectation of the bank's expected-value path tally over the
// part of each site's direction that its weight does not depend on: the
// azimuth about the incident direction of a scattering child (mode 1), or
// the whole sphere for an isotropic birth (mode 2); mode 0 keeps the site's
// own direction. Set per bank entry before propagate().
struct EvRb {
  int M {1};
  vector<double> ru;
  vector<int8_t> mode;
};
EvRb& ev_rb()
{
  static EvRb r;
  return r;
}

vector<int8_t>& ff_skip()
{
  static vector<int8_t> v;
  return v;
}

double SignedBank::abs_weight() const
{
  double s = 0.0;
  for (double v : w)
    s += std::abs(v);
  return s;
}

double SignedBank::weight(Tag t) const
{
  double s = 0.0;
  for (int64_t i = 0; i < size(); ++i)
    if (tag[i] == static_cast<int>(t))
      s += w[i];
  return s;
}

void FlightTally::reset()
{
  flux.assign(materials.size() * (E_edges.size() - 1), 0.0);
}

FlightPropagator::FlightPropagator() {}

bool& flight_systematic()
{
  static bool v = false;
  return v;
}

bool& flight_once()
{
  static bool v = false;
  return v;
}

ChildCells& child_cells()
{
  static ChildCells c;
  return c;
}

vector<double>& cone_cells()
{
  static vector<double> v;
  return v;
}

//! Expected cell content of the child of one collision at the probe's state
//! (energy E, material m, eigenvalue k), per unit incoming weight:
//! q[b] scattering into energy bin b, q[NE] nu-fission / k. Elastic
//! scattering is the only scattering accounted for (the evaluable laws).
void collision_cells(XsProbe& probe, int32_t m, double E, double k, const ChildCells& cc, double* q)
{
  const int NE = cc.NE();
  std::fill(q, q + NE + 1, 0.0);
  const Particle& p = probe.particle();
  const auto& xs = p.macro_xs();
  if (!(xs.total > 0.0))
    return;
  const auto& mat = *model::materials[m];
  const double f = probe.density_mult() / xs.total;
  const int top = static_cast<int>(std::upper_bound(cc.edges.begin(), cc.edges.end(), E) - cc.edges.begin()) - 1;
  for (int j = 0; j < static_cast<int>(mat.nuclide_.size()); ++j) {
    const int in = mat.nuclide_[j];
    const auto& mic = p.neutron_xs(in);
    const double ps = f * mat.atom_density(j) * (mic.total - mic.absorption);
    q[NE] += f * mat.atom_density(j) * mic.nu_fission / k;
    if (!(ps > 0.0) || top < 0)
      continue;
    const double A = data::nuclides[in]->awr_;
    const double lo = E * std::pow((A - 1.0) / (A + 1.0), 2);
    double above = 1.0;   // probability of an outgoing energy below edges[b + 1]
    for (int b = std::min(top, NE - 1); b >= 0; --b) {
      const double below = cc.edges[b] > lo ? elastic_below(in, E, cc.edges[b]) : 0.0;
      q[b] += ps * (above - below);
      above = below;
      if (!(below > 0.0))
        break;
    }
  }
}

TwinSpec& twin()
{
  static TwinSpec t;
  return t;
}

std::vector<uint64_t>& flight_keys()
{
  // lineage keys of the bank's particles (correlated-statepoint runs): when
  // the vector has one key per bank particle and every particle flies once,
  // a flight's random streams are seeded by its parent's key instead of its
  // position in the bank, so that a particle keeps its random numbers when
  // the bank's other weights change
  static std::vector<uint64_t> v;
  return v;
}

Completion& completion()
{
  static Completion c;
  return c;
}

FlightPropagator::Collision FlightPropagator::collide(
  Direction u, double k, uint64_t* seed)
{
  Collision c;
  Particle& p = probe_.scratch();
  const double E_in = probe_.E();
  p.u() = u;
  p.E() = E_in;
  p.wgt() = 1.0;
  p.stream() = STREAM_TRACKING;
  p.seeds(STREAM_TRACKING) = *seed;
  p.local_secondary_bank().clear();
  p.n_secondaries() = 0;

  // Nuclide by Sigma_t,m / Sigma_t, as sample_nuclide()
  int i_nuc = sample_nuclide(p);
  c.nuclide = i_nuc;
  const auto& micro = p.neutron_xs(i_nuc);
  const Nuclide& nuc = *data::nuclides[i_nuc];
  double xi = prn(p.current_seed()) * micro.total;
  double sigma_s = micro.total - micro.absorption;
  if (xi < sigma_s) {
    // Scatter: OpenMC's own scatter() (elastic, S(alpha,beta), inelastic)
    size_t before = p.local_secondary_bank().size();
    scatter(p, i_nuc);
    size_t copies = p.local_secondary_bank().size() - before;
    c.kind = 1;
    c.mt = p.event_mt();
    c.factor = p.wgt() * (1.0 + static_cast<double>(copies));
    c.E = p.E();
    c.u = p.u();
    // OpenMC kills a neutron that the collision leaves below the energy
    // cutoff: the outcome is a loss of weight factor (kind 3)
    if (c.E < neutron_cutoff())
      c.kind = 3;
  } else if (nuc.fissionable_ &&
             prn(p.current_seed()) * micro.absorption < micro.fission) {
    // Fission: one neutron, weight nu / k with OpenMC's tabulated
    // nu-fission, as create_fission_sites() uses
    const Reaction& rx = sample_fission(i_nuc, p);
    SourceSite site;
    sample_fission_neutron(i_nuc, rx, &site, p);
    c.kind = 2;
    c.mt = rx.mt_;
    c.factor = micro.nu_fission / micro.fission / k;
    c.E = site.E;
    c.u = site.u;
  }
  *seed = p.seeds(STREAM_TRACKING);
  p.local_secondary_bank().clear();
  p.n_secondaries() = 0;
  p.E() = E_in;
  return c;
}

// Response atlas (patch 0101): expected-value reaction rates of several
// nuclides by field region along every flight of a history-mode propagation
// (the laboratory's per-state importance, gates/atlas.py). kind 0 fission,
// 1 capture (absorption - fission), 2 macroscopic nu-fission (nuclide -1).
struct Atlas {
  vector<int> nuc, kind;
  vector<double> acc;          // [response][region]
  vector<vector<double>> N;    // [material][response] atom density
  int64_t R {0};
  double rr_tau {2.0}, rr_p {0.5};
  int mode {0};               // 0 expected value along flights, 1 collision estimator,
                              // 2 expected value for nuclide rates and collision for nu-fission
  // per-site accumulation over the fuel regions: [site][response][fuel index]
  bool per_site {false};
  vector<int> fpos;
  int Qf {0};
  vector<double> acc_site;
  int64_t cur {0};
  bool on() const { return !kind.empty(); }
};
Atlas& atlas()
{
  static Atlas a;
  return a;
}

FlightStats FlightPropagator::propagate(const SignedBank& in, int64_t n,
  double k, uint64_t seed, SignedBank& out, FlightTally* tally,
  FlightAux* aux, bool history)
{
  ProfScope prof_fl(4);
  const bool region_tally =
    aux && !aux->region_fission.empty() && loaded_field;
  FlightStats st;
  const int64_t m = in.size();
  if (m == 0 || n <= 0)
    return st;

  // Cumulative |w| for parent selection; with an analog completion region
  // its sites are drawn imp times more often (importance g_i, each flight
  // then carries sign (c / n) / g_i: exact)
  const Completion comp = completion();
  const bool comp_on = comp.E_c > 0.0;
  auto g_of = [&](double E) { return (comp_on && E < comp.E_c) ? comp.imp : 1.0; };
  vector<double> cdf(m);
  double c = 0.0, wabs = 0.0;
  for (int64_t i = 0; i < m; ++i) {
    c += std::abs(in.w[i]) * g_of(in.E[i]);
    wabs += std::abs(in.w[i]);
    cdf[i] = c;
  }
  st.W_abs = wabs;
  if (!(c > 0.0))
    return st;
  const double unit = c / n;
  const bool comp_tally = comp_on && region_tally && !aux->region_nf_comp.empty();
  const int n_E = tally && tally->active() ? tally->E_edges.size() - 1 : 0;
  const bool sys = flight_systematic();
  const bool once = flight_once() && n == m;
  double u_sys = 0.0;
  if (sys) {
    uint64_t s0 = future_seed(424242ULL, seed);
    u_sys = prn(&s0);
  }
  const bool rec = aux != nullptr;
  // Track-length and expected-value estimates of the regional nu-fission,
  // computed after the flight along its straight path (no random numbers
  // of the flight's own stream are used)
  const bool path_tally = region_tally && !aux->region_nf_ev.empty();
  CharacteristicTracer* ptr = nullptr;
  std::unique_ptr<CharacteristicTracer> ptr_own;
  SegmentList pchunk;
  if (path_tally) {
    ptr_own = std::make_unique<CharacteristicTracer>(*loaded_field);
    ptr = ptr_own.get();
  }
  const bool ev0_on = path_tally && !aux->region_nf_ev0.empty();
  Atlas& atl = atlas();
  // every flight of a history-mode propagation, or the one flight of each site otherwise
  const bool atlas_on = atl.on() && loaded_field && atl.R == loaded_field->n_regions();
  std::unique_ptr<CharacteristicTracer> atr;
  SegmentList ach;
  vector<double> atl_x;
  if (atlas_on) {
    atr = std::make_unique<CharacteristicTracer>(*loaded_field);
    atl_x.resize(8 * atl.kind.size());
    if (atl.per_site)
      atl.acc_site.assign(static_cast<size_t>(m) * atl.kind.size() * atl.Qf, 0.0);
  }
  auto atlas_path = [&](Position r0, Direction u0, double E, double wgt, double path, uint64_t sseed) {
    const int K = static_cast<int>(atl.kind.size());
    uint64_t sr = sseed;
    double tau = 0.0, wrr = 1.0, s_done = 0.0, next_cp = atl.rr_tau;
    int32_t cm[8];
    double cskT[8], cdm[8], csig[8];
    int ncache = 0;
    atr->begin(r0, u0);
    bool alive = true;
    while (alive) {
      atr->extend(64, ach);
      if (ach.size() == 0)
        break;
      for (int j = 0; j < ach.size() && alive; ++j) {
        const double l = ach.length[j];
        const int64_t reg = ach.region[j];
        const int32_t mt_ = ach.material[j];
        double sig = 0.0;
        const double* xr = nullptr;
        if (mt_ != MATERIAL_VOID) {
          const double skT = ach.sqrtkT[j], dmu = ach.density_mult[j];
          int hit = -1;
          for (int q = 0; q < ncache; ++q)
            if (cm[q] == mt_ && cskT[q] == skT && cdm[q] == dmu) {
              hit = q;
              break;
            }
          if (hit < 0) {
            hit = ncache < 8 ? ncache++ : 7;
            cm[hit] = mt_;
            cskT[hit] = skT;
            cdm[hit] = dmu;
            csig[hit] = probe_.total(mt_, E, skT, dmu);
            for (int k = 0; k < K; ++k) {
              double x = 0.0;
              if (atl.kind[k] == 2)
                x = probe_.particle().macro_xs().nu_fission;
              else if (atl.kind[k] == 3)
                x = probe_.particle().macro_xs().absorption;
              else {
                const double Nk = mt_ < static_cast<int32_t>(atl.N.size()) ? atl.N[mt_][k] : 0.0;
                if (Nk > 0.0) {
                  const auto& mx = probe_.particle().neutron_xs(atl.nuc[k]);
                  x = dmu * Nk * (atl.kind[k] == 0 ? mx.fission : mx.absorption - mx.fission);
                }
              }
              atl_x[hit * K + k] = x;
            }
          }
          sig = csig[hit];
          xr = &atl_x[hit * K];
        }
        if (reg >= 0 && xr) {
          const double ex = sig > 0.0 ? -std::expm1(-sig * l) / sig : l;
          const double f = wgt * wrr * std::exp(-tau) * ex;
          for (int k = 0; k < K; ++k)
            if (xr[k] != 0.0 && !(atl.mode == 2 && atl.kind[k] >= 2)) {
              if (atl.per_site) {
                const int qf = atl.fpos[reg];
                if (qf >= 0)
                  atl.acc_site[(atl.cur * K + k) * atl.Qf + qf] += f * xr[k];
              } else
                atl.acc[k * atl.R + reg] += f * xr[k];
            }
        }
        s_done += l;
        tau += sig * l;
        while (tau >= next_cp) {
          if (s_done >= path && prn(&sr) >= atl.rr_p) {
            alive = false;
            break;
          }
          if (s_done >= path)
            wrr /= atl.rr_p;
          next_cp += atl.rr_tau;
        }
      }
      if (ach.ends_in_vacuum)
        break;
    }
  };
  const TwinSpec& tw = twin();
  const bool tw_on = tw.on && rec && static_cast<int64_t>(tw.ratio_r.size()) == m &&
                     static_cast<int64_t>(tw.ratio_t.size()) == m;
  double tw_wr = 1.0, tw_wt = 0.0;
  const int NX = path_tally ? responses().size() : 0;
  const bool rx_on = NX > 0 && aux->region_x_ev.size() == aux->region_nf_ev.size() * NX;
  vector<double> xc_rx;
  // the row: bank sites carry row positions; flights cross the cell's x
  // faces into the neighbouring pins (row_cross) and reflect at the row's ends
  const bool rw = row_mode();
  const int64_t R_ = path_tally ? static_cast<int64_t>(aux->region_nf_ev.size()) : 0;
  const bool pin_ev = rw && path_tally &&
                      static_cast<int64_t>(aux->pin_nf_ev.size()) == R_ * row().n;
  const bool pin_rx = pin_ev && rx_on && aux->pin_x_ev.size() == aux->pin_nf_ev.size() * NX;
  if (rw && tw.on)
    fatal_error("RMC flight: the twin is not available in the row.");
  if (tw_on) {
    aux->f_dt.clear();
    aux->f_pt.clear();
    aux->f_at.clear();
    aux->f_x.clear();
    aux->f_nuc.clear();
    if (path_tally)
      aux->region_nf_ev_t.assign(aux->region_nf_ev.size(), 0.0);
    if (rx_on)
      aux->region_x_ev_t.assign(aux->region_x_ev.size(), 0.0);
  }
  const ChildCells& cc = child_cells();
  const int NQ = cc.on ? cc.NE() + 1 : 0;
  const bool cc_on = path_tally && cc.on && NQ > 1 &&
                     static_cast<int64_t>(aux->child_cells.size()) ==
                       static_cast<int64_t>(rw ? row().n : 1) * cc.M * NQ;
  vector<double> xc_q(8 * static_cast<size_t>(std::max(NQ, 1)), 0.0);
  auto path_scores = [&](Position r0, Direction u0, double E, double wgt,
                       double path, uint64_t sseed, double w0) {
    ProfScope prof_ps(5);
    uint64_t sr = sseed;
    double tau = 0.0, wrr = 1.0, s_done = 0.0, tau_t = 0.0;
    double next_cp = aux->ev_rr_tau;
    int32_t xc_mat[8];
    double xc_skT[8], xc_dm[8], xc_sig[8], xc_nsf[8], xc_dst[8], xc_dnsf[8];
    xc_rx.assign(8 * static_cast<size_t>(NX), 0.0);
    int n_xc = 0;
    ptr->begin(r0, u0);
    bool alive = true;
    while (alive) {
      ptr->extend(64, pchunk);
      if (pchunk.size() == 0)
        break;
      for (int j = 0; j < pchunk.size() && alive; ++j) {
        const double l = pchunk.length[j];
        const int64_t reg = pchunk.region[j];
        const int32_t mt_ = pchunk.material[j];
        double sig = 0.0, nsf = 0.0, dst = 0.0, dnsf = 0.0;
        const double* rx = nullptr;
        if (mt_ != MATERIAL_VOID) {
          // The energy is fixed along the path, so the cross sections depend
          // only on the segment's material state: a few cached entries
          const double skT = pchunk.sqrtkT[j], dmu = pchunk.density_mult[j];
          int hit = -1;
          for (int q = 0; q < n_xc; ++q)
            if (xc_mat[q] == mt_ && xc_skT[q] == skT && xc_dm[q] == dmu) {
              hit = q;
              break;
            }
          if (hit < 0) {
            sig = probe_.total(mt_, E, skT, dmu);
            // QOI response: nu-fission, or one nuclide's capture (lr_qoi_capture)
            nsf = lr_qoi_capture_nuclide() >= 0 ? qoi_capture_macro(probe_, mt_, dmu)
                                                : probe_.particle().macro_xs().nu_fission;
            hit = n_xc < 8 ? n_xc++ : 7;
            xc_mat[hit] = mt_;
            xc_skT[hit] = skT;
            xc_dm[hit] = dmu;
            xc_sig[hit] = sig;
            xc_nsf[hit] = nsf;
            xc_dst[hit] = xc_dnsf[hit] = 0.0;
            if (tw_on && mt_ == tw.mat) {
              xc_dst[hit] = dmu * tw.dsig(probe_.particle(), 0);
              xc_dnsf[hit] = dmu * tw.dsig(probe_.particle(), 1);
            }
            if (NX > 0)
              response_values(probe_, mt_, &xc_rx[hit * NX]);
            if (cc_on)
              collision_cells(probe_, mt_, E, k, cc, &xc_q[hit * NQ]);
          } else {
            sig = xc_sig[hit];
            nsf = xc_nsf[hit];
          }
          if (cc_on && wgt != 0.0 && sig > 0.0) {
            const double pc = wgt * wrr * std::exp(-tau) * -std::expm1(-sig * l);
            const int64_t o = cc.rclass.empty()
                                ? ((rw ? static_cast<int64_t>(row_pin(pchunk.start[j].x, pchunk.direction[j].x)) : 0) *
                                      cc.M + cc.mclass[mt_]) * NQ
                                : static_cast<int64_t>(reg >= 0 ? cc.rclass[reg] : 0) * NQ;
            const double* qh = &xc_q[hit * NQ];
            for (int b = 0; b < NQ; ++b)
              if (qh[b] != 0.0)
                aux->child_cells[o + b] += pc * qh[b];
          }
          dst = xc_dst[hit];
          dnsf = xc_dnsf[hit];
          rx = NX > 0 ? &xc_rx[hit * NX] : nullptr;
        }
        if (reg >= 0 && nsf > 0.0) {
          // track length up to the realized collision
          const double ltl = std::min(l, std::max(0.0, path - s_done));
          if (ltl > 0.0)
            aux->region_nf_tl[reg] += wgt * nsf * ltl;
          // expected value: int exp(-tau) ds over the segment
          const double ex = sig > 0.0 ? -std::expm1(-sig * l) / sig : l;
          const double evc = wrr * nsf * std::exp(-tau) * ex;
          if (tw_on) {
            const double sgt = sig + dst;
            const double ext = sgt > 0.0 ? -std::expm1(-sgt * l) / sgt : l;
            aux->region_nf_ev[reg] += wgt * tw_wr * evc;
            const double evt = wgt * tw_wt * wrr * std::exp(-tau_t) * ext;
            aux->region_nf_ev_t[reg] += evt * (nsf + dnsf);
            if (rx_on && rx) {
              const double evr = wgt * tw_wr * wrr * std::exp(-tau) * ex;
              for (int x = 0; x < NX; ++x) {
                aux->region_x_ev[reg * NX + x] += evr * rx[x];
                aux->region_x_ev_t[reg * NX + x] += evt * rx[x];
              }
            }
          } else {
            aux->region_nf_ev[reg] += wgt * evc;
            const int64_t pr = pin_ev ? row_pin(pchunk.start[j].x, pchunk.direction[j].x) * R_ + reg : -1;
            if (pin_ev)
              aux->pin_nf_ev[pr] += wgt * evc;
            if (rx_on && rx) {
              const double evr = wgt * wrr * std::exp(-tau) * ex;
              for (int x = 0; x < NX; ++x)
                aux->region_x_ev[reg * NX + x] += evr * rx[x];
              if (pin_rx)
                for (int x = 0; x < NX; ++x)
                  aux->pin_x_ev[pr * NX + x] += evr * rx[x];
            }
          }
          if (ev0_on && w0 != 0.0)
            aux->region_nf_ev0[reg] += w0 * evc;
        }
        s_done += l;
        tau += sig * l;
        tau_t += (sig + dst) * l;
        while (tau >= next_cp) {
          if (s_done >= path && prn(&sr) >= aux->ev_rr_p) {
            alive = false;
            break;
          }
          if (s_done >= path)
            wrr /= aux->ev_rr_p;
          next_cp += aux->ev_rr_tau;
        }
      }
      if (pchunk.ends_in_vacuum)
        break;
    }
  };
  // the expected-value tally of one bank site: its own direction, or M
  // directions that share the conditional law of the site's direction
  const EvRb& rb = ev_rb();
  const bool rb_on = path_tally && rb.M > 1 && static_cast<int64_t>(rb.mode.size()) == m;
  vector<Direction> rb_dirs;
  const auto& ffs = ff_skip();
  const bool ffs_on = path_tally && static_cast<int64_t>(ffs.size()) == m;
  auto ev_scores = [&](int64_t ip, Position r0, Direction u0, double E, double wgt,
                     double path, uint64_t sseed) {
    if (ffs_on && ffs[ip])
      return;
    const int md = rb_on ? rb.mode[ip] : 0;
    if (md == 0) {
      path_scores(r0, u0, E, wgt, path, sseed, wgt);
      return;
    }
    const int M = rb.M;
    if (md == 1) {
      Direction a {rb.ru[3 * ip], rb.ru[3 * ip + 1], rb.ru[3 * ip + 2]};
      const double mu = std::clamp(u0.dot(a), -1.0, 1.0);
      Direction e1 {u0.x - mu * a.x, u0.y - mu * a.y, u0.z - mu * a.z};
      const double n1 = e1.norm();
      if (!(n1 > 1e-10)) {
        path_scores(r0, u0, E, wgt, path, sseed, wgt);
        return;
      }
      e1 /= n1;
      const Direction e2 = a.cross(e1);
      const double st = std::sqrt(std::max(0.0, 1.0 - mu * mu));
      for (int q = 0; q < M; ++q) {
        // the site's own azimuth and M - 1 equally spaced ones: each is
        // marginally uniform about the incident direction
        const double ph = 2.0 * PI * q / M, c = std::cos(ph), sn = std::sin(ph);
        Direction uq {mu * a.x + st * (c * e1.x + sn * e2.x), mu * a.y + st * (c * e1.y + sn * e2.y),
          mu * a.z + st * (c * e1.z + sn * e2.z)};
        path_scores(r0, q == 0 ? u0 : uq, E, wgt / M, q == 0 ? path : 0.0,
          q == 0 ? sseed : future_seed(static_cast<uint64_t>(q) + 1, sseed), q == 0 ? wgt : 0.0);
      }
      return;
    }
    // isotropic birth: a randomly rotated spherical Fibonacci set
    path_scores(r0, u0, E, 0.0, path, sseed, wgt);   // the own-direction diagnostic
    uint64_t sd = future_seed(77ULL, sseed);
    stratified_directions(M, &sd, rb_dirs);
    for (int q = 0; q < M; ++q)
      path_scores(r0, rb_dirs[q], E, wgt / M, 0.0, future_seed(static_cast<uint64_t>(q) + 1, sseed), 0.0);
  };
  if (rec) {
    aux->f_parent.clear();
    aux->f_p.clear();
    aux->f_a.clear();
    aux->f_E.clear();
    aux->f_region.clear();
  }

  const auto& fkeys = flight_keys();
  const bool keyed = sys && n == m && static_cast<int64_t>(fkeys.size()) == m;
  for (int64_t j = 0; j < n; ++j) {
    uint64_t s = future_seed(static_cast<uint64_t>(j) * 999983ULL + 1, seed);
    ++st.flights;

    // Parent by |w|: multinomial, or systematic with one shared offset
    double x = sys ? (static_cast<double>(j) + u_sys) / static_cast<double>(n) * c : prn(&s) * c;
    int64_t i = once ? j : std::min<int64_t>(
      std::upper_bound(cdf.begin(), cdf.end(), x) - cdf.begin(), m - 1);
    // keyed streams: the flight's own stream and its expected-value stream
    const uint64_t jkey = keyed ? fkeys[i] : static_cast<uint64_t>(j);
    if (keyed)
      s = future_seed(jkey * 999983ULL + 1, seed);
    const SignedSite par = in[i];
    const double sign = (par.w < 0.0) ? -1.0 : 1.0;
    atl.cur = i;
    if (tw_on) {
      tw_wr = tw.ratio_r[i];
      tw_wt = tw.ratio_t[i];
    }
    double dtau = 0.0;

    // Place the geometry particle (in the row: at the site's local position
    // in its pin)
    int pin = rw ? row_pin(par.r.x, par.u.x) : 0;
    const Position r_loc = rw ? row_fold(par.r, pin) : par.r;
    g_.r() = r_loc;
    g_.u() = par.u;
    g_.r_last() = r_loc;
    g_.u_last() = par.u;
    g_.wgt() = 1.0;
    g_.surface() = SURFACE_NONE;
    g_.n_coord() = 1;
    if (!exhaustive_find_cell(g_)) {
      fatal_error(fmt::format("RMC flight: parent at ({}, {}, {}) is outside "
                              "the geometry.",
        par.r.x, par.r.y, par.r.z));
    }

    // State of the flight: energy and signed weight change at scatterings
    // (history mode); position and direction live in g_
    double E = par.E;
    const bool in_comp = comp_on && E < comp.E_c;
    double wgt = once ? par.w : sign * unit / g_of(E);
    if (E < neutron_cutoff()) {
      // born below the cutoff: emission of a collision whose kill is booked
      // with that collision (the field's first-flight loss, or a flight's
      // kind-3 outcome), so the entry carries nothing
      ++st.captured;
      if (rec) {
        aux->f_parent.push_back(i);
        aux->f_p.push_back(0.0);
        aux->f_a.push_back(0.0);
        aux->f_E.push_back(E);
        aux->f_region.push_back(-1);
        if (tw_on) {
          aux->f_dt.push_back(0.0);
          aux->f_pt.push_back(0.0);
          aux->f_at.push_back(0.0);
          aux->f_x.push_back(0.0);
          aux->f_nuc.push_back(-1);
        }
      }
      continue;
    }
    for (int64_t n_col = 0;; ++n_col) {
      const Position atl_r0 = rw ? row_unfold(g_.r(), pin) : g_.r();
      const Direction atl_u0 = g_.u();
      if (n_col >= 1'000'000) {
        fatal_error("RMC flight: more than 10^6 collisions in one history.");
      }

      // Tally bin of the energy (constant during one flight segment)
      int e_bin = -1;
      if (n_E > 0 && E >= tally->E_edges.front() && E < tally->E_edges.back()) {
        e_bin = static_cast<int>(std::upper_bound(tally->E_edges.begin(),
                                   tally->E_edges.end(), E) -
                                 tally->E_edges.begin()) -
                1;
      }

      // Fly to the sampled optical depth
      double tau = -std::log(prn(&s));
      double path = 0.0;
      bool collided = false;
      for (int64_t crossings = 0; crossings < 100'000'000; ++crossings) {
        const Cell& cell = *model::cells[g_.lowest_coord().cell()];
        int32_t inst = g_.cell_instance();
        int32_t mat = cell.material(inst);
        double sigma =
          probe_.total(mat, E, cell.sqrtkT(inst), cell.density_mult(inst));
        g_.boundary() = distance_to_boundary(g_);
        double d_b = g_.boundary().distance();
        bool hit = sigma * d_b > tau;
        double d = hit ? tau / sigma : d_b;
        if (tw_on && mat == tw.mat)
          dtau += cell.density_mult(inst) * tw.dsig(probe_.particle(), 0) * d;
        if (e_bin >= 0) {
          auto it =
            std::find(tally->materials.begin(), tally->materials.end(), mat);
          if (it != tally->materials.end())
            tally->flux[(it - tally->materials.begin()) * n_E + e_bin] +=
              wgt * d;
        }
        for (int lev = 0; lev < g_.n_coord(); ++lev)
          g_.coord(lev).r() += d * g_.coord(lev).u();
        path += d;
        if (hit) {
          collided = true;
          break;
        }
        tau -= sigma * d_b;
        const double ux_ = g_.u().x;
        g_.event_cross_surface();
        if (!g_.alive())
          break;
        if (rw)
          row_cross(g_, ux_, pin);
      }
      if (!collided) {
        ++st.leaked;
        if (atlas_on && atl.mode != 1)
          atlas_path(atl_r0, atl_u0, E, wgt, path, future_seed(static_cast<uint64_t>(n_col) * 31ULL + 11, s));
        if (path_tally && n_col == 0 && !in_comp)
          ev_scores(i, par.r, par.u, E, wgt, path,
            future_seed(jkey * 7919ULL + 3, seed ^ 0x5bd1e995ULL));
        if (rec && n_col == 0) {
          aux->f_parent.push_back(i);
          aux->f_p.push_back(0.0);
          aux->f_a.push_back(0.0);
          aux->f_E.push_back(E);
          aux->f_region.push_back(-1);
          if (tw_on) {
            aux->f_dt.push_back(dtau);
            aux->f_pt.push_back(0.0);
            aux->f_at.push_back(0.0);
            aux->f_x.push_back(0.0);
            aux->f_nuc.push_back(-1);
          }
        }
        break;
      }
      ++st.collisions;
      {
        const auto& xs = probe_.particle().macro_xs();
        if (xs.total > 0.0) {
          st.absorption += wgt * xs.absorption / xs.total;
          st.nu_fission += wgt * xs.nu_fission / xs.total;
        }
        if (rec && n_col == 0) {
          aux->f_parent.push_back(i);
          aux->f_p.push_back(xs.total > 0.0 ? xs.nu_fission / xs.total : 0.0);
          aux->f_a.push_back(xs.total > 0.0 ? xs.absorption / xs.total : 0.0);
          aux->f_E.push_back(E);
          aux->f_region.push_back(loaded_field ? loaded_field->locate(g_) : -1);
          if (tw_on) {
            double dnsf = 0.0, dsa = 0.0;
            if (probe_.material() == tw.mat) {
              const double f = probe_.particle().density_mult();
              dnsf = f * tw.dsig(probe_.particle(), 1);
              dsa = f * tw.dsig(probe_.particle(), 2);
            }
            aux->f_dt.push_back(dtau);
            aux->f_pt.push_back(xs.total > 0.0 ? (xs.nu_fission + dnsf) / xs.total : 0.0);
            aux->f_at.push_back(xs.total > 0.0 ? (xs.absorption + dsa) / xs.total : 0.0);
            aux->f_x.push_back(0.0);
            aux->f_nuc.push_back(-1);
          }
        }
      }

      // Collision estimator of the fission rate by field region: the probe
      // holds the collision cell's cross sections at the flight's energy
      if (region_tally) {
        int64_t reg = loaded_field->locate(g_);
        const auto& xs = probe_.particle().macro_xs();
        if (reg >= 0 && xs.total > 0.0) {
          aux->region_fission[reg] += wgt * xs.fission / xs.total;
          aux->region_nu_fission[reg] += wgt * xs.nu_fission / xs.total;
        }
      }

      // Collision estimate of the completion flights' nu-fission (every
      // collision of the history)
      if (in_comp && comp_tally) {
        int64_t reg = loaded_field->locate(g_);
        const auto& xs = probe_.particle().macro_xs();
        if (reg >= 0 && xs.total > 0.0) {
          const double rsp = lr_qoi_capture_nuclide() >= 0
                               ? qoi_capture_macro(probe_, probe_.material(), probe_.density_mult())
                               : xs.nu_fission;
          aux->region_nf_comp[reg] += wgt * rsp / xs.total;
        }
      }

      // atlas, collision estimator: the probe holds the collision cell's state
      if (atlas_on && atl.mode >= 1) {
        const int64_t reg = loaded_field->locate(g_);
        const auto& xs = probe_.particle().macro_xs();
        const int32_t mt_ = probe_.material();
        if (reg >= 0 && xs.total > 0.0) {
          const int K = static_cast<int>(atl.kind.size());
          for (int kk = 0; kk < K; ++kk) {
            if (atl.mode == 2 && atl.kind[kk] < 2)
              continue;
            double x = 0.0;
            if (atl.kind[kk] == 2)
              x = xs.nu_fission;
            else if (atl.kind[kk] == 3)
              x = xs.absorption;
            else {
              const double Nk = mt_ >= 0 && mt_ < static_cast<int32_t>(atl.N.size()) ? atl.N[mt_][kk] : 0.0;
              if (Nk > 0.0) {
                const auto& mx = probe_.particle().neutron_xs(atl.nuc[kk]);
                x = probe_.density_mult() * Nk * (atl.kind[kk] == 0 ? mx.fission : mx.absorption - mx.fission);
              }
            }
            if (x != 0.0) {
              if (atl.per_site) {
                const int qf = atl.fpos[reg];
                if (qf >= 0)
                  atl.acc_site[(atl.cur * K + kk) * atl.Qf + qf] += wgt * x / xs.total;
              } else
                atl.acc[kk * atl.R + reg] += wgt * x / xs.total;
            }
          }
        }
      }
      // The collision, at the probe's state (material of the collision cell)
      Collision col = collide(g_.u(), k, &s);
      if (atlas_on && atl.mode != 1)
        atlas_path(atl_r0, atl_u0, E, wgt, path, future_seed(static_cast<uint64_t>(n_col) * 31ULL + 11, s));
      if (tw_on && n_col == 0 && !aux->f_x.empty()) {
        aux->f_x.back() = col.kind == 3 ? col.factor
                          : (col.kind == 1 ? -(col.factor - 1.0) : 0.0);
        aux->f_nuc.back() = col.nuclide;
      }
      if (path_tally && n_col == 0 && !in_comp)
        ev_scores(i, par.r, par.u, E, wgt, path,
          future_seed(jkey * 7919ULL + 3, seed ^ 0x5bd1e995ULL));
      if (col.kind == 0) {
        ++st.captured;
        break;
      }
      if (col.kind == 3) {
        // killed below the energy cutoff: a realized loss
        ++st.captured;
        st.absorption += wgt * col.factor;
        break;
      }
      if (col.kind == 1) {
        ++st.scattered;
        st.multiplied += wgt * (col.factor - 1.0);
      }
      else
        ++st.fissions;
      if (col.factor == 0.0)
        break;

      if (col.kind == 1 && (history || (in_comp && col.E < comp.E_c))) {
        // Continue the history from the scattering: new energy, direction,
        // and weight (factor > 1 only for multiplying reactions)
        E = col.E;
        wgt *= col.factor;
        for (int lev = 0; lev < g_.n_coord(); ++lev)
          g_.coord(lev).u() = col.u;
        g_.u_last() = col.u;
        g_.r_last() = g_.r();
        g_.surface() = SURFACE_NONE;
        continue;
      }

      out.push_back({rw ? row_unfold(g_.r(), pin) : g_.r(), col.u, col.E, wgt * col.factor,
        col.kind == 1 ? Tag::s : Tag::f});
      if (aux && aux->children) {
        aux->parent.push_back(i);
        aux->ncol.push_back(static_cast<int>(n_col));
        aux->path.push_back(path);
        aux->nuclide.push_back(col.nuclide);
        aux->E_in.push_back(E);
        Direction ui = g_.u();
        aux->u_in.insert(aux->u_in.end(), {ui.x, ui.y, ui.z});
        aux->mt.push_back(col.mt);
      }
      break;
    }
  }
  return st;
}


void FlightPropagator::expect(const SignedBank& in, double k, const double* h,
  int G, const double* edges, int J, double rr_tau, double rr_p, uint64_t seed,
  double* out)
{
  if (!loaded_field)
    fatal_error("RMC expect: no field loaded");
  const FrozenField& field = *loaded_field;
  CharacteristicTracer tracer(field);
  SegmentList chunk;
  auto group_of = [&](double E) {
    int g = static_cast<int>(std::upper_bound(edges, edges + G + 1, E) - edges) - 1;
    return std::clamp(g, 0, G - 1);
  };
  struct Inst {
    int32_t m;
    double sqk, dm, st, pnf, pa;
    vector<std::pair<int, double>> qs, qf;   // (bin, factor / J) of the shadows
  };
  vector<Inst> cache;
  const int64_t n = in.size();
  for (int64_t i = 0; i < n; ++i) {
    const SignedSite par = in[i];
    uint64_t s = future_seed(static_cast<uint64_t>(i) * 1000003ULL + 7, seed);
    const double E = par.E;
    cache.clear();
    if (E < neutron_cutoff()) {
      for (int x = 0; x < 5; ++x)
        out[5 * i + x] = 0.0;
      continue;
    }
    double P = 0.0, A = 0.0, Ks = 0.0, Kf = 0.0;
    double tau = 0.0, wrr = 1.0, next_cp = rr_tau;
    bool alive = true;
    tracer.begin(par.r, par.u);
    int64_t r_site = -2;
    while (alive) {
      tracer.extend(64, chunk);
      if (chunk.size() == 0)
        break;
      for (int j = 0; j < chunk.size() && alive; ++j) {
        if (r_site == -2)
          r_site = chunk.region[j];
        const int32_t m = chunk.material[j];
        const int64_t r = chunk.region[j];
        if (m == MATERIAL_VOID)
          continue;
        const double sqk = chunk.sqrtkT[j], dm = chunk.density_mult[j];
        Inst* e = nullptr;
        for (auto& c : cache)
          if (c.m == m && c.sqk == sqk && c.dm == dm) {
            e = &c;
            break;
          }
        if (!e) {
          Inst c;
          c.m = m; c.sqk = sqk; c.dm = dm;
          c.st = probe_.total(m, E, sqk, dm);
          const auto& xs = probe_.particle().macro_xs();
          c.pnf = c.st > 0.0 ? xs.nu_fission / c.st : 0.0;
          c.pa = c.st > 0.0 ? (xs.absorption + cutoff_kill_xs(probe_, m, dm)) / c.st : 0.0;
          for (int jj = 0; jj < J; ++jj) {
            Collision col = collide(par.u, k, &s);
            if (col.kind == 1)
              c.qs.push_back({group_of(col.E), col.factor / J});
            else if (col.kind == 2)
              c.qf.push_back({group_of(col.E), col.factor / J});
          }
          cache.push_back(std::move(c));
          e = &cache.back();
        }
        double hs = 0.0, hf = 0.0;
        if (r >= 0 && h) {
          for (const auto& q : e->qs)
            hs += q.second * h[r * G + q.first];
          for (const auto& q : e->qf)
            hf += q.second * h[r * G + q.first];
        }
        // the segment in pieces between roulette checkpoints
        double rem = chunk.length[j];
        while (rem > 0.0 && alive) {
          double piece = rem;
          bool cp = false;
          if (e->st > 0.0) {
            double to_cp = (next_cp - tau) / e->st;
            if (to_cp <= rem) {
              piece = std::max(0.0, to_cp);
              cp = true;
            }
          }
          const double c = wrr * std::exp(-tau) * (-std::expm1(-e->st * piece));
          P += c * e->pnf;
          A += c * e->pa;
          Ks += c * hs;
          Kf += c * hf;
          tau += e->st * piece;
          rem -= piece;
          if (cp) {
            if (prn(&s) < rr_p) {
              wrr /= rr_p;
              next_cp += rr_tau;
            } else {
              alive = false;
            }
          }
        }
      }
      if (chunk.ends_in_vacuum)
        break;
    }
    out[5 * i + 0] = P;
    out[5 * i + 1] = A;
    out[5 * i + 2] = Ks;
    out[5 * i + 3] = Kf;
    out[5 * i + 4] = (h && r_site >= 0) ? h[r_site * G + group_of(E)] : 0.0;
  }
}

void FlightPropagator::ev_first_flight(const SignedBank& in, double rr_tau,
  double rr_p, uint64_t seed, double* out)
{
  const int64_t m = in.size();
  const int64_t R = loaded_field->n_regions();
  std::fill(out, out + R, 0.0);
  CharacteristicTracer tr(*loaded_field);
  SegmentList ch;
  for (int64_t i = 0; i < m; ++i) {
    const SignedSite site = in[i];
    if (site.w == 0.0 || site.E < neutron_cutoff())
      continue;
    const double E = site.E;
    uint64_t sr = future_seed(static_cast<uint64_t>(i) * 7919ULL + 3ULL, seed);
    double tau = 0.0, wrr = 1.0, next_cp = rr_tau;
    int32_t xm[8];
    double xk[8], xd[8], xs[8], xn[8];
    int nx = 0;
    tr.begin(site.r, site.u);
    bool alive = true;
    while (alive) {
      tr.extend(64, ch);
      if (ch.size() == 0)
        break;
      for (int j = 0; j < ch.size() && alive; ++j) {
        const double l = ch.length[j];
        const int64_t reg = ch.region[j];
        const int32_t mt = ch.material[j];
        double sig = 0.0, nsf = 0.0;
        if (mt != MATERIAL_VOID) {
          const double skT = ch.sqrtkT[j], dmu = ch.density_mult[j];
          int hit = -1;
          for (int q = 0; q < nx; ++q)
            if (xm[q] == mt && xk[q] == skT && xd[q] == dmu) {
              hit = q;
              break;
            }
          if (hit < 0) {
            hit = nx < 8 ? nx++ : 7;
            xm[hit] = mt;
            xk[hit] = skT;
            xd[hit] = dmu;
            xs[hit] = probe_.total(mt, E, skT, dmu);
            xn[hit] = probe_.particle().macro_xs().nu_fission;
          }
          sig = xs[hit];
          nsf = xn[hit];
        }
        if (reg >= 0 && nsf > 0.0) {
          const double ex = sig > 0.0 ? -std::expm1(-sig * l) / sig : l;
          out[reg] += site.w * wrr * nsf * std::exp(-tau) * ex;
        }
        tau += sig * l;
        while (tau >= next_cp) {
          if (prn(&sr) >= rr_p) {
            alive = false;
            break;
          }
          wrr /= rr_p;
          next_cp += rr_tau;
        }
      }
      if (ch.ends_in_vacuum)
        break;
    }
  }
}

//! Expected importance of the children of one flight under a table with C
//! columns, h[(region * G + group) * C + c]: per site of the bank (unit weight),
//! out[i * C + c] = expected sum over its scattering and fission children of
//! factor * h(child region, child group, c), with the collision density
//! integrated exactly along the straight path and the outcome laws sampled J
//! times per material instance (as in expect). Unbiased for the conditional
//! mean of the children's importance sum given the site (patch 0095's bank
//! control).
// Mode of expect_multi (patch 0097): p1 = 1 evaluates the table's columns as
// blocks of four (u0, u1x, u1y, u1z) on the child's direction, u0 + u1 . Omega',
// one output per block; tally = 0 scores nu-fission, 1 capture (absorption less
// fission, no cutoff kill) in the flight's tally.
namespace {
int em_p1 = 0, em_tally = 0;
}
void set_expect_mode(int p1, int tally)
{
  em_p1 = p1;
  em_tally = tally;
}

namespace {
struct VrTrace {
  int64_t R {0};
  int G {0}, n_mat {0};
  vector<double> qdag, st, H, edges;
  double tau_max {12.0};
} vrt;
}

void set_vr_trace(int64_t R, int G, const double* qdag, int n_mat, const double* st,
  const double* H, const double* edges, double tau_max)
{
  vrt.R = R;
  vrt.G = G;
  vrt.n_mat = n_mat;
  vrt.qdag.assign(qdag, qdag + R * G);
  vrt.st.assign(st, st + static_cast<int64_t>(n_mat) * G);
  vrt.H.assign(H, H + R * G);
  vrt.edges.assign(edges, edges + G + 1);
  vrt.tau_max = tau_max;
}

namespace {
//! The lane adjoint along a line (patch 0099): the RESOLVE lanes of library
//! slot `slot`, the lane adjoint source phid [R, NL] and the emission-to-lane
//! projection rows P [n_mat][nF][Lmax] of the fine bins
struct LaneLine {
  bool on {false};
  int slot {2}, nF {0}, Lmax {0}, n_mat {0};
  int64_t R {0};
  int NL {0};
  vector<int> off, gof;
  vector<double> phid, fine, P;
  double scale {1.0}, tau_rr {4.0}, rr_p {0.5}, d_max {400.0};
  //! flat control of the children (expect_trace): uflat [R, nF] on the same fine bins
  vector<double> uflat;
} lln;
}

void set_lane_flat(const double* u, int64_t n)
{
  if (u == nullptr || n == 0)
    lln.uflat.clear();
  else
    lln.uflat.assign(u, u + n);
}

static double lane_flat_u(int64_t r, double E)
{
  if (lln.uflat.empty() || r < 0 || r >= lln.R)
    return 0.0;
  int j = static_cast<int>(std::upper_bound(lln.fine.begin(), lln.fine.end(), E) - lln.fine.begin()) - 1;
  if (j < 0 || j >= lln.nF)
    return 0.0;
  return lln.uflat[r * lln.nF + j];
}

void set_lane_line(int slot, int64_t R, int NL, const int* off, int G, const double* phid,
  int nF, const double* fine, const int* gof, int n_mat, int Lmax, const double* P, double scale,
  double tau_rr, double rr_p)
{
  lln.slot = slot;
  lln.R = R;
  lln.NL = NL;
  lln.off.assign(off, off + G + 1);
  lln.phid.assign(phid, phid + R * NL);
  lln.nF = nF;
  lln.fine.assign(fine, fine + nF + 1);
  lln.gof.assign(gof, gof + nF);
  lln.n_mat = n_mat;
  lln.Lmax = Lmax;
  lln.P.assign(P, P + static_cast<int64_t>(n_mat) * nF * Lmax);
  lln.scale = scale;
  lln.tau_rr = tau_rr;
  lln.rr_p = rr_p;
  lln.on = R > 0;
}

void lane_line_off()
{
  lln.on = false;
}

double lane_line_u(Position x, Direction u, double E)
{
  // I_LO(x, u, E): a unit emission at E projected on the lanes of its
  // material, transported along u through the lanes (crossing matrices at
  // material changes), scored with the lane adjoint source phid. Unbiased
  // roulette beyond the least-attenuated lane's optical depth tau_rr.
  if (!lln.on || !loaded_field)
    return 0.0;
  int j = static_cast<int>(std::upper_bound(lln.fine.begin(), lln.fine.end(), E) - lln.fine.begin()) - 1;
  if (j < 0 || j >= lln.nF)
    return 0.0;
  const int g = lln.gof[j];
  const int o = lln.off[g], L = lln.off[g + 1] - lln.off[g];
  if (L <= 0)
    return 0.0;
  const auto& lib = resolve_library(lln.slot);
  thread_local CharacteristicTracer* tr = nullptr;
  thread_local SegmentList seg;
  thread_local vector<double> psi, tmp;
  thread_local uint64_t rs = 0x9E3779B97F4A7C15ULL;
  if (!tr)
    tr = new CharacteristicTracer(*loaded_field);
  psi.assign(L, 0.0);
  tmp.assign(L, 0.0);
  tr->begin(x, u);
  int32_t cur = -1;
  double val = 0.0, dist = 0.0, wgt = 1.0, thr = 0.0;
  const double* D = nullptr;
  while (true) {
    tr->extend(64, seg);
    if (seg.size() == 0)
      break;
    for (int s = 0; s < seg.size(); ++s) {
      const int32_t m = seg.material[s];
      const int64_t r = seg.region[s];
      const double l = seg.length[s];
      dist += l;
      if (m == MATERIAL_VOID || r < 0 || m >= lln.n_mat)
        continue;
      if (m != cur) {
        const ResolveBlock* b = lib.get(m, g);
        if (!b || b->L != L)
          return lln.scale * val * wgt;
        if (cur < 0) {
          const double* pr = &lln.P[(static_cast<int64_t>(m) * lln.nF + j) * lln.Lmax];
          double mx = 0.0;
          for (int k = 0; k < L; ++k) {
            psi[k] = pr[k];
            mx = std::max(mx, std::abs(pr[k]));
          }
          thr = mx * std::exp(-lln.tau_rr);
        } else {
          auto it = lib.cross.find(ResolveLibrary::cross_key(cur, m, g));
          if (it == lib.cross.end())
            return lln.scale * val * wgt;
          const double* C = it->second.data();
          for (int a = 0; a < L; ++a) {
            double t = 0.0;
            for (int c = 0; c < L; ++c)
              t += C[a * L + c] * psi[c];
            tmp[a] = t;
          }
          std::swap(psi, tmp);
        }
        cur = m;
        D = b->D.data();
      }
      const double* q = &lln.phid[r * lln.NL + o];
      // per-lane attenuation; lanes below lln.tau_rr's threshold (exp(-tau_rr) of
      // the line's initial largest component) play roulette one by one, which
      // keeps the expectation of every component (the crossings are linear)
      bool alive = false;
      for (int k = 0; k < L; ++k) {
        if (psi[k] == 0.0)
          continue;
        const double sl = D[k] * l;
        const double e = std::exp(-sl);
        val += q[k] * psi[k] * (D[k] > 0.0 ? (1.0 - e) / D[k] : l);
        psi[k] *= e;
        if (std::abs(psi[k]) < thr) {
          rs += 0x9E3779B97F4A7C15ULL;
          uint64_t z = rs;
          z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
          z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
          z ^= z >> 31;
          const double xi = (z >> 11) * 0x1.0p-53;
          psi[k] = xi < lln.rr_p ? psi[k] / lln.rr_p : 0.0;
        }
        alive = alive || psi[k] != 0.0;
      }
      if (!alive)
        return lln.scale * val * wgt;
      if (dist > lln.d_max)
        return lln.scale * val * wgt;
    }
    if (seg.ends_in_vacuum)
      break;
  }
  return lln.scale * val * wgt;
}

double vr_trace_u(Position x, Direction u, double E)
{
  if (lln.on)
    return lane_line_u(x, u, E);
  if (vrt.G == 0 || !loaded_field)
    return 0.0;
  int g = static_cast<int>(std::upper_bound(vrt.edges.begin(), vrt.edges.end(), E) - vrt.edges.begin()) - 1;
  g = std::clamp(g, 0, vrt.G - 1);
  thread_local CharacteristicTracer* tr = nullptr;
  thread_local SegmentList seg;
  if (!tr)
    tr = new CharacteristicTracer(*loaded_field);
  tr->begin(x, u);
  double tau = 0.0, val = 0.0;
  int64_t r_last = -1;
  while (true) {
    tr->extend(64, seg);
    if (seg.size() == 0)
      break;
    for (int j = 0; j < seg.size(); ++j) {
      const int32_t m = seg.material[j];
      const int64_t r = seg.region[j];
      const double l = seg.length[j];
      if (m == MATERIAL_VOID || r < 0 || m >= vrt.n_mat)
        continue;
      r_last = r;
      const double sg = vrt.st[static_cast<int64_t>(m) * vrt.G + g];
      const double q = vrt.qdag[r * vrt.G + g];
      if (sg > 0.0) {
        double dt = sg * l;
        if (tau + dt >= vrt.tau_max) {
          double rem = (vrt.tau_max - tau) / sg;
          val += std::exp(-tau) * q * (-std::expm1(-sg * rem)) / sg;
          tau = vrt.tau_max;
          return val + std::exp(-tau) * vrt.H[r * vrt.G + g];
        }
        val += std::exp(-tau) * q * (-std::expm1(-dt)) / sg;
        tau += dt;
      } else {
        val += std::exp(-tau) * q * l;
      }
    }
    if (seg.ends_in_vacuum)
      return val;
  }
  return val + (r_last >= 0 ? std::exp(-tau) * vrt.H[r_last * vrt.G + g] : 0.0);
}

void FlightPropagator::expect_trace(const SignedBank& in, double k, int M, int J,
  uint64_t seed, double* out_u, double* out_e)
{
  if (!loaded_field)
    fatal_error("RMC expect_trace: no field loaded");
  const FrozenField& field = *loaded_field;
  CharacteristicTracer tracer(field);
  SegmentList chunk;
  const int64_t n = in.size();
  for (int64_t i = 0; i < n; ++i) {
    const SignedSite par = in[i];
    uint64_t s = future_seed(static_cast<uint64_t>(i) * 1000003ULL + 11, seed);
    out_u[i] = vr_trace_u(par.r, par.u, par.E);
    out_e[i] = 0.0;
    if (par.E < neutron_cutoff())
      continue;
    for (int mm = 0; mm < M; ++mm) {
      // a collision point of the CE flight: optical depth -ln(xi)
      double target = -std::log(1.0 - prn(&s)), tau = 0.0;
      tracer.begin(par.r, par.u);
      bool found = false, done = false;
      Position xc;
      Direction dc;
      int32_t mc = 0;
      int64_t rc = -1;
      double sqk = 0.0, dmc = 1.0;
      while (!done) {
        tracer.extend(64, chunk);
        if (chunk.size() == 0)
          break;
        for (int j = 0; j < chunk.size(); ++j) {
          const int32_t m = chunk.material[j];
          if (m == MATERIAL_VOID)
            continue;
          const double st = probe_.total(m, par.E, chunk.sqrtkT[j], chunk.density_mult[j]);
          const double dt = st * chunk.length[j];
          if (st > 0.0 && tau + dt >= target) {
            double d = (target - tau) / st;
            xc = chunk.start[j] + d * chunk.direction[j];
            dc = chunk.direction[j];
            mc = m;
            rc = chunk.region[j];
            sqk = chunk.sqrtkT[j];
            dmc = chunk.density_mult[j];
            found = true;
            done = true;
            break;
          }
          tau += dt;
          if (tau > 200.0) {
            done = true;
            break;
          }
        }
        if (!done && chunk.ends_in_vacuum)
          break;
      }
      if (!found)
        continue;
      probe_.total(mc, par.E, sqk, dmc);
      double acc = 0.0;
      for (int jj = 0; jj < J; ++jj) {
        Collision col = collide(dc, k, &s);
        if (col.kind == 1 || col.kind == 2) {
          // with a flat control set: the traced importance less the flat table's
          // value of the same child (its expectation is expect_multi's)
          double v = vr_trace_u(xc, col.u, col.E);
          if (lln.on && !lln.uflat.empty())
            v -= lane_flat_u(rc, col.E);
          acc += col.factor * v;
        }
      }
      out_e[i] += acc / (static_cast<double>(J) * M);
    }
  }
}

void FlightPropagator::expect_multi(const SignedBank& in, double k, const double* h,
  int G, int C, const double* edges, int J, double rr_tau, double rr_p, uint64_t seed,
  double* out, const int32_t* qmap, int Q, double* out_tally)
{
  if (!loaded_field)
    fatal_error("RMC expect: no field loaded");
  const FrozenField& field = *loaded_field;
  CharacteristicTracer tracer(field);
  SegmentList chunk;
  auto group_of = [&](double E) {
    int g = static_cast<int>(std::upper_bound(edges, edges + G + 1, E) - edges) - 1;
    return std::clamp(g, 0, G - 1);
  };
  struct Kid {
    int first;
    double second;
    double ux, uy, uz;
  };
  struct Inst {
    int32_t m;
    double sqk, dm, st, pnf, pa, pcap;
    vector<Kid> qs, qf;   // (bin, factor / J, direction) of the shadows
  };
  vector<Inst> cache;
  const int CO = em_p1 ? C / 4 : C;   // outputs per particle
  vector<double> hq(CO, 0.0);
  const int64_t n = in.size();
  for (int64_t i = 0; i < n; ++i) {
    const SignedSite par = in[i];
    uint64_t s = future_seed(static_cast<uint64_t>(i) * 1000003ULL + 7, seed);
    const double E = par.E;
    cache.clear();
    double* o = out + i * static_cast<int64_t>(CO);
    for (int c = 0; c < CO; ++c)
      o[c] = 0.0;
    const int QT = em_tally == 2 ? 2 * Q : Q;
    double* ot = out_tally ? out_tally + i * static_cast<int64_t>(QT) : nullptr;
    if (ot)
      for (int q = 0; q < QT; ++q)
        ot[q] = 0.0;
    if (E < neutron_cutoff())
      continue;
    hq.assign(CO, 0.0);
    double tau = 0.0, wrr = 1.0, next_cp = rr_tau;
    bool alive = true;
    tracer.begin(par.r, par.u);
    int64_t r_site = -2;
    while (alive) {
      tracer.extend(64, chunk);
      if (chunk.size() == 0)
        break;
      for (int j = 0; j < chunk.size() && alive; ++j) {
        if (r_site == -2)
          r_site = chunk.region[j];
        const int32_t m = chunk.material[j];
        const int64_t r = chunk.region[j];
        if (m == MATERIAL_VOID)
          continue;
        const double sqk = chunk.sqrtkT[j], dm = chunk.density_mult[j];
        Inst* e = nullptr;
        for (auto& c : cache)
          if (c.m == m && c.sqk == sqk && c.dm == dm) {
            e = &c;
            break;
          }
        if (!e) {
          Inst c;
          c.m = m; c.sqk = sqk; c.dm = dm;
          c.st = probe_.total(m, E, sqk, dm);
          const auto& xs = probe_.particle().macro_xs();
          // capture: of one nuclide when the QOI response is set (lr_qoi_capture)
          const double cap_ = lr_qoi_capture_nuclide() >= 0 ? qoi_capture_macro(probe_, m, dm)
                                                            : xs.absorption - xs.fission;
          c.pnf = c.st > 0.0 ? (em_tally == 1 ? cap_ : xs.nu_fission) / c.st : 0.0;
          c.pcap = c.st > 0.0 ? cap_ / c.st : 0.0;
          c.pa = c.st > 0.0 ? (xs.absorption + cutoff_kill_xs(probe_, m, dm)) / c.st : 0.0;
          for (int jj = 0; jj < J; ++jj) {
            Collision col = collide(par.u, k, &s);
            Kid kd {group_of(col.E), col.factor / J, col.u.x, col.u.y, col.u.z};
            if (col.kind == 1)
              c.qs.push_back(kd);
            else if (col.kind == 2)
              c.qf.push_back(kd);
          }
          cache.push_back(std::move(c));
          e = &cache.back();
        }
        // the children's expected importance per unit collision, per column
        std::fill(hq.begin(), hq.end(), 0.0);
        // the children were sampled for the incident direction par.u; on a
        // segment after reflections (axis-aligned planes) the incident direction
        // is par.u with some components' signs flipped, and the children's
        // directions flip with it (the collision laws are invariant under
        // reflections)
        const Direction dseg = chunk.direction[j];
        const double fx = (dseg.x * par.u.x < 0.0) ? -1.0 : 1.0;
        const double fy = (dseg.y * par.u.y < 0.0) ? -1.0 : 1.0;
        const double fz = (dseg.z * par.u.z < 0.0) ? -1.0 : 1.0;
        if (r >= 0) {
          for (int tg = 0; tg < 2; ++tg)
            for (const auto& q : (tg == 0 ? e->qs : e->qf)) {
              const double* hr = h + (static_cast<int64_t>(r) * G + q.first) * C;
              if (em_p1) {
                for (int c = 0; c < CO; ++c)
                  hq[c] += q.second * (hr[4 * c] + hr[4 * c + 1] * fx * q.ux +
                                        hr[4 * c + 2] * fy * q.uy + hr[4 * c + 3] * fz * q.uz);
              } else {
                for (int c = 0; c < C; ++c)
                  hq[c] += q.second * hr[c];
              }
            }
        }
        // the segment in pieces between roulette checkpoints
        double rem = chunk.length[j];
        while (rem > 0.0 && alive) {
          double piece = rem;
          bool cp = false;
          if (e->st > 0.0) {
            double to_cp = (next_cp - tau) / e->st;
            if (to_cp <= rem) {
              piece = std::max(0.0, to_cp);
              cp = true;
            }
          }
          const double cc = wrr * std::exp(-tau) * (-std::expm1(-e->st * piece));
          for (int c = 0; c < CO; ++c)
            o[c] += cc * hq[c];
          // expected collision-estimated nu-fission of the flight in the segment's fuel region
          if (ot && r >= 0) {
            const int32_t q = qmap[r];
            if (q >= 0) {
              if (em_tally == 2) {
                ot[q] += cc * e->pcap;
                ot[Q + q] += cc * e->pnf;
              } else {
                ot[q] += cc * e->pnf;
              }
            }
          }
          tau += e->st * piece;
          rem -= piece;
          if (cp) {
            if (prn(&s) < rr_p) {
              wrr /= rr_p;
              next_cp += rr_tau;
            } else {
              alive = false;
            }
          }
        }
      }
      if (chunk.ends_in_vacuum)
        break;
    }
    (void)r_site;
  }
}

} // namespace rmc
} // namespace openmc

extern "C" int openmc_rmc_set_ff_skip(int64_t n, const int8_t* mask)
{
  auto& v = openmc::rmc::ff_skip();
  if (n <= 0 || !mask) {
    v.clear();
    return 0;
  }
  v.assign(mask, mask + n);
  return 0;
}

extern "C" int openmc_rmc_set_ev_rb(int M, int64_t n, const double* ru, const int8_t* mode)
{
  auto& r = openmc::rmc::ev_rb();
  r.M = std::max(1, M);
  if (n <= 0 || M <= 1) {
    r.ru.clear();
    r.mode.clear();
    return 0;
  }
  r.ru.assign(ru, ru + 3 * n);
  r.mode.assign(mode, mode + n);
  return 0;
}

extern "C" int openmc_rmc_atlas_set(int n, const char* names, const int* kind, double rr_tau, double rr_p)
{
  using namespace openmc;
  auto& A = rmc::atlas();
  A.nuc.clear();
  A.kind.clear();
  A.acc.clear();
  A.N.clear();
  A.R = 0;
  if (n <= 0)
    return 0;
  if (!rmc::loaded_field)
    return -2;
  // names: comma-separated nuclide names ("-" for the macroscopic nu-fission)
  std::string all(names ? names : "");
  vector<std::string> nm;
  size_t p0 = 0;
  while (true) {
    size_t p1 = all.find(',', p0);
    nm.push_back(all.substr(p0, p1 == std::string::npos ? std::string::npos : p1 - p0));
    if (p1 == std::string::npos)
      break;
    p0 = p1 + 1;
  }
  if (static_cast<int>(nm.size()) != n)
    return -3;
  for (int k = 0; k < n; ++k) {
    int idx = -1;
    if (kind[k] < 2) {
      auto it = data::nuclide_map.find(nm[k]);
      if (it == data::nuclide_map.end())
        return -1;
      idx = it->second;
    }
    A.nuc.push_back(idx);
    A.kind.push_back(kind[k]);
  }
  A.R = rmc::loaded_field->n_regions();
  A.acc.assign(static_cast<size_t>(n) * A.R, 0.0);
  A.N.assign(model::materials.size(), vector<double>(n, 0.0));
  for (size_t m = 0; m < model::materials.size(); ++m) {
    const auto& mat = *model::materials[m];
    for (int k = 0; k < n; ++k)
      for (size_t i = 0; i < mat.nuclide_.size(); ++i)
        if (mat.nuclide_[i] == A.nuc[k])
          A.N[m][k] = mat.atom_density(i);
  }
  A.rr_tau = rr_tau;
  A.rr_p = rr_p;
  return 0;
}

extern "C" int openmc_rmc_atlas_per_site(int on, const int* fpos, int64_t nreg, int Qf)
{
  auto& A = openmc::rmc::atlas();
  A.per_site = on != 0;
  A.fpos.assign(fpos, fpos + (on ? nreg : 0));
  A.Qf = Qf;
  A.acc_site.clear();
  return 0;
}

extern "C" int64_t openmc_rmc_atlas_sites_size()
{
  return static_cast<int64_t>(openmc::rmc::atlas().acc_site.size());
}

extern "C" int openmc_rmc_atlas_get_sites(double* out)
{
  auto& A = openmc::rmc::atlas();
  std::copy(A.acc_site.begin(), A.acc_site.end(), out);
  return 0;
}

extern "C" int openmc_rmc_atlas_mode(int mode)
{
  openmc::rmc::atlas().mode = mode;
  return 0;
}

extern "C" int openmc_rmc_atlas_get(double* out, int reset)
{
  auto& A = openmc::rmc::atlas();
  std::copy(A.acc.begin(), A.acc.end(), out);
  if (reset)
    std::fill(A.acc.begin(), A.acc.end(), 0.0);
  return 0;
}
