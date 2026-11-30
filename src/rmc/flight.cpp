#include "openmc/rmc/flight.h"
#include "openmc/rmc/tracer.h"
#include "openmc/rmc/capi.h"
#include "openmc/rmc/field.h"
#include "openmc/rmc/production.h"
#include "openmc/rmc/prof.h"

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

  // Cumulative |w| for parent selection
  vector<double> cdf(m);
  double c = 0.0;
  for (int64_t i = 0; i < m; ++i) {
    c += std::abs(in.w[i]);
    cdf[i] = c;
  }
  st.W_abs = c;
  if (!(c > 0.0))
    return st;
  const double unit = c / n;
  const int n_E = tally && tally->active() ? tally->E_edges.size() - 1 : 0;
  const bool sys = flight_systematic();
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
  auto path_scores = [&](Position r0, Direction u0, double E, double wgt,
                       double path, uint64_t sseed) {
    ProfScope prof_ps(5);
    uint64_t sr = sseed;
    double tau = 0.0, wrr = 1.0, s_done = 0.0;
    double next_cp = aux->ev_rr_tau;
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
        double sig = 0.0, nsf = 0.0;
        if (mt_ != MATERIAL_VOID) {
          sig = probe_.total(mt_, E, pchunk.sqrtkT[j], pchunk.density_mult[j]);
          nsf = probe_.particle().macro_xs().nu_fission;
        }
        if (reg >= 0 && nsf > 0.0) {
          // track length up to the realized collision
          const double ltl = std::min(l, std::max(0.0, path - s_done));
          if (ltl > 0.0)
            aux->region_nf_tl[reg] += wgt * nsf * ltl;
          // expected value: int exp(-tau) ds over the segment
          const double ex = sig > 0.0 ? -std::expm1(-sig * l) / sig : l;
          aux->region_nf_ev[reg] += wgt * wrr * nsf * std::exp(-tau) * ex;
        }
        s_done += l;
        tau += sig * l;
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
  if (rec) {
    aux->f_parent.clear();
    aux->f_p.clear();
    aux->f_a.clear();
    aux->f_E.clear();
    aux->f_region.clear();
  }

  for (int64_t j = 0; j < n; ++j) {
    uint64_t s = future_seed(static_cast<uint64_t>(j) * 999983ULL + 1, seed);
    ++st.flights;

    // Parent by |w|: multinomial, or systematic with one shared offset
    double x = sys ? (static_cast<double>(j) + u_sys) / static_cast<double>(n) * c : prn(&s) * c;
    int64_t i = std::min<int64_t>(
      std::upper_bound(cdf.begin(), cdf.end(), x) - cdf.begin(), m - 1);
    const SignedSite par = in[i];
    const double sign = (par.w < 0.0) ? -1.0 : 1.0;

    // Place the geometry particle
    g_.r() = par.r;
    g_.u() = par.u;
    g_.r_last() = par.r;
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
    double wgt = sign * unit;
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
      }
      continue;
    }
    for (int64_t n_col = 0;; ++n_col) {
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
        g_.event_cross_surface();
        if (!g_.alive())
          break;
      }
      if (!collided) {
        ++st.leaked;
        if (path_tally && n_col == 0)
          path_scores(par.r, par.u, E, wgt, path,
            future_seed(static_cast<uint64_t>(j) * 7919ULL + 3, seed ^ 0x5bd1e995ULL));
        if (rec && n_col == 0) {
          aux->f_parent.push_back(i);
          aux->f_p.push_back(0.0);
          aux->f_a.push_back(0.0);
          aux->f_E.push_back(E);
          aux->f_region.push_back(-1);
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

      // The collision, at the probe's state (material of the collision cell)
      Collision col = collide(g_.u(), k, &s);
      if (path_tally && n_col == 0)
        path_scores(par.r, par.u, E, wgt, path,
          future_seed(static_cast<uint64_t>(j) * 7919ULL + 3, seed ^ 0x5bd1e995ULL));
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

      if (history && col.kind == 1) {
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

      out.push_back({g_.r(), col.u, col.E, wgt * col.factor,
        col.kind == 1 ? Tag::s : Tag::f});
      if (aux && aux->children) {
        aux->parent.push_back(i);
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

} // namespace rmc
} // namespace openmc
