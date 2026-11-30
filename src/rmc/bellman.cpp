//! \file bellman.cpp
//! \brief Martingale (Bellman) control of analog CE histories: each history's
//! collision-estimated scores minus the zero-mean sum over its transitions of
//! V(next) - E[V(next) | current], see BellmanTables in flight.h.

#include "openmc/rmc/flight.h"
#include "openmc/rmc/capi.h"
#include "openmc/rmc/field.h"
#include "openmc/rmc/production.h"
#include "openmc/rmc/prof.h"
#include "openmc/rmc/tracer.h"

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

namespace openmc {
namespace rmc {

void BellmanTables::reset_outputs()
{
  raw.assign(Q, 0.0);
  ctl.assign(Q, 0.0);
  raw_k = raw_k2 = ctl_k = ctl_k2 = src_k = src_k2 = 0.0;
  const size_t C = static_cast<size_t>(R) * NE;
  if (learn) {
    sum_f.assign(C * Q, 0.0);
    sum_u.assign(C * Q, 0.0);
    cnt_f.assign(C, 0.0);
    cnt_u.assign(C, 0.0);
  }
  n_segments = 0;
}

double FlightPropagator::scatter_energy(Direction u, uint64_t* seed, Direction* u_out)
{
  Particle& p = probe_.scratch();
  const double E_in = probe_.E();
  p.u() = u;
  p.E() = E_in;
  p.wgt() = 1.0;
  p.stream() = STREAM_TRACKING;
  p.seeds(STREAM_TRACKING) = *seed;
  p.local_secondary_bank().clear();
  p.n_secondaries() = 0;
  // nuclide by its macroscopic scattering cross section
  const auto& mat = *model::materials[p.material()];
  const int nn = mat.nuclide_.size();
  const double sig_s = p.macro_xs().total - p.macro_xs().absorption;
  double cut = prn(p.current_seed()) * sig_s;
  double acc = 0.0;
  int i_nuc = -1;
  for (int i = 0; i < nn; ++i) {
    const int in = mat.nuclide_[i];
    const auto& mi = p.neutron_xs(in);
    acc += mat.atom_density(i, p.density_mult()) * (mi.total - mi.absorption);
    i_nuc = in;
    if (acc >= cut)
      break;
  }
  scatter(p, i_nuc);
  double E_out = p.E();
  if (u_out)
    *u_out = p.u();
  if (E_out < neutron_cutoff())
    E_out = -1.0;
  *seed = p.seeds(STREAM_TRACKING);
  p.local_secondary_bank().clear();
  p.n_secondaries() = 0;
  p.E() = E_in;
  return E_out;
}

FlightStats FlightPropagator::bellman(const SignedBank& in, int64_t n,
  double k, uint64_t seed, SignedBank& out, BellmanTables& bt)
{
  FlightStats st;
  const int64_t m = in.size();
  if (m == 0 || n <= 0 || !loaded_field)
    return st;
  const int Q = bt.Q, NE = bt.NE;
  const int64_t R = bt.R;
  if (static_cast<int64_t>(bt.region_q.size()) != R ||
      bt.E_edges.size() != static_cast<size_t>(NE) + 1)
    fatal_error("RMC bellman: table shapes do not match.");
  if (bt.control && (bt.Vf.size() != static_cast<size_t>(R * NE * Q) ||
                      bt.U.size() != static_cast<size_t>(R * NE * Q)))
    fatal_error("RMC bellman: value tables have the wrong size.");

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
  const bool sys = flight_systematic();
  double u_sys = 0.0;
  if (sys) {
    uint64_t s0 = future_seed(424242ULL, seed);
    u_sys = prn(&s0);
  }
  auto ebin = [&](double E) {
    if (E < bt.E_edges.front() || E >= bt.E_edges.back())
      return -1;
    return static_cast<int>(
             std::upper_bound(bt.E_edges.begin(), bt.E_edges.end(), E) -
             bt.E_edges.begin()) -
           1;
  };

  // material constants at the flight's energy: Sigma_t, s = nu Sigma_f /
  // Sigma_t and p_s = (Sigma_t - Sigma_a) / Sigma_t, cached per flight
  const int n_mat = model::materials.size();
  vector<double> m_sig(n_mat), m_s(n_mat), m_ps(n_mat), m_sk(n_mat),
    m_dm(n_mat);
  vector<int64_t> m_stamp(n_mat, -1);
  int64_t stamp = 0;
  auto mat_xs = [&](int32_t mt, double E, double sqrtkT, double dm) {
    if (m_stamp[mt] != stamp || m_sk[mt] != sqrtkT || m_dm[mt] != dm) {
      double sg = probe_.total(mt, E, sqrtkT, dm);
      const auto& xs = probe_.particle().macro_xs();
      m_sig[mt] = sg;
      m_s[mt] = sg > 0.0 ? xs.nu_fission / sg : 0.0;
      m_ps[mt] = sg > 0.0 ? (sg - xs.absorption) / sg : 0.0;
      m_sk[mt] = sqrtkT;
      m_dm[mt] = dm;
      m_stamp[mt] = stamp;
    }
  };

  std::unique_ptr<CharacteristicTracer> tr;
  if (bt.control)
    tr = std::make_unique<CharacteristicTracer>(*loaded_field);
  SegmentList chunk;
  vector<double> G(Q), dacc(Q), raw_h(Q), vtmp(Q);
  int nx_ = 0;
  vector<double> xE_(std::max(bt.m_extra, 1));
  vector<int> xe_(std::max(bt.m_extra, 1));
  vector<Direction> xu_(std::max(bt.m_extra, 1));
  // learning logs of one history
  vector<int64_t> lf_cell, lu_cell; // flight cell; scatter cell (-1 if none)
  vector<int> lc_q;
  vector<double> lc_s;
  vector<double> cum(Q);
  vector<int> touched;
  vector<char> is_t(Q);
  const double tmax = bt.tau_max;
  const bool flc = bt.control && tmax > 0.0;

  auto trace = [&](Position r0, Direction u0, double E, int e, double* Gout) {
    std::fill(Gout, Gout + Q, 0.0);
    if (e < 0)
      return;
    ++stamp;
    tr->begin(r0, u0);
    double tau = 0.0;
    bool go = true;
    while (go) {
      tr->extend(32, chunk);
      if (chunk.size() == 0)
        break;
      for (int sg = 0; sg < chunk.size() && go; ++sg) {
        const int32_t mt = chunk.material[sg];
        const double l = chunk.length[sg];
        double sig = 0.0;
        if (mt != MATERIAL_VOID) {
          mat_xs(mt, E, chunk.sqrtkT[sg], chunk.density_mult[sg]);
          sig = m_sig[mt];
        }
        ++bt.n_segments;
        double t1 = tau + sig * l;
        if (t1 >= tmax) {
          t1 = tmax;
          go = false;
        }
        const double P = std::exp(-tau) - std::exp(-t1);
        tau = t1;
        const int64_t rg = chunk.region[sg];
        if (rg < 0 || P <= 0.0 || mt == MATERIAL_VOID)
          continue;
        const int q = bt.region_q[rg];
        if (q >= 0)
          Gout[q] += P * m_s[mt];
        const double ps = P * m_ps[mt];
        const double* Ur = &bt.U[(rg * NE + e) * Q];
        for (int qq = 0; qq < Q; ++qq)
          Gout[qq] += ps * Ur[qq];
      }
      if (chunk.ends_in_vacuum)
        break;
    }
  };
  for (int64_t j = 0; j < n; ++j) {
    uint64_t s = future_seed(static_cast<uint64_t>(j) * 999983ULL + 1, seed);
    uint64_t sx = future_seed(static_cast<uint64_t>(j) * 7919ULL + 5, seed ^ 0xa5a5a5a5ULL);
    ++st.flights;
    double x = sys ? (static_cast<double>(j) + u_sys) / static_cast<double>(n) * c
                   : prn(&s) * c;
    int64_t i = std::min<int64_t>(
      std::upper_bound(cdf.begin(), cdf.end(), x) - cdf.begin(), m - 1);
    const SignedSite par = in[i];
    g_.r() = par.r;
    g_.u() = par.u;
    g_.r_last() = par.r;
    g_.u_last() = par.u;
    g_.wgt() = 1.0;
    g_.surface() = SURFACE_NONE;
    g_.n_coord() = 1;
    if (!exhaustive_find_cell(g_))
      fatal_error("RMC bellman: parent outside the geometry.");
    double E = par.E;
    std::fill(dacc.begin(), dacc.end(), 0.0);
    std::fill(raw_h.begin(), raw_h.end(), 0.0);
    lf_cell.clear();
    lu_cell.clear();
    lc_q.clear();
    lc_s.clear();
    int64_t reg = loaded_field->locate(g_);

    for (int64_t n_col = 0;; ++n_col) {
      if (n_col >= 1'000'000)
        fatal_error("RMC bellman: more than 10^6 collisions in one history.");
      if (E < neutron_cutoff())
        break;
      ++stamp;
      const int e = ebin(E);
      if (bt.learn)
        lf_cell.push_back(reg >= 0 && e >= 0 ? reg * NE + e : -1);

      // flight expectation of Vc 1{tau < tau_max} along the straight path
      // (direction-resolved mode: only the first flight's; later ones cancel
      // against the collision term's realized value)
      if (flc && (!bt.dir_mode || n_col == 0)) {
        ProfScope pr(8);
        trace(g_.r(), g_.u(), E, e, G.data());
        if (n_col == 0) {
          double g0 = 0.0;
          for (int qq = 0; qq < Q; ++qq)
            g0 += G[qq];
          bt.src_k += g0;
          bt.src_k2 += g0 * g0;
        }
      } else {
        std::fill(G.begin(), G.end(), 0.0);
      }

      // the analog flight
      double tau0 = -std::log(prn(&s));
      double tau_left = tau0;
      bool collided = false;
      for (int64_t crossings = 0; crossings < 100'000'000; ++crossings) {
        const Cell& cell = *model::cells[g_.lowest_coord().cell()];
        int32_t inst = g_.cell_instance();
        int32_t mat = cell.material(inst);
        double sigma =
          probe_.total(mat, E, cell.sqrtkT(inst), cell.density_mult(inst));
        g_.boundary() = distance_to_boundary(g_);
        double d_b = g_.boundary().distance();
        bool hit = sigma * d_b > tau_left;
        double d = hit ? tau_left / sigma : d_b;
        for (int lev = 0; lev < g_.n_coord(); ++lev)
          g_.coord(lev).r() += d * g_.coord(lev).u();
        if (hit) {
          collided = true;
          break;
        }
        tau_left -= sigma * d_b;
        g_.event_cross_surface();
        if (!g_.alive())
          break;
      }
      if (!collided) {
        ++st.leaked;
        if (flc)
          for (int qq = 0; qq < Q; ++qq)
            dacc[qq] += 0.0 - G[qq];
        if (bt.learn) {
          lc_q.push_back(-1);
          lc_s.push_back(0.0);
          lu_cell.push_back(-1);
        }
        break;
      }
      ++st.collisions;
      reg = loaded_field->locate(g_);
      const auto xs = probe_.particle().macro_xs();
      const double s_col = xs.total > 0.0 ? xs.nu_fission / xs.total : 0.0;
      const double p_s =
        xs.total > 0.0 ? (xs.total - xs.absorption) / xs.total : 0.0;
      const int qc = reg >= 0 ? bt.region_q[reg] : -1;
      if (qc >= 0)
        raw_h[qc] += s_col;
      if (bt.learn) {
        lc_q.push_back(s_col > 0.0 ? qc : -1);
        lc_s.push_back(s_col);
      }

      if (flc) {
        // flight: Delta = Vc(x') 1{tau0 < tau_max} - G
        if (tau0 < tmax && reg >= 0 && e >= 0) {
          if (qc >= 0)
            dacc[qc] += s_col;
          const double* Ur = &bt.U[(reg * NE + e) * Q];
          for (int qq = 0; qq < Q; ++qq)
            dacc[qq] += p_s * Ur[qq];
        }
        for (int qq = 0; qq < Q; ++qq)
          dacc[qq] -= G[qq];
      }
      if (bt.control) {
        // collision: expected Vf after the outcome from m_extra scatterings
        ProfScope pr(9);
        std::fill(vtmp.begin(), vtmp.end(), 0.0);
        nx_ = 0;
        if (reg >= 0 && bt.m_extra > 0 && p_s > 0.0 && E >= bt.gate_lo && E < bt.gate_hi) {
          for (int t = 0; t < bt.m_extra; ++t) {
            Direction uo;
            double Eo = scatter_energy(g_.u(), &sx, &uo);
            const int eo = Eo > 0.0 ? ebin(Eo) : -1;
            if (bt.dir_mode) {
              xE_[nx_] = Eo;
              xe_[nx_] = eo;
              xu_[nx_] = uo;
              ++nx_;
              continue;
            }
            if (eo < 0)
              continue;
            const double* Vr = &bt.Vf[(reg * NE + eo) * Q];
            for (int qq = 0; qq < Q; ++qq)
              vtmp[qq] += Vr[qq];
          }
          if (!bt.dir_mode) {
            const double f = p_s / bt.m_extra;
            for (int qq = 0; qq < Q; ++qq)
              dacc[qq] -= f * vtmp[qq];
          }
        }
      }

      Collision col = collide(g_.u(), k, &s);
      if (col.kind == 1 && col.E < neutron_cutoff())
        col.kind = 3;
      if (bt.control && bt.dir_mode && nx_ > 0) {
        ProfScope pr(11);
        const Position xc = g_.r();
        const double f = p_s / bt.m_extra;
        for (int t = 0; t < nx_; ++t) {
          if (xe_[t] < 0)
            continue;
          trace(xc, xu_[t], xE_[t], xe_[t], G.data());
          for (int qq = 0; qq < Q; ++qq)
            dacc[qq] -= f * G[qq];
        }
      }
      if (bt.control && !bt.dir_mode && col.kind == 1 && reg >= 0 && bt.m_extra > 0 && p_s > 0.0 &&
          E >= bt.gate_lo && E < bt.gate_hi) {
        const int eo = ebin(col.E);
        if (eo >= 0) {
          const double* Vr = &bt.Vf[(reg * NE + eo) * Q];
          for (int qq = 0; qq < Q; ++qq)
            dacc[qq] += Vr[qq];
        }
      }
      if (bt.learn)
        lu_cell.push_back(col.kind == 1 && reg >= 0 && e >= 0 ? reg * NE + e : -1);
      if (col.kind == 1) {
        ++st.scattered;
        E = col.E;
        for (int lev = 0; lev < g_.n_coord(); ++lev)
          g_.coord(lev).u() = col.u;
        g_.u_last() = col.u;
        g_.r_last() = g_.r();
        g_.surface() = SURFACE_NONE;
        continue;
      }
      if (col.kind == 2) {
        ++st.fissions;
        out.push_back({g_.r(), col.u, col.E, unit * col.factor, Tag::f});
      } else {
        ++st.captured;
      }
      break;
    }

    // history totals
    double rk = 0.0, ck = 0.0;
    for (int qq = 0; qq < Q; ++qq) {
      bt.raw[qq] += raw_h[qq];
      const double cq = raw_h[qq] - dacc[qq];
      bt.ctl[qq] += cq;
      if (bt.h_raw) {
        bt.h_raw[j * Q + qq] = raw_h[qq];
        bt.h_ctl[j * Q + qq] = cq;
      }
      rk += raw_h[qq];
      ck += cq;
    }
    bt.raw_k += rk;
    bt.raw_k2 += rk * rk;
    bt.ctl_k += ck;
    bt.ctl_k2 += ck * ck;

    // learning: every-visit returns, backward over the history
    if (bt.learn) {
      ProfScope pr(10);
      touched.clear();
      std::fill(cum.begin(), cum.end(), 0.0);
      std::fill(is_t.begin(), is_t.end(), 0);
      const int K = static_cast<int>(lf_cell.size());
      for (int kk = K - 1; kk >= 0; --kk) {
        if (kk < static_cast<int>(lc_q.size()) && lc_q[kk] >= 0) {
          const int qq = lc_q[kk];
          cum[qq] += lc_s[kk];
          if (!is_t[qq]) {
            is_t[qq] = 1;
            touched.push_back(qq);
          }
        }
        const int64_t cf = lf_cell[kk];
        if (cf >= 0) {
          bt.cnt_f[cf] += 1.0;
          double* sf = &bt.sum_f[cf * Q];
          for (int qq : touched)
            sf[qq] += cum[qq];
        }
        if (kk >= 1) {
          const int64_t cu = lu_cell[kk - 1];
          if (cu >= 0) {
            bt.cnt_u[cu] += 1.0;
            double* su = &bt.sum_u[cu * Q];
            for (int qq : touched)
              su[qq] += cum[qq];
          }
        }
      }
    }
  }
  return st;
}

} // namespace rmc
} // namespace openmc
