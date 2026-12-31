//! \file cone.cpp
//! \brief The analytic in-fuel correction of the control's emission, see cone.h.

#include "openmc/rmc/responses.h"
#include "openmc/rmc/cone.h"
#include "openmc/rmc/flight.h"

#include <algorithm>
#include <cmath>

#include "openmc/constants.h"
#include "openmc/error.h"
#include "openmc/material.h"
#include "openmc/nuclide.h"
#include "openmc/random_lcg.h"
#include "openmc/rmc/capi.h"
#include "openmc/rmc/field.h"
#include "openmc/rmc/forward.h"
#include "openmc/rmc/prof.h"
#include "openmc/rmc/tracer.h"
#include "openmc/rmc/xs_probe.h"
#include "openmc/rmc/channels.h"
#include "openmc/rmc/production.h"
#include "openmc/rmc/residual.h"

namespace openmc {
namespace rmc {

ConeTable& cone_table()
{
  static ConeTable t;
  return t;
}

LatticeModel& lattice_model()
{
  static LatticeModel m;
  return m;
}

int LatticeModel::slot_of(int i_nuclide) const
{
  for (size_t k = 0; k < nuc.size(); ++k)
    if (nuc[k] == i_nuclide)
      return static_cast<int>(k);
  return -1;
}

void LatticeModel::index()
{
  const int nb = 1 << 16;
  lg0 = std::log(Ex.front());
  lgd = nb / (std::log(Ex.back()) - lg0);
  lg.assign(nb + 1, 0);
  size_t i = 0;
  for (int c = 0; c <= nb; ++c) {
    const double Ec = std::exp(lg0 + c / lgd);
    while (i + 2 < Ex.size() && Ex[i + 1] <= Ec)
      ++i;
    lg[c] = static_cast<int>(i);
  }
}

void LatticeModel::locate(double E, size_t& i, double& f) const
{
  if (E <= Ex.front()) {
    i = 0;
    f = 0.0;
    return;
  }
  if (E >= Ex.back()) {
    i = Ex.size() - 2;
    f = 1.0;
    return;
  }
  int c = static_cast<int>((std::log(E) - lg0) * lgd);
  c = std::clamp(c, 0, static_cast<int>(lg.size()) - 1);
  i = static_cast<size_t>(lg[c]);
  // the table's cell start rounds down, so the search only moves up
  while (i + 2 < Ex.size() && Ex[i + 1] <= E)
    ++i;
  while (i > 0 && Ex[i] > E)
    --i;
  f = (E - Ex[i]) / (Ex[i + 1] - Ex[i]);
}

double LatticeModel::interp(const vector<double>& y, double E) const
{
  size_t i;
  double f;
  locate(E, i, f);
  return at(y, i, f);
}

double LatticeModel::src(const vector<double>& a, double E) const
{
  int b = static_cast<int>(std::upper_bound(fe.begin(), fe.end(), E) - fe.begin()) - 1;
  b = std::clamp(b, 0, static_cast<int>(a.size()) - 1);
  return a[b];
}

double LatticeModel::psi(Position x, Direction W, double E) const
{
  size_t i;
  double f;
  locate(E, i, f);
  return psi_at(x, W, E, i, f);
}

double LatticeModel::psi_at(Position x, Direction W, double E, size_t ix, double fx) const
{
  const double Sf = at(stf, ix, fx), Sg = at(stg, ix, fx);
  const double qF = src(qf, E), qG = src(qg, E), pB = src(pb, E);
  // backward ray in the plane
  double dx = -W.x, dy = -W.y;
  const double h = std::hypot(dx, dy);
  bool in_fuel = x.x * x.x + x.y * x.y < R * R;
  if (h < 1e-9)
    return in_fuel ? (Sf > 0.0 ? qF / Sf : 0.0) : (Sg > 0.0 ? qG / Sg : 0.0);
  dx /= h;
  dy /= h;
  double px = x.x, py = x.y;    // the unit cell's pin is at the origin
  int ci = 0, cj = 0;           // pin (cell) index of the point
  double T = 1.0, acc = 0.0, tau = 0.0;
  for (int seg = 0; seg < 12; ++seg) {
    double l2;   // projected length of the segment
    if (in_fuel) {
      const double cx = px - ci * P, cy = py - cj * P;
      const double b = cx * dx + cy * dy, c = cx * cx + cy * cy - R * R;
      l2 = -b + std::sqrt(std::max(b * b - c, 0.0));
      const double l = l2 / h, e = std::exp(-Sf * l);
      acc += T * qF * (Sf > 0.0 ? (1.0 - e) / Sf : l);
      T *= e;
      tau += Sf * l;
    } else {
      // next pin along the ray: walk the cells (cell (i, j) spans
      // [(i - 1/2) P, (i + 1/2) P]) and test each cell's pin
      double best = 1e300;
      int bi = ci, bj = cj;
      int i = static_cast<int>(std::floor(px / P + 0.5)), j = static_cast<int>(std::floor(py / P + 0.5));
      double tx, ty, dtx, dty;
      const int sx = dx > 0 ? 1 : -1, sy = dy > 0 ? 1 : -1;
      dtx = std::abs(dx) > 1e-12 ? P / std::abs(dx) : 1e300;
      dty = std::abs(dy) > 1e-12 ? P / std::abs(dy) : 1e300;
      tx = std::abs(dx) > 1e-12 ? (((i + 0.5 * sx) * P) - px) / dx : 1e300;
      ty = std::abs(dy) > 1e-12 ? (((j + 0.5 * sy) * P) - py) / dy : 1e300;
      double tcell = 0.0;
      for (int k = 0; k < 64 && best == 1e300; ++k) {
        const double cx = px - i * P, cy = py - j * P;
        const double b = cx * dx + cy * dy, c = cx * cx + cy * cy - R * R;
        const double disc = b * b - c;
        if (disc > 0.0) {
          const double t0 = -b - std::sqrt(disc);
          if (t0 > 1e-12) {
            best = t0;
            bi = i;
            bj = j;
          }
        }
        if (tx < ty) {
          tcell = tx;
          tx += dtx;
          i += sx;
        } else {
          tcell = ty;
          ty += dty;
          j += sy;
        }
        if (tcell * Sg / h > tau_cut + 8.0)
          break;
      }
      l2 = best;
      if (l2 >= 1e299) {
        acc += T * (Sg > 0.0 ? qG / Sg : 0.0);
        return acc;
      }
      ci = bi;
      cj = bj;
      const double l = l2 / h, e = std::exp(-Sg * l);
      acc += T * qG * (Sg > 0.0 ? (1.0 - e) / Sg : l);
      T *= e;
      tau += Sg * l;
    }
    px += l2 * dx;
    py += l2 * dy;
    in_fuel = !in_fuel;
    if (tau > tau_cut)
      break;
  }
  return acc + T * pB;
}

double ConeTable::rho_node(double rho) const
{
  const double s = (rho / R) * (rho / R) * nr - 0.5;
  return std::clamp(s, 0.0, static_cast<double>(nr - 1));
}

double ConeTable::eval(Position x, Direction u, double E, int64_t region) const
{
  return (on ? eval_cone(x, u, E, region) : 0.0) + (p1 ? eval_p1(u, E, region) : 0.0);
}

double ConeTable::eval_p1(Direction u, double E, int64_t region) const
{
  // both moments: the state term and the first flights subtract and tally what the lines carry
  return eval_p1_bin(u, p1_bin(E), region);
}

double ConeTable::eval_cone(Position x, Direction u, double E, int64_t region) const
{
  if (!on || !(E >= E_lo && E < E_hi) || region < 0 || region >= static_cast<int64_t>(reg_fuel.size()))
    return 0.0;
  const int rf = reg_fuel[region];
  if (rf < 0)
    return 0.0;
  const double rho = std::hypot(x.x, x.y);
  if (!(rho < R))
    return 0.0;
  // coordinates
  double ce = std::clamp((std::log(E) - lnE0) / dlnE, 0.0, static_cast<double>(NE - 1));
  double cr = rho_node(rho);
  double uz = std::min(std::abs(u.z), 1.0);
  double cz = std::clamp(uz * nz - 0.5, 0.0, static_cast<double>(nz - 1));
  const double uh = std::hypot(u.x, u.y);
  double cp = 0.0;
  if (rho > 0.0 && uh > 0.0)
    cp = std::clamp((u.x * x.x + u.y * x.y) / (rho * uh), -1.0, 1.0);
  double cpsi = std::clamp(std::acos(cp) / PI * nps - 0.5, 0.0, static_cast<double>(nps - 1));
  auto split = [](double c, int n, int& i0, double& f) {
    i0 = std::min(static_cast<int>(c), std::max(n - 2, 0));
    f = n > 1 ? c - i0 : 0.0;
  };
  int ie, ir, iz, ip;
  double fe, fr, fz, fp;
  split(ce, NE, ie, fe);
  split(cr, nr, ir, fr);
  split(cz, nz, iz, fz);
  split(cpsi, nps, ip, fp);
  double tv = 0.0;
  for (int a = 0; a < 2; ++a) {
    const double wa = a ? fe : 1.0 - fe;
    if (wa == 0.0)
      continue;
    for (int b = 0; b < 2; ++b) {
      const double wb = wa * (b ? fr : 1.0 - fr);
      if (wb == 0.0)
        continue;
      for (int c = 0; c < 2; ++c) {
        const double wc = wb * (c ? fz : 1.0 - fz);
        if (wc == 0.0)
          continue;
        const size_t base = (((static_cast<size_t>(ie + a) * nr + ir + b) * nz + iz + c) * nps) + ip;
        tv += wc * ((1.0 - fp) * T[base] + (fp > 0.0 ? fp * T[base + 1] : 0.0));
      }
    }
  }
  const double sv = (1.0 - fe) * S[static_cast<size_t>(ie) * n_fuel + rf] +
                    (fe > 0.0 ? fe * S[static_cast<size_t>(ie + 1) * n_fuel + rf] : 0.0);
  return lam * (tv - sv);
}

void cone_build(int32_t fuel_mat, double R, double lam, double E_lo, double E_hi, int NE, int nr, int nz,
  int nps, int nphi, int nwin_heavy, int nwin_light, const double* fine_edges, int nf, const double* qf,
  const double* pb, const int* reg_fuel, int64_t n_regions, const double* region_w, int n_fuel,
  double sqrtkT, double density_mult)
{
  ConeTable& t = cone_table();
  t = ConeTable();
  t.R = R;
  t.lam = lam;
  t.E_lo = E_lo;
  t.E_hi = E_hi;
  t.fuel_mat = fuel_mat;
  t.NE = NE;
  t.nr = nr;
  t.nz = nz;
  t.nps = nps;
  t.lnE0 = std::log(E_lo);
  t.dlnE = (std::log(E_hi) - std::log(E_lo)) / (NE - 1);
  t.reg_fuel.assign(reg_fuel, reg_fuel + n_regions);
  t.n_fuel = n_fuel;
  t.T.assign(static_cast<size_t>(NE) * nr * nz * nps, 0.0f);
  t.S.assign(static_cast<size_t>(NE) * n_fuel, 0.0f);
  const Material& mat = *model::materials[fuel_mat];
  XsProbe probe;
  auto fbin = [&](double E) {
    int b = static_cast<int>(std::upper_bound(fine_edges, fine_edges + nf + 1, E) - fine_edges) - 1;
    return std::clamp(b, 0, nf - 1);
  };
  // nodes
  vector<Position> X;
  vector<Direction> U, T1, T2;
  for (int ir = 0; ir < nr; ++ir)
    for (int iz = 0; iz < nz; ++iz)
      for (int ip = 0; ip < nps; ++ip) {
        const double rho = R * std::sqrt((ir + 0.5) / nr);
        const double uz = (iz + 0.5) / nz, sh = std::sqrt(1.0 - uz * uz);
        const double ps = (ip + 0.5) * PI / nps;
        X.push_back({rho, 0.0, 0.0});
        Direction u {sh * std::cos(ps), sh * std::sin(ps), uz};
        U.push_back(u);
        Direction a = std::abs(u.z) < 0.9 ? Direction {0.0, 0.0, 1.0} : Direction {1.0, 0.0, 0.0};
        Direction t1 = u.cross(a);
        t1 /= t1.norm();
        T1.push_back(t1);
        T2.push_back(u.cross(t1));
      }
  const int NN = static_cast<int>(X.size());
  vector<double> cph(nphi), sph(nphi);
  for (int i = 0; i < nphi; ++i) {
    cph[i] = std::cos((i + 0.5) * 2.0 * PI / nphi);
    sph[i] = std::sin((i + 0.5) * 2.0 * PI / nphi);
  }
  struct Win {
    double kern, st, q, pb, muL, sL;
  };
  const int NEb = nphi > 0 ? NE : 0;
#pragma omp parallel
  {
  XsProbe probe;
  vector<Win> win;
  vector<double> acc(NN);
#pragma omp for schedule(dynamic, 4)
  for (int ie = 0; ie < NEb; ++ie) {
    const double Ep = std::exp(t.lnE0 + ie * t.dlnE);
    win.clear();
    double Nmax = 0.0;
    for (int j = 0; j < static_cast<int>(mat.nuclide_.size()); ++j)
      Nmax = std::max(Nmax, mat.atom_density(j, density_mult));
    for (int j = 0; j < static_cast<int>(mat.nuclide_.size()); ++j) {
      const int inuc = mat.nuclide_[j];
      const double N = mat.atom_density(j, density_mult);
      if (N < 1e-3 * Nmax)
        continue;   // trace nuclides (U-234, U-236, O-17)
      const double A = data::nuclides[inuc]->awr_;
      const double al = ((A - 1.0) / (A + 1.0)) * ((A - 1.0) / (A + 1.0));
      const int nw = A > 100.0 ? nwin_heavy : nwin_light;
      const double gmax = -std::log(al);
      for (int k = 0; k < nw; ++k) {
        const double g0 = gmax * k / nw, g1 = gmax * (k + 1) / nw;
        const double E0 = Ep * std::exp(g0), E1 = Ep * std::exp(g1);
        const double Ec = std::sqrt(E0 * E1), dE = E1 - E0;
        const double st = probe.total(fuel_mat, Ec, sqrtkT, density_mult);
        const double ss = N * probe.micro_elastic(inuc);
        const double mucm = std::clamp((2.0 * Ep / Ec - 1.0 - al) / (1.0 - al), -1.0, 1.0);
        const double muL = (1.0 + A * mucm) / std::sqrt(A * A + 1.0 + 2.0 * A * mucm);
        const int b = fbin(Ec);
        win.push_back({ss / ((1.0 - al) * Ec) * dE, st, qf[b], pb[b], muL, std::sqrt(std::max(0.0, 1.0 - muL * muL))});
      }
    }
    std::fill(acc.begin(), acc.end(), 0.0);
    for (int nd = 0; nd < NN; ++nd) {
      const Position& x = X[nd];
      const Direction& u = U[nd];
      double s = 0.0;
      for (const Win& w : win) {
        double sp = 0.0;
        for (int i = 0; i < nphi; ++i) {
          const double cx = w.sL * (cph[i] * T1[nd].x + sph[i] * T2[nd].x);
          const double cy = w.sL * (cph[i] * T1[nd].y + sph[i] * T2[nd].y);
          const double Wx = w.muL * u.x + cx, Wy = w.muL * u.y + cy;
          // backward chord from (rho, 0) along -W to the cylinder
          const double bx = -Wx, by = -Wy;
          const double a = bx * bx + by * by;
          double e = 0.0;
          if (a > 1e-14) {
            const double bb = x.x * bx;
            const double c = x.x * x.x - R * R;
            const double l = (-bb + std::sqrt(std::max(bb * bb - a * c, 0.0))) / a;
            e = std::exp(-w.st * l);
          }
          sp += w.pb * e + w.q * (1.0 - e) / w.st;
        }
        s += w.kern * sp / nphi;
      }
      acc[nd] = s;
    }
    for (int nd = 0; nd < NN; ++nd)
      t.T[static_cast<size_t>(ie) * NN + nd] = static_cast<float>(acc[nd]);
    // region averages: angular mean per rho node, then radial weights
    for (int rf = 0; rf < n_fuel; ++rf) {
      double sv = 0.0;
      for (int ir = 0; ir < nr; ++ir) {
        double m = 0.0;
        for (int k = 0; k < nz * nps; ++k)
          m += acc[ir * nz * nps + k];
        sv += region_w[rf * nr + ir] * m / (nz * nps);
      }
      t.S[static_cast<size_t>(ie) * n_fuel + rf] = static_cast<float>(sv);
    }
  }
  }
  t.on = true;
}

void cone_first_flight(int64_t n, uint64_t seed, double zh, double tau_max, vector<double>& out)
{
  ProfScope prof_ff(14);
  const ConeTable& t = cone_table();
  if (!t.on || !loaded_field)
    fatal_error("RMC cone: no table or no field.");
  // the cone part alone (the first-moment part has its own constants)
  const int64_t R = loaded_field->n_regions();
  // with responses set, R * NX regional response rates follow
  const int NX = responses().size();
  out.assign(2 + R + R * NX, 0.0);
  // energy profile: mean |T - S| over the nodes at each table energy
  const int NN = t.nr * t.nz * t.nps;
  vector<double> prof(t.NE, 0.0);
  for (int ie = 0; ie < t.NE; ++ie) {
    double m = 0.0, mm = 0.0;
    for (int k = 0; k < NN; ++k)
      m += t.T[static_cast<size_t>(ie) * NN + k];
    m /= NN;
    for (int k = 0; k < NN; ++k)
      mm += std::abs(t.T[static_cast<size_t>(ie) * NN + k] - m);
    prof[ie] = mm / NN;
  }
  // cells between nodes, probability proportional to the mean of the ends
  vector<double> cdf(t.NE, 0.0);
  double mx = 0.0;
  for (double v : prof)
    mx = std::max(mx, v);
  for (int i = 0; i + 1 < t.NE; ++i)
    cdf[i + 1] = cdf[i] + 0.5 * (prof[i] + prof[i + 1]) + 1e-3 * mx;
  const double ctot = cdf[t.NE - 1];
  XsProbe probe;
  CharacteristicTracer tr(*loaded_field);
  SegmentList chunk;
  const int n_mat = model::materials.size();
  vector<double> sg(n_mat), nf(n_mat), ab(n_mat), cq(n_mat), rxv(static_cast<size_t>(n_mat) * NX);
  vector<int64_t> stamp(n_mat, -1);
  const ChildCells& cc = child_cells();
  const int NQ = cc.on ? cc.NE() + 1 : 0;
  vector<double>& cells = cone_cells();
  cells.assign(static_cast<size_t>(cc.on ? 2 * cc.M : 0) * NQ, 0.0);
  vector<double> xq(static_cast<size_t>(n_mat) * NQ);
  const double vol = PI * t.R * t.R * 2.0 * zh;
  for (int64_t j = 0; j < n; ++j) {
    uint64_t s = future_seed(static_cast<uint64_t>(j) * 2654435761ULL + 3, seed);
    const double rho = t.R * std::sqrt(prn(&s)), th = 2.0 * PI * prn(&s);
    Position x {rho * std::cos(th), rho * std::sin(th), (2.0 * prn(&s) - 1.0) * zh};
    const double mu = 2.0 * prn(&s) - 1.0, ph = 2.0 * PI * prn(&s), sq = std::sqrt(1.0 - mu * mu);
    Direction u {sq * std::cos(ph), sq * std::sin(ph), mu};
    const double xc = prn(&s) * ctot;
    int ic = static_cast<int>(std::upper_bound(cdf.begin(), cdf.end(), xc) - cdf.begin()) - 1;
    ic = std::clamp(ic, 0, t.NE - 2);
    const double lnE = t.lnE0 + (ic + prn(&s)) * t.dlnE;
    const double E = std::exp(lnE);
    const double pE = (cdf[ic + 1] - cdf[ic]) / ctot / (E * t.dlnE);
    tr.begin(x, u);
    tr.extend(1, chunk);
    if (chunk.size() == 0 || chunk.region[0] < 0)
      continue;
    const double C = t.eval_cone(x, u, E, chunk.region[0]);
    if (C == 0.0)
      continue;
    double w = C * vol * 4.0 * PI / pE;
    if (cc.on && chunk.material[0] != MATERIAL_VOID) {
      const int b = static_cast<int>(std::upper_bound(cc.edges.begin(), cc.edges.end(), E) - cc.edges.begin()) - 1;
      if (b >= 0 && b < cc.NE())
        cells[static_cast<size_t>(cc.M + cc.mclass[chunk.material[0]]) * NQ + b] += w;
    }
    tr.begin(x, u);
    double tau = 0.0, next = tau_max;
    bool alive = true;
    while (alive) {
      tr.extend(64, chunk);
      if (chunk.size() == 0)
        break;
      for (int k = 0; k < chunk.size() && alive; ++k) {
        const int32_t m = chunk.material[k];
        const double l = chunk.length[k];
        if (m == MATERIAL_VOID)
          continue;
        if (stamp[m] != j) {
          sg[m] = probe.total(m, E, chunk.sqrtkT[k], chunk.density_mult[k]);
          nf[m] = probe.particle().macro_xs().nu_fission;
          cq[m] = qoi_capture_macro(probe, m, chunk.density_mult[k]);
          ab[m] = probe.particle().macro_xs().absorption;
          if (NX > 0)
            response_values(probe, m, &rxv[static_cast<size_t>(m) * NX]);
          if (cc.on)
            collision_cells(probe, m, E, 1.0, cc, &xq[static_cast<size_t>(m) * NQ]);
          stamp[m] = j;
        }
        const double fl = w * std::exp(-tau) * (sg[m] > 0.0 ? -std::expm1(-sg[m] * l) / sg[m] : l);
        out[0] += nf[m] * fl;
        out[1] += ab[m] * fl;
        for (int b = 0; b < NQ; ++b)
          cells[static_cast<size_t>(cc.mclass[m]) * NQ + b] += fl * sg[m] * xq[static_cast<size_t>(m) * NQ + b];
        if (chunk.region[k] >= 0) {
          out[2 + chunk.region[k]] += (lr_qoi_capture_nuclide() >= 0 ? cq[m] : nf[m]) * fl;
          for (int x = 0; x < NX; ++x)
            out[2 + R + chunk.region[k] * NX + x] += rxv[static_cast<size_t>(m) * NX + x] * fl;
        }
        tau += sg[m] * l;
        while (tau >= next && alive) {
          // roulette every 4 optical depths beyond tau_max: survive with 1/4
          if (prn(&s) < 0.25) {
            w *= 4.0;
            next += 4.0;
          } else {
            alive = false;
          }
        }
      }
      if (chunk.ends_in_vacuum)
        break;
    }
  }
  for (auto& v : out)
    v /= static_cast<double>(n);
  for (auto& v : cells)
    v /= static_cast<double>(n);
}

void cone_p1_set(bool on, int64_t R, int nb, const double* q1, const double* edges, const double* V, double lam,
  const double* q2)
{
  ConeTable& t = cone_table();
  if (!on) {
    t.p1 = false;
    t.p1_c.clear();
    t.p1_edges.clear();
    t.p2_c.clear();
    t.p1_R = 0;
    t.p1_nb = 0;
    return;
  }
  t.p1_R = R;
  t.p1_nb = nb;
  t.lam_p1 = lam;
  t.p1_edges.assign(edges, edges + nb + 1);
  t.p1_c.assign(static_cast<size_t>(R) * nb * 3, 0.0);
  for (int64_t r = 0; r < R; ++r) {
    if (!(V[r] > 0.0))
      continue;
    for (int i = 0; i < nb; ++i) {
      const double f = 3.0 / (4.0 * PI * V[r] * (edges[i + 1] - edges[i]));
      for (int c = 0; c < 3; ++c)
        t.p1_c[(static_cast<size_t>(r) * nb + i) * 3 + c] = f * q1[(static_cast<size_t>(c) * R + r) * nb + i];
    }
  }
  t.p2_c.clear();
  if (q2) {
    // u^T Q2 u with Q2 = [[a, c, d], [c, b, e], [d, e, -a - b]]
    //   = a (ux^2 - uz^2) + b (uy^2 - uz^2) + 2 (c ux uy + d ux uz + e uy uz)
    t.p2_c.assign(static_cast<size_t>(R) * nb * 5, 0.0);
    for (int64_t r = 0; r < R; ++r) {
      if (!(V[r] > 0.0))
        continue;
      for (int i = 0; i < nb; ++i) {
        const double f = 7.5 / (4.0 * PI * V[r] * (edges[i + 1] - edges[i]));
        for (int c = 0; c < 5; ++c)
          t.p2_c[(static_cast<size_t>(r) * nb + i) * 5 + c] = f * q2[(static_cast<size_t>(c) * R + r) * nb + i];
      }
    }
  }
  t.p1 = true;
}

void p1_first_flight(int64_t n, uint64_t seed, double tau_max, vector<double>& out)
{
  ProfScope prof_ff(14);
  const ConeTable& t = cone_table();
  if (!t.p1 || !loaded_field)
    fatal_error("RMC field P1: no first-moment table or no field.");
  const FrozenField& field = *loaded_field;
  const int64_t R = field.n_regions();
  // with responses set, R * NX regional response rates follow (as cone_first_flight)
  const int NX = responses().size();
  out.assign(2 + R + R * NX, 0.0);
  // bin profile: sum over regions of |q1| (region-integrated), with a floor
  const int nb = t.p1_nb;
  vector<double> cdf(nb + 1, 0.0);
  {
    vector<double> prof(nb, 0.0);
    double mx = 0.0;
    for (int64_t r = 0; r < std::min(R, t.p1_R); ++r)
      for (int i = 0; i < nb; ++i) {
        const double* c = &t.p1_c[(static_cast<size_t>(r) * nb + i) * 3];
        double m2 = c[0] * c[0] + c[1] * c[1] + c[2] * c[2];
        if (!t.p2_c.empty()) {
          const double* d = &t.p2_c[(static_cast<size_t>(r) * nb + i) * 5];
          for (int k = 0; k < 5; ++k)
            m2 += d[k] * d[k];
        }
        prof[i] += field.volume(r) * (t.p1_edges[i + 1] - t.p1_edges[i]) * std::sqrt(m2);
      }
    for (double v : prof)
      mx = std::max(mx, v);
    for (int i = 0; i < nb; ++i)
      cdf[i + 1] = cdf[i] + prof[i] + 1e-4 * mx;
  }
  const double ctot = cdf[nb];
  if (!(ctot > 0.0))
    return;
  const Position lo = field.box_lower_left(), hi = field.box_upper_right();
  const double vbox = (hi.x - lo.x) * (hi.y - lo.y) * (hi.z - lo.z);
  XsProbe probe;
  ChannelRegistry registry;
  CharacteristicTracer tr(field);
  SegmentList chunk;
  const int n_mat = model::materials.size();
  vector<double> sg(n_mat), nf(n_mat), ls(n_mat), cq(n_mat), rxv(static_cast<size_t>(n_mat) * NX);
  vector<int64_t> stamp(n_mat, -1);
  auto loss_xs = [&](int32_t m, double dm) {
    // as the field's own first-flight loss (correction.cpp)
    if (probe.E() < 1.0e6)
      return probe.particle().macro_xs().absorption + cutoff_kill_xs(probe, m, dm);
    double loss = probe.particle().macro_xs().total;
    for (const auto& c : registry.channels(m))
      if (c.kind != ChannelKind::fission)
        loss -= ChannelRegistry::production(c, dm, probe);
    return loss;
  };
  for (int64_t j = 0; j < n; ++j) {
    uint64_t s = future_seed(static_cast<uint64_t>(j) * 2654435761ULL + 7, seed);
    Position x {lo.x + (hi.x - lo.x) * prn(&s), lo.y + (hi.y - lo.y) * prn(&s), lo.z + (hi.z - lo.z) * prn(&s)};
    const double mu = 2.0 * prn(&s) - 1.0, ph = 2.0 * PI * prn(&s), sq = std::sqrt(1.0 - mu * mu);
    Direction u {sq * std::cos(ph), sq * std::sin(ph), mu};
    const double xc = prn(&s) * ctot;
    int ib = static_cast<int>(std::upper_bound(cdf.begin(), cdf.end(), xc) - cdf.begin()) - 1;
    ib = std::clamp(ib, 0, nb - 1);
    const double dEi = t.p1_edges[ib + 1] - t.p1_edges[ib];
    const double E = t.p1_edges[ib] + dEi * prn(&s);
    const double pE = (cdf[ib + 1] - cdf[ib]) / ctot / dEi;
    tr.begin(x, u);
    tr.extend(1, chunk);
    if (chunk.size() == 0 || chunk.region[0] < 0)
      continue;
    const double C = t.eval_p1(u, E, chunk.region[0]);
    if (C == 0.0)
      continue;
    double w = C * vbox * 4.0 * PI / pE;
    tr.begin(x, u);
    double tau = 0.0, next = tau_max;
    bool alive = true;
    while (alive) {
      tr.extend(64, chunk);
      if (chunk.size() == 0)
        break;
      for (int k = 0; k < chunk.size() && alive; ++k) {
        const int32_t m = chunk.material[k];
        const double l = chunk.length[k];
        if (m == MATERIAL_VOID)
          continue;
        if (stamp[m] != j) {
          sg[m] = probe.total(m, E, chunk.sqrtkT[k], chunk.density_mult[k]);
          nf[m] = probe.particle().macro_xs().nu_fission;
          cq[m] = qoi_capture_macro(probe, m, chunk.density_mult[k]);
          ls[m] = loss_xs(m, chunk.density_mult[k]);
          if (NX > 0)
            response_values(probe, m, &rxv[static_cast<size_t>(m) * NX]);
          stamp[m] = j;
        }
        const double fl = w * std::exp(-tau) * (sg[m] > 0.0 ? -std::expm1(-sg[m] * l) / sg[m] : l);
        out[0] += nf[m] * fl;
        out[1] += ls[m] * fl;
        if (chunk.region[k] >= 0) {
          out[2 + chunk.region[k]] += (lr_qoi_capture_nuclide() >= 0 ? cq[m] : nf[m]) * fl;
          for (int x = 0; x < NX; ++x)
            out[2 + R + chunk.region[k] * NX + x] += rxv[static_cast<size_t>(m) * NX + x] * fl;
        }
        tau += sg[m] * l;
        while (tau >= next && alive) {
          if (prn(&s) < 0.25) {
            w *= 4.0;
            next += 4.0;
          } else {
            alive = false;
          }
        }
      }
      if (chunk.ends_in_vacuum)
        break;
    }
  }
  for (auto& v : out)
    v /= static_cast<double>(n);
}

void p1_fission_births(int64_t n, uint64_t seed, double k, double tau_max, vector<double>& xo,
  vector<double>& Eo, vector<double>& uo, vector<double>& wo)
{
  const ConeTable& t = cone_table();
  xo.clear();
  Eo.clear();
  uo.clear();
  wo.clear();
  if (!t.p1 || !loaded_field)
    fatal_error("RMC field P1: no first-moment table or no field.");
  const FrozenField& field = *loaded_field;
  const int nb = t.p1_nb;
  vector<double> cdf(nb + 1, 0.0);
  {
    vector<double> prof(nb, 0.0);
    double mx = 0.0;
    for (int64_t r = 0; r < std::min(field.n_regions(), t.p1_R); ++r)
      for (int i = 0; i < nb; ++i) {
        const double* c = &t.p1_c[(static_cast<size_t>(r) * nb + i) * 3];
        double m2 = c[0] * c[0] + c[1] * c[1] + c[2] * c[2];
        if (!t.p2_c.empty()) {
          const double* d = &t.p2_c[(static_cast<size_t>(r) * nb + i) * 5];
          for (int q = 0; q < 5; ++q)
            m2 += d[q] * d[q];
        }
        prof[i] += field.volume(r) * (t.p1_edges[i + 1] - t.p1_edges[i]) * std::sqrt(m2);
      }
    for (double v : prof)
      mx = std::max(mx, v);
    for (int i = 0; i < nb; ++i)
      cdf[i + 1] = cdf[i] + prof[i] + 1e-4 * mx;
  }
  const double ctot = cdf[nb];
  if (!(ctot > 0.0))
    return;
  const Position lo = field.box_lower_left(), hi = field.box_upper_right();
  const double vbox = (hi.x - lo.x) * (hi.y - lo.y) * (hi.z - lo.z);
  static ChannelRegistry reg_all(true);
  XsProbe probe;
  CharacteristicTracer tr(field);
  SegmentList chunk;
  const int n_mat = model::materials.size();
  vector<double> sg(n_mat), pf(n_mat);
  vector<int64_t> stamp(n_mat, -1);
  struct Fs {
    Position p;
    Direction d;
    double l, st, a;
    int32_t m;
    double sk, dm;
  };
  vector<Fs> fs;
  for (int64_t j = 0; j < n; ++j) {
    uint64_t s = future_seed(static_cast<uint64_t>(j) * 2654435761ULL + 11, seed);
    Position x {lo.x + (hi.x - lo.x) * prn(&s), lo.y + (hi.y - lo.y) * prn(&s), lo.z + (hi.z - lo.z) * prn(&s)};
    const double mu = 2.0 * prn(&s) - 1.0, ph = 2.0 * PI * prn(&s), sq = std::sqrt(1.0 - mu * mu);
    Direction u {sq * std::cos(ph), sq * std::sin(ph), mu};
    const double xc = prn(&s) * ctot;
    int ib = static_cast<int>(std::upper_bound(cdf.begin(), cdf.end(), xc) - cdf.begin()) - 1;
    ib = std::clamp(ib, 0, nb - 1);
    const double dEi = t.p1_edges[ib + 1] - t.p1_edges[ib];
    const double E = t.p1_edges[ib] + dEi * prn(&s);
    const double pE = (cdf[ib + 1] - cdf[ib]) / ctot / dEi;
    tr.begin(x, u);
    tr.extend(1, chunk);
    if (chunk.size() == 0 || chunk.region[0] < 0)
      continue;
    const double C = t.eval_p1(u, E, chunk.region[0]);
    if (C == 0.0)
      continue;
    double w = C * vbox * 4.0 * PI / pE;
    tr.begin(x, u);
    double tau = 0.0, next = tau_max, P = 0.0;
    bool alive = true;
    fs.clear();
    while (alive) {
      tr.extend(64, chunk);
      if (chunk.size() == 0)
        break;
      for (int q = 0; q < chunk.size() && alive; ++q) {
        const int32_t m = chunk.material[q];
        const double l = chunk.length[q];
        if (m == MATERIAL_VOID)
          continue;
        if (stamp[m] != j) {
          sg[m] = probe.total(m, E, chunk.sqrtkT[q], chunk.density_mult[q]);
          pf[m] = reg_all.production(Tag::f, Route::sampler, probe) / k;
          stamp[m] = j;
        }
        if (pf[m] > 0.0) {
          const double fl = w * std::exp(-tau) * (sg[m] > 0.0 ? -std::expm1(-sg[m] * l) / sg[m] : l);
          const double a = pf[m] * fl;
          P += a;
          fs.push_back({chunk.start[q], chunk.direction[q], l, sg[m], std::abs(a), m, chunk.sqrtkT[q],
            chunk.density_mult[q]});
        }
        tau += sg[m] * l;
        while (tau >= next && alive) {
          if (prn(&s) < 0.25) {
            w *= 4.0;
            next += 4.0;
          } else {
            alive = false;
          }
        }
      }
      if (chunk.ends_in_vacuum)
        break;
    }
    if (fs.empty() || P == 0.0)
      continue;
    double A = 0.0;
    for (const auto& f : fs)
      A += f.a;
    double y = prn(&s) * A;
    size_t pick = fs.size() - 1;
    for (size_t q = 0; q < fs.size(); ++q) {
      y -= fs[q].a;
      if (y < 0.0) {
        pick = q;
        break;
      }
    }
    const Fs& f = fs[pick];
    // site within the segment with density proportional to e^{-S t}
    double tt = f.st > 0.0 ? -std::log1p(-prn(&s) * (-std::expm1(-f.st * f.l))) / f.st : prn(&s) * f.l;
    tt = std::clamp(tt, 0.0, f.l);
    const Position site = f.p + tt * f.d;
    probe.total(f.m, E, f.sk, f.dm);
    auto smp = sample_sampler_route(reg_all, Tag::f, f.d, probe, &s);
    if (!(smp.production > 0.0))
      continue;
    // all of the flight's fission production in this one birth
    xo.push_back(site.x);
    xo.push_back(site.y);
    xo.push_back(site.z);
    Eo.push_back(smp.E);
    uo.push_back(smp.u.x);
    uo.push_back(smp.u.y);
    uo.push_back(smp.u.z);
    wo.push_back(P / static_cast<double>(n));
  }
}

} // namespace rmc
} // namespace openmc

namespace openmc {
namespace rmc {

double LatticeModel::kpsi(Position x, Direction u, double E, int Mg, uint64_t* seed) const
{
  static thread_local XsProbe probe;
  static thread_local vector<Direction> dirs;
  const double cx = x.x - P * std::floor(x.x / P + 0.5), cy = x.y - P * std::floor(x.y / P + 0.5);
  const int32_t mi = cx * cx + cy * cy < R * R ? fuel_mat : mod_mat;
  const Material& mat = *model::materials[mi];
  probe.total(mi, E, std::sqrt(8.617333262e-5 * 294.0), 1.0);
  struct NK {
    int inuc, slot;
    double N, kT;
  };
  NK nk[16];
  int nn = 0;
  for (int j = 0; j < static_cast<int>(mat.nuclide_.size()) && nn < 16; ++j) {
    const int sl = slot_of(mat.nuclide_[j]);
    if (sl < 0)
      continue;
    nk[nn++] = {mat.nuclide_[j], sl, mat.atom_density(j, 1.0), ChannelRegistry::elastic_kT(mat.nuclide_[j], probe)};
  }
  stratified_directions(Mg, seed, dirs);
  double acc = 0.0;
  for (const Direction& W : dirs) {
    const double mu0 = std::clamp(W.dot(u), -1.0, 1.0);
    for (int q = 0; q < nn; ++q) {
      ElasticImage im = elastic_stationary(nk[q].inuc, nk[q].kT, E, mu0);
      if (!(im.density > 0.0))
        continue;
      size_t ix;
      double fx;
      locate(im.E_in, ix, fx);
      acc += nk[q].N * at(sel[nk[q].slot], ix, fx) * im.density / (2.0 * PI) * psi_at(x, W, im.E_in, ix, fx);
    }
  }
  return 4.0 * PI * acc / dirs.size();
}

} // namespace rmc
} // namespace openmc
