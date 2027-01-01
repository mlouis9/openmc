#include <chrono>
#include <immintrin.h>
#include "openmc/rmc/correction.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <unordered_map>

#include "openmc/cell.h"
#include "openmc/constants.h"
#include "openmc/error.h"
#include "openmc/geometry.h"
#include "openmc/material.h"
#include "openmc/physics.h"
#include "openmc/nuclide.h"
#include "openmc/random_lcg.h"
#include "openmc/reaction.h"
#include "openmc/rmc/channels.h"
#include "openmc/rmc/tracer.h"
#include "openmc/rmc/mg_control.h"
#include "openmc/rmc/kinematics.h"
#include "openmc/rmc/production.h"
#include "openmc/rmc/residual.h"

namespace openmc {
namespace rmc {

namespace {

bool locate_point(const FrozenField& field, Position r, int64_t& region,
  int32_t& material, double& sqrtkT, double& density_mult)
{
  GeometryState gs;
  if (row_on())
    r = row_fold(r, row_pin(r.x, 0.0));   // a row position: its pin's local position
  gs.init_from_r_u(r, {0.0, 0.0, 1.0});
  if (!exhaustive_find_cell(gs))
    return false;
  const Cell& cell = *model::cells[gs.lowest_coord().cell()];
  int32_t inst = gs.cell_instance();
  material = cell.material(inst);
  sqrtkT = cell.sqrtkT(inst);
  density_mult = cell.density_mult(inst);
  region = field.locate(gs);
  return true;
}

} // namespace

void field_fission_production(const FrozenField& field, const MGTables& mg,
  int64_t n_points, int n_E, const TailOptions& tail, uint64_t seed,
  double X[2], double var[2], int score, double du, double sigma_e,
  int classes)
{
  // score 0: nu Sigma_f. score 1: the net loss cross section, Sigma_t minus
  // the production of every non-fission channel (absorption less the gain
  // of multiplying reactions), in every material. The text below is for
  // score 0; score 1 replaces nu Sigma_f throughout.
  //
  // X_y = int dr dE' dOmega nu Sigma_f(r, E') psi_y(r, E', Omega), sampled
  // with the density of the field's own lifted fission rate on the lifts'
  // fine grid: region r and fine bin i with probability
  //   V_r phi_{r,g(i)} h_phi(r, E_i) dE_i nuSigma_f(m_r, E_i),
  // the energy uniform in the bin, and the direction isotropic. The score
  // is then the total of those weights times two ratios near one: the CE
  // nu-fission cross section at E' to its value at the bin's midpoint, and
  // the path's CE angular flux to the region's lifted scalar flux per unit
  // solid angle. (mg is not used: the proposal needs no MG cross sections.)
  (void)mg;
  const int64_t R = field.n_regions();
  const auto& fe = field.fine_edges();
  const int F = static_cast<int>(fe.size()) - 1;
  const double sqrtkT0 = std::sqrt(K_BOLTZMANN * 293.6);
  XsProbe probe;
  ChannelRegistry registry;
  auto score_xs = [&](int32_t m, double dm) {
    if (score == 0)
      return probe.particle().macro_xs().nu_fission;
    double loss = probe.particle().macro_xs().total;
    for (const auto& c : registry.channels(m))
      if (c.kind != ChannelKind::fission)
        loss -= ChannelRegistry::production(c, dm, probe);
    return loss;
  };
  // The proposal's tables are constants of the field: built once per
  // (field, score, hyperfine settings) and kept between calls
  struct Hyper {
    double lo, hi;      //!< energy range of the group
    int n;              //!< hyperfine bins
    vector<int> order;  //!< bins sorted by class of Sigma_t
    vector<int> start;  //!< [classes + 1] first position of each class
    vector<double> cum; //!< cumulative weights in sorted order
    vector<double> Wc;  //!< weight of each class
    vector<double> Sc;  //!< weight-averaged Sigma_t of each class
  };
  struct Tables {
    const FrozenField* field {nullptr};
    int score {-1};
    double du {0.0};
    int classes {0};
    size_t F {0};
    vector<double> wr;
    vector<vector<double>> cdf;
    vector<int> bin_group;                //!< group of each fine bin
    vector<vector<double>> gmass;         //!< [region][group] proposal mass
    std::unordered_map<int64_t, Hyper> hyper; //!< key material * 1024 + group
  };
  static Tables tab;
  classes = std::min(classes, 64);
  if (tab.field != &field || tab.score != score || tab.du != du ||
      tab.classes != classes || tab.F != static_cast<size_t>(F)) {
    tab = Tables();
    tab.field = &field;
    tab.score = score;
    tab.du = du;
    tab.classes = classes;
    tab.F = F;
    tab.wr.assign(R, 0.0);
    tab.cdf.resize(R);
    tab.gmass.resize(R);
    tab.bin_group.resize(F);
    const int G = field.n_groups();
    for (int i = 0; i < F; ++i)
      tab.bin_group[i] = field.group(std::sqrt(fe[i] * fe[i + 1]));
    // The score's cross section at the fine-bin midpoints, per material
    std::unordered_map<int32_t, vector<double>> nsf;
    for (int64_t r = 0; r < R; ++r) {
      int32_t m = field.region_material(r);
      if (m == MATERIAL_VOID ||
          (score == 0 && !model::materials[m]->fissionable()))
        continue;
      auto it = nsf.find(m);
      if (it == nsf.end()) {
        vector<double> v(F);
        for (int i = 0; i < F; ++i) {
          probe.total(m, std::sqrt(fe[i] * fe[i + 1]), sqrtkT0, 1.0);
          v[i] = std::max(0.0, score_xs(m, 1.0));
        }
        it = nsf.emplace(m, std::move(v)).first;
        // Hyperfine tables of the groups inside the resonance range: bins
        // of lethargy width du with the weight of the narrow-resonance flux,
        // du Sigma(E) / (Sigma_t(E) + sigma_e)
        if (du > 0.0) {
          for (int g = 0; g < G; ++g) {
            double lo = 0.0, hi = 0.0;
            for (int i = 0; i < F; ++i)
              if (tab.bin_group[i] == g) {
                if (lo == 0.0)
                  lo = fe[i];
                hi = fe[i + 1];
              }
            if (!(lo >= 0.5 && hi <= 2.0e5))
              continue;
            int n = std::max(1, static_cast<int>(std::ceil(std::log(hi / lo) / du)));
            Hyper h;
            h.lo = lo;
            h.hi = hi;
            h.n = n;
            vector<double> v(n), st(n);
            double s_lo = INFTY, s_hi = 0.0;
            for (int j = 0; j < n; ++j) {
              double Em = lo * std::exp(std::log(hi / lo) * (j + 0.5) / n);
              probe.total(m, Em, sqrtkT0, 1.0);
              st[j] = probe.particle().macro_xs().total;
              v[j] = std::max(0.0, score_xs(m, 1.0)) + 1e-12;
              s_lo = std::min(s_lo, st[j]);
              s_hi = std::max(s_hi, st[j]);
            }
            // Classes of Sigma_t, equal in its logarithm
            const int C = std::max(1, classes);
            vector<int> cls(n);
            h.start.assign(C + 1, 0);
            h.Wc.assign(C, 0.0);
            h.Sc.assign(C, 0.0);
            double span = std::log(s_hi / s_lo);
            for (int j = 0; j < n; ++j) {
              int c = (span > 0.0)
                        ? std::min(C - 1, static_cast<int>(C * std::log(st[j] / s_lo) / span))
                        : 0;
              cls[j] = c;
              ++h.start[c + 1];
              h.Wc[c] += v[j];
              h.Sc[c] += v[j] * st[j];
            }
            for (int c = 0; c < C; ++c) {
              if (h.Wc[c] > 0.0)
                h.Sc[c] /= h.Wc[c];
              h.start[c + 1] += h.start[c];
            }
            h.order.resize(n);
            h.cum.resize(n);
            vector<int> fill(h.start.begin(), h.start.end() - 1);
            for (int j = 0; j < n; ++j)
              h.order[fill[cls[j]]++] = j;
            for (int c = 0; c < C; ++c) {
              double acc = 0.0;
              for (int q = h.start[c]; q < h.start[c + 1]; ++q) {
                acc += v[h.order[q]];
                h.cum[q] = acc;
              }
            }
            tab.hyper.emplace(static_cast<int64_t>(m) * 1024 + g, std::move(h));
          }
        }
      }
      tab.cdf[r].resize(F);
      tab.gmass[r].assign(G, 0.0);
      double c = 0.0;
      for (int i = 0; i < F; ++i) {
        double Em = std::sqrt(fe[i] * fe[i + 1]);
        int g = tab.bin_group[i];
        double phi = (g >= 0) ? field.flux(r, g) *
                                  field.shape(FrozenField::Shape::phi, r, Em)
                              : 0.0;
        double mass = field.volume(r) * phi * (fe[i + 1] - fe[i]) * it->second[i];
        c += mass;
        if (g >= 0)
          tab.gmass[r][g] += mass;
        tab.cdf[r][i] = c;
      }
      tab.wr[r] = c;
    }
  }
  const auto& wr = tab.wr;
  const auto& cdf = tab.cdf;
  VoxelOptions vo;
  vo.mode = VoxelMode::tabulated;
  vo.weights = wr;
  VoxelProposal voxel(field, vo);
  BackwardFlux backward(field);
  vector<double> E(n_E), q(n_E), psi_s, psi_f, mg_s, mg_f;
  double sum[2] = {0.0, 0.0}, sq[2] = {0.0, 0.0};
  for (int64_t i = 0; i < n_points; ++i) {
    uint64_t s = future_seed(static_cast<uint64_t>(i) * 1000003ULL + 11, seed);
    int64_t region;
    auto rd = voxel.sample(&s, region);
    int32_t mat;
    double kT, dm;
    if (!locate_point(field, rd.value, region, mat, kT, dm) || region < 0)
      fatal_error("RMC field production: point outside the field.");
    const auto& c = cdf[region];
    double mu = 2.0 * prn(&s) - 1.0, ph = 2.0 * PI * prn(&s);
    double st = std::sqrt(std::max(0.0, 1.0 - mu * mu));
    Direction u {st * std::cos(ph), st * std::sin(ph), mu};
    // Length of this cell's material behind the point, along the path
    double d_first = 0.0;
    if (du > 0.0) {
      GeometryState gs;
      gs.init_from_r_u(rd.value, u);
      if (exhaustive_find_cell(gs))
        d_first = distance_to_boundary(gs).distance();
    }
    for (int k = 0; k < n_E; ++k) {
      double x = prn(&s) * wr[region];
      int b = static_cast<int>(std::upper_bound(c.begin(), c.end(), x) - c.begin());
      b = std::min(b, F - 1);
      double mass = c[b] - (b > 0 ? c[b - 1] : 0.0);
      int g = tab.bin_group[b];
      auto hy = (du > 0.0 && g >= 0)
                  ? tab.hyper.find(static_cast<int64_t>(mat) * 1024 + g)
                  : tab.hyper.end();
      if (hy != tab.hyper.end()) {
        // The group by its lifted mass; the class of Sigma_t by the flux a
        // path with d_first cm of this material behind it would see,
        //   W_c [(1 - exp(-S_c d)) / S_c + exp(-S_c d) / sigma_e];
        // the energy within the class by the score's cross section
        const Hyper& h = hy->second;
        const int C = static_cast<int>(h.Wc.size());
        double pc[64], tot = 0.0;
        for (int c = 0; c < C; ++c) {
          double S = h.Sc[c], t = std::exp(-S * d_first);
          pc[c] = (h.Wc[c] > 0.0) ? h.Wc[c] * ((1.0 - t) / S + t / sigma_e) : 0.0;
          tot += pc[c];
        }
        double y = prn(&s) * tot;
        int c = 0;
        for (; c < C - 1; ++c) {
          if (y < pc[c])
            break;
          y -= pc[c];
        }
        while (c > 0 && !(pc[c] > 0.0))
          --c;
        double z = prn(&s) * h.Wc[c];
        auto first = h.cum.begin() + h.start[c], last = h.cum.begin() + h.start[c + 1];
        int pos = static_cast<int>(std::upper_bound(first, last, z) - h.cum.begin());
        pos = std::min(pos, h.start[c + 1] - 1);
        int j = h.order[pos];
        double wj = h.cum[pos] - (pos > h.start[c] ? h.cum[pos - 1] : 0.0);
        double lr = std::log(h.hi / h.lo);
        double e0 = h.lo * std::exp(lr * j / h.n), e1 = h.lo * std::exp(lr * (j + 1) / h.n);
        E[k] = e0 + (e1 - e0) * prn(&s);
        q[k] = tab.gmass[region][g] / wr[region] * (pc[c] / tot) * wj / h.Wc[c] / (e1 - e0);
      } else {
        E[k] = fe[b] + (fe[b + 1] - fe[b]) * prn(&s);
        q[k] = mass / wr[region] / (fe[b + 1] - fe[b]);
      }
    }
    backward.evaluate_all(
      rd.value, u, E, nullptr, tail, &s, psi_s, psi_f, mg_s, mg_f);
    double sc[2] = {0.0, 0.0};
    for (int k = 0; k < n_E; ++k) {
      if (!(q[k] > 0.0))
        continue;
      probe.total(mat, E[k], kT, dm);
      double f = score_xs(mat, dm) * 4.0 * PI / (rd.density * q[k] * n_E);
      sc[0] += f * psi_s[k];
      sc[1] += f * psi_f[k];
    }
    for (int y = 0; y < 2; ++y) {
      sum[y] += sc[y];
      sq[y] += sc[y] * sc[y];
    }
  }
  for (int y = 0; y < 2; ++y) {
    X[y] = sum[y] / n_points;
    var[y] = (n_points > 1)
               ? (sq[y] / n_points - X[y] * X[y]) / (n_points - 1)
               : 0.0;
  }
}

void field_first_flight_rates(const FrozenField& field, int64_t n_rays,
  int n_E, const TailOptions& tail, uint64_t seed, double du, double sigma_e,
  double rate[4], double var[4], const MGTables* mg, double mg_rate[4],
  double diff_var[4], const double* eta, double eta_f, int n_out,
  double worth[4])
{
  // With eta (an importance by material and outgoing group, [materials x
  // groups]) and eta_f (that of a fission neutron, per unit nu-fission), the
  // rays also score the importance of their first-collision emission,
  //   sum over segments of collided weight times
  //     [scattering production / Sigma_t * mean eta of the outgoing group
  //      + nu Sigma_f / Sigma_t * eta_f],
  // with CE data (the outgoing group from n_out forced scatterings per
  // material and energy) and with the multigroup data of the energy's
  // group. worth = (CE mean, multigroup mean, variance of the CE mean,
  // variance of the mean difference).
  // With mg, the same rays are also scored with the multigroup cross
  // sections of the energy's group (mg_rate), and diff_var is the variance
  // of the mean of the CE score minus the multigroup score. The multigroup
  // rates of the field's own emission are known exactly (the field is their
  // fixed point), so rate - mg_rate + exact is a correlated estimate.
  // rate[2 * tag + x] = int dr dE dOmega Q_tag(r, E) / (4 pi) A_x(r, Omega, E),
  // x = 0 nu-fission, 1 net loss, with A_x the expected first-collision
  // score of a neutron born at r towards Omega at E:
  //   A_x = sum over the ray's segments of (Sigma_x / Sigma_t)
  //         (exp(-tau_in) - exp(-tau_out)).
  // The ray is integrated analytically, so the position of the collision
  // carries no noise, and it needs only the material of each segment. The
  // source point is drawn from the field's own emission times a rational
  // approximation of the loss probability,
  //   p(E) = Sigma_loss,F / (Sigma_t,F + sigma_e)
  //          + sigma_e / (Sigma_t,F + sigma_e) (Sigma_loss / Sigma_t)_other,
  // F the fissionable material, tabulated on sub-bins of lethargy width du
  // of the lifts' fine bins. n_E energies share a ray.
  const int64_t R = field.n_regions();
  const auto& fe = field.fine_edges();
  const int F = static_cast<int>(fe.size()) - 1;
  const double sqrtkT0 = std::sqrt(K_BOLTZMANN * 293.6);
  XsProbe probe;
  ChannelRegistry registry;
  auto loss_xs = [&](int32_t m, double dm) {
    // Below 1 MeV no reaction multiplies neutrons: the loss is absorption
    // and, with an energy cutoff, the scatterings that leave the neutron
    // below it (OpenMC kills those)
    if (probe.E() < 1.0e6)
      return probe.particle().macro_xs().absorption + cutoff_kill_xs(probe, m, dm);
    double loss = probe.particle().macro_xs().total;
    for (const auto& c : registry.channels(m))
      if (c.kind != ChannelKind::fission)
        loss -= ChannelRegistry::production(c, dm, probe);
    return loss;
  };
  struct Tables {
    const FrozenField* field {nullptr};
    double du {0.0}, sigma_e {0.0};
    size_t F {0};
    vector<int> start;        //!< [F + 1] first sub-bin of each fine bin
    vector<double> e_lo, e_hi; //!< sub-bin edges
    vector<double> p;         //!< proposal factor of each sub-bin
    vector<double> cum;       //!< cumulative p dE within each fine bin
    vector<int> bin_group;
    vector<double> wr;
    vector<double> wr_opt;      //!< region weights after the pilot
    vector<vector<double>> cdf; //!< [region][fine bin]
  };
  static Tables tab;
  if (tab.field != &field || tab.du != du || tab.sigma_e != sigma_e ||
      tab.F != static_cast<size_t>(F)) {
    tab = Tables();
    tab.field = &field;
    tab.du = du;
    tab.sigma_e = sigma_e;
    tab.F = F;
    vector<int32_t> fis, other;
    for (int64_t r = 0; r < R; ++r) {
      int32_t m = field.region_material(r);
      if (m == MATERIAL_VOID)
        continue;
      auto& v = model::materials[m]->fissionable() ? fis : other;
      if (std::find(v.begin(), v.end(), m) == v.end())
        v.push_back(m);
    }
    tab.start.assign(F + 1, 0);
    tab.bin_group.resize(F);
    vector<double> S(F, 0.0);
    for (int i = 0; i < F; ++i) {
      tab.bin_group[i] = field.group(std::sqrt(fe[i] * fe[i + 1]));
      double lr = std::log(fe[i + 1] / std::max(fe[i], 1e-11));
      int n = (fe[i] > 0.0 && du > 0.0)
                ? std::max(1, static_cast<int>(std::ceil(lr / du)))
                : 1;
      n = std::min(n, 4096);
      double c = 0.0;
      for (int j = 0; j < n; ++j) {
        double e0 = (fe[i] > 0.0) ? fe[i] * std::exp(lr * j / n)
                                  : fe[i] + (fe[i + 1] - fe[i]) * j / n;
        double e1 = (fe[i] > 0.0) ? fe[i] * std::exp(lr * (j + 1) / n)
                                  : fe[i] + (fe[i + 1] - fe[i]) * (j + 1) / n;
        double Em = 0.5 * (e0 + e1);
        double pf = 0.0, stf = 0.0;
        for (int32_t m : fis) {
          probe.total(m, Em, sqrtkT0, 1.0);
          double st = probe.particle().macro_xs().total;
          pf += std::max(0.0, loss_xs(m, 1.0)) / (st + sigma_e);
          stf += st;
        }
        if (!fis.empty()) {
          pf /= fis.size();
          stf /= fis.size();
        }
        double po = 0.0;
        for (int32_t m : other) {
          probe.total(m, Em, sqrtkT0, 1.0);
          double st = probe.particle().macro_xs().total;
          po += (st > 0.0) ? std::max(0.0, loss_xs(m, 1.0)) / st : 0.0;
        }
        if (!other.empty())
          po /= other.size();
        double pj = pf + (fis.empty() ? 1.0 : sigma_e / (stf + sigma_e)) * po + 1e-9;
        if (!(sigma_e > 0.0))
          pj = 1.0; // energies from the emission itself
        c += pj * (e1 - e0);
        tab.e_lo.push_back(e0);
        tab.e_hi.push_back(e1);
        tab.p.push_back(pj);
        tab.cum.push_back(c);
      }
      S[i] = c;
      tab.start[i + 1] = tab.start[i] + n;
    }
    tab.wr.assign(R, 0.0);
    tab.cdf.resize(R);
    for (int64_t r = 0; r < R; ++r) {
      if (field.region_material(r) == MATERIAL_VOID)
        continue;
      tab.cdf[r].resize(F);
      double c = 0.0;
      for (int i = 0; i < F; ++i) {
        int g = tab.bin_group[i];
        double Em = std::sqrt(std::max(fe[i], 1e-11) * fe[i + 1]);
        double q = (g >= 0) ? field.evaluate(r, Tag::s, Em) +
                                field.evaluate(r, Tag::f, Em)
                            : 0.0;
        c += std::max(0.0, q) * S[i];
        tab.cdf[r][i] = c;
      }
      tab.wr[r] = c * field.volume(r);
    }
  }
  KernelScratch scratch;
  const double survive = 0.25;
  struct Xs {
    int32_t mat {-2};
    double total, ratio[2];
    double mg_total, mg_ratio[2];
    double w_ce, w_mg; //!< importance of the emission per collision
  };
  // Mean importance of the outgoing group of a scattering at the probe's
  // state, per unit scattering production: forced scatterings off a nuclide
  // drawn by its scattering cross section, with their yields
  auto scatter_eta = [&](int32_t m, double Ein, Direction u, double sqrtkT,
                       double dm, uint64_t* seed) {
    const Material& mat = *model::materials[m];
    double acc = 0.0, wsum = 0.0;
    for (int o = 0; o < n_out; ++o) {
      probe.total(m, Ein, sqrtkT, dm);
      Particle& p = probe.scratch();
      double tot = 0.0;
      for (size_t i = 0; i < mat.nuclide_.size(); ++i) {
        const auto& mx = p.neutron_xs(mat.nuclide_[i]);
        tot += mat.atom_density(i, dm) * (mx.total - mx.absorption);
      }
      if (!(tot > 0.0))
        return 0.0;
      double x = prn(seed) * tot;
      int i_nuc = mat.nuclide_.back();
      for (size_t i = 0; i < mat.nuclide_.size(); ++i) {
        const auto& mx = p.neutron_xs(mat.nuclide_[i]);
        x -= mat.atom_density(i, dm) * (mx.total - mx.absorption);
        if (x < 0.0) {
          i_nuc = mat.nuclide_[i];
          break;
        }
      }
      p.u() = u;
      p.E() = probe.E();
      p.wgt() = 1.0;
      p.stream() = STREAM_TRACKING;
      p.seeds(STREAM_TRACKING) = *seed;
      p.local_secondary_bank().clear();
      p.n_secondaries() = 0;
      size_t before = p.local_secondary_bank().size();
      scatter(p, i_nuc);
      double y = p.wgt() * (1.0 + static_cast<double>(p.local_secondary_bank().size() - before));
      int go = field.group(p.E());
      *seed = p.seeds(STREAM_TRACKING);
      p.local_secondary_bank().clear();
      p.n_secondaries() = 0;
      if (go >= 0)
        acc += y * eta[static_cast<size_t>(m) * field.n_groups() + go];
      wsum += y;
    }
    return (wsum > 0.0) ? acc / wsum : 0.0;
  };
  const int G = field.n_groups();
  vector<double> E(n_E), wE(n_E), T(n_E), acc(2 * n_E), Tm(n_E), accm(2 * n_E),
    accw(2 * n_E);
  vector<int> live(n_E);
  vector<Xs> xs(4 * n_E);
  // One ray: its region and its four scores
  double ray_worth[2];
  auto ray = [&](const VoxelProposal& voxel, uint64_t s, int64_t& region,
               double sc[4], double scm[4]) {
    auto rd = voxel.sample(&s, region);
    int32_t mat0;
    double kT0, dm0;
    if (!locate_point(field, rd.value, region, mat0, kT0, dm0) || region < 0)
      fatal_error("RMC first-flight rates: point outside the field.");
    const auto& c = tab.cdf[region];
    const double tot = c[F - 1];
    double share[2][64];
    for (int k = 0; k < n_E; ++k) {
      double x = prn(&s) * tot;
      int b = static_cast<int>(std::upper_bound(c.begin(), c.end(), x) - c.begin());
      b = std::min(b, F - 1);
      int j0 = tab.start[b], j1 = tab.start[b + 1];
      double top = tab.cum[j1 - 1];
      double y = prn(&s) * top;
      int j = static_cast<int>(
        std::upper_bound(tab.cum.begin() + j0, tab.cum.begin() + j1, y) -
        tab.cum.begin());
      j = std::min(j, j1 - 1);
      E[k] = tab.e_lo[j] + (tab.e_hi[j] - tab.e_lo[j]) * prn(&s);
      double qs = std::max(0.0, field.evaluate(region, Tag::s, E[k]));
      double qf = std::max(0.0, field.evaluate(region, Tag::f, E[k]));
      // Proposal density per unit energy given the region, from the bin's
      // tabulated emission (at its midpoint) and the sub-bin's factor
      double Em = std::sqrt(std::max(fe[b], 1e-11) * fe[b + 1]);
      double qb = std::max(0.0, field.evaluate(region, Tag::s, Em) +
                                  field.evaluate(region, Tag::f, Em));
      double dens = qb * tab.p[j] / tot;
      // 4 pi Q_t(r, E) / (spatial density * energy density * n_E)
      double w = (dens > 0.0) ? 4.0 * PI / (rd.density * dens * n_E) : 0.0;
      share[0][k] = w * qs;
      share[1][k] = w * qf;
      wE[k] = w;
      T[k] = 1.0;
      Tm[k] = 1.0;
      live[k] = 1;
      acc[2 * k] = acc[2 * k + 1] = 0.0;
      accm[2 * k] = accm[2 * k + 1] = 0.0;
      accw[2 * k] = accw[2 * k + 1] = 0.0;
      for (int a = 0; a < 4; ++a)
        xs[4 * k + a].mat = -2;
    }
    double mu = 2.0 * prn(&s) - 1.0, ph = 2.0 * PI * prn(&s);
    double st = std::sqrt(std::max(0.0, 1.0 - mu * mu));
    Direction u {st * std::cos(ph), st * std::sin(ph), mu};
    Particle& g = scratch.scratch();
    g.r() = rd.value;
    g.u() = u;
    g.r_last() = rd.value;
    g.u_last() = u;
    g.wgt() = 1.0;
    g.surface() = SURFACE_NONE;
    g.n_coord() = 1;
    if (!exhaustive_find_cell(g))
      fatal_error("RMC first-flight rates: source point not in a cell.");
    int n_live = n_E;
    for (int64_t crossings = 0; crossings < tail.max_segments && n_live > 0;
         ++crossings) {
      const Cell& cell = *model::cells[g.lowest_coord().cell()];
      int32_t inst = g.cell_instance();
      int32_t m = cell.material(inst);
      g.boundary() = distance_to_boundary(g);
      double len = g.boundary().distance();
      if (m != MATERIAL_VOID) {
        for (int k = 0; k < n_E; ++k) {
          if (!live[k])
            continue;
          Xs* e = nullptr;
          for (int a = 0; a < 4; ++a) {
            Xs& cand = xs[4 * k + a];
            if (cand.mat == m) {
              e = &cand;
              break;
            }
            if (cand.mat == -2 || a == 3) {
              cand.mat = m;
              probe.total(m, E[k], cell.sqrtkT(inst), cell.density_mult(inst));
              const auto& mx = probe.particle().macro_xs();
              cand.total = mx.total;
              cand.ratio[0] = (mx.total > 0.0) ? mx.nu_fission / mx.total : 0.0;
              cand.ratio[1] = (mx.total > 0.0)
                                ? loss_xs(m, cell.density_mult(inst)) / mx.total
                                : 0.0;
              if (mg) {
                int gi = field.group(E[k]);
                double st = mg->sigma_t(m, cell.sqrtkT(inst), gi);
                double out = 0.0;
                for (int go = 0; go < G; ++go)
                  out += mg->nu_sigma_s(m, cell.sqrtkT(inst), gi, go);
                cand.mg_total = st;
                cand.mg_ratio[0] =
                  (st > 0.0) ? mg->nu_sigma_f(m, cell.sqrtkT(inst), gi) / st : 0.0;
                cand.mg_ratio[1] = (st > 0.0) ? (st - out) / st : 0.0;
                if (eta) {
                  double em = 0.0;
                  for (int go = 0; go < G; ++go)
                    em += mg->nu_sigma_s(m, cell.sqrtkT(inst), gi, go) *
                          eta[static_cast<size_t>(m) * G + go];
                  cand.w_mg = (st > 0.0) ? em / st + cand.mg_ratio[0] * eta_f : 0.0;
                  double r_nf = cand.ratio[0], r_loss = cand.ratio[1];
                  double ec = scatter_eta(m, E[k], g.u(), cell.sqrtkT(inst),
                    cell.density_mult(inst), &s);
                  cand.w_ce = (1.0 - r_loss) * ec + r_nf * eta_f;
                }
              }
              e = &cand;
              break;
            }
          }
          double t_out = T[k] * std::exp(-e->total * len);
          double d = T[k] - t_out;
          acc[2 * k] += e->ratio[0] * d;
          acc[2 * k + 1] += e->ratio[1] * d;
          T[k] = t_out;
          if (mg) {
            double tm = Tm[k] * std::exp(-e->mg_total * len);
            accm[2 * k] += e->mg_ratio[0] * (Tm[k] - tm);
            accm[2 * k + 1] += e->mg_ratio[1] * (Tm[k] - tm);
            if (eta) {
              accw[2 * k] += e->w_ce * d;
              accw[2 * k + 1] += e->w_mg * (Tm[k] - tm);
            }
            Tm[k] = tm;
          }
          // The roulette acts on both transmissions with one random number
          if (std::abs(T[k]) < tail.cutoff &&
              (!mg || std::abs(Tm[k]) < tail.cutoff)) {
            if (prn(&s) < survive) {
              T[k] /= survive;
              Tm[k] /= survive;
            } else {
              live[k] = 0;
              --n_live;
            }
          }
        }
      }
      if (n_live == 0)
        break;
      for (int lev = 0; lev < g.n_coord(); ++lev)
        g.coord(lev).r() += len * g.coord(lev).u();
      g.event_cross_surface();
      if (!g.alive())
        break;
    }
    for (int a = 0; a < 4; ++a)
      sc[a] = scm[a] = 0.0;
    for (int k = 0; k < n_E; ++k)
      for (int t = 0; t < 2; ++t)
        for (int x = 0; x < 2; ++x) {
          sc[2 * t + x] += share[t][k] * acc[2 * k + x];
          scm[2 * t + x] += share[t][k] * accm[2 * k + x];
        }
    ray_worth[0] = ray_worth[1] = 0.0;
    for (int k = 0; k < n_E; ++k)
      for (int x = 0; x < 2; ++x)
        ray_worth[x] += (share[0][k] + share[1][k]) * accw[2 * k + x];
  };
  // Pilot, once per field: the root mean square of the total loss score by
  // region. Regions are then drawn in proportion to their emission-based
  // weight times that, which is the best allocation for the loss
  if (tab.wr_opt.empty()) {
    VoxelOptions vo;
    vo.mode = VoxelMode::tabulated;
    vo.weights = tab.wr;
    VoxelProposal voxel(field, vo);
    vector<double> s2(R, 0.0);
    vector<int64_t> cnt(R, 0);
    const int64_t n_pilot = 20 * R + 20000;
    for (int64_t i = 0; i < n_pilot; ++i) {
      int64_t region;
      double sc[4], scm[4];
      ray(voxel, future_seed(static_cast<uint64_t>(i) * 1000003ULL + 17, 987654321ULL),
        region, sc, scm);
      double v = sc[1] + sc[3];
      s2[region] += v * v;
      ++cnt[region];
    }
    double mean_rms = 0.0;
    int64_t n_r = 0;
    for (int64_t r = 0; r < R; ++r)
      if (cnt[r] > 0) {
        mean_rms += std::sqrt(s2[r] / cnt[r]);
        ++n_r;
      }
    mean_rms = (n_r > 0) ? mean_rms / n_r : 1.0;
    tab.wr_opt = tab.wr;
    for (int64_t r = 0; r < R; ++r) {
      // Regions with few pilot rays keep the average factor; a floor keeps
      // every region's density positive
      double f = (cnt[r] >= 20) ? std::sqrt(s2[r] / cnt[r]) : mean_rms;
      tab.wr_opt[r] *= std::max(f, 0.05 * mean_rms);
    }
  }
  VoxelOptions vo;
  vo.mode = VoxelMode::tabulated;
  vo.weights = tab.wr_opt;
  VoxelProposal voxel(field, vo);
  double sum[4] = {0.0, 0.0, 0.0, 0.0}, sq[4] = {0.0, 0.0, 0.0, 0.0};
  double summ[4] = {0.0, 0.0, 0.0, 0.0}, sqd[4] = {0.0, 0.0, 0.0, 0.0};
  double ws[4] = {0.0, 0.0, 0.0, 0.0};
  for (int64_t i = 0; i < n_rays; ++i) {
    int64_t region;
    double sc[4], scm[4];
    ray(voxel, future_seed(static_cast<uint64_t>(i) * 1000003ULL + 13, seed), region, sc,
      scm);
    for (int a = 0; a < 4; ++a) {
      sum[a] += sc[a];
      sq[a] += sc[a] * sc[a];
      summ[a] += scm[a];
      sqd[a] += (sc[a] - scm[a]) * (sc[a] - scm[a]);
    }
    ws[0] += ray_worth[0];
    ws[1] += ray_worth[1];
    ws[2] += ray_worth[0] * ray_worth[0];
    ws[3] += (ray_worth[0] - ray_worth[1]) * (ray_worth[0] - ray_worth[1]);
  }
  if (worth && n_rays > 1) {
    double mc = ws[0] / n_rays, mm = ws[1] / n_rays;
    worth[0] = mc;
    worth[1] = mm;
    worth[2] = (ws[2] / n_rays - mc * mc) / (n_rays - 1);
    worth[3] = (ws[3] / n_rays - (mc - mm) * (mc - mm)) / (n_rays - 1);
  }
  if (mg)
    for (int a = 0; a < 4; ++a) {
      mg_rate[a] = summ[a] / n_rays;
      double dm = (sum[a] - summ[a]) / n_rays;
      diff_var[a] = (n_rays > 1) ? (sqd[a] / n_rays - dm * dm) / (n_rays - 1) : 0.0;
    }
  for (int a = 0; a < 4; ++a) {
    rate[a] = sum[a] / n_rays;
    var[a] = (n_rays > 1)
               ? (sq[a] / n_rays - rate[a] * rate[a]) / (n_rays - 1)
               : 0.0;
  }
}

void forward_residual_bins(const FrozenField& field, const MGTables& mg,
  int64_t n_rays, int n_E, int n_out, double cutoff, uint64_t seed,
  const ForwardBins& fb, bool mg_only, double* diff, double* low, int n_out_f)
{
  if (n_out_f <= 0)
    n_out_f = n_out;
  // The field's first-collision emission by netting bin, from forward rays.
  // A source neutron is drawn from the field's emission and its ray is
  // integrated analytically. The emission of its first collision is
  // deposited by (outgoing tag, zone, energy bin, direction bin):
  //
  // - CE: the collided weight per zone with CE cross sections; the outgoing
  //   energy bin and direction bin of a scattering, and the outgoing energy
  //   bin of a fission neutron, from n_out forced collisions (OpenMC's
  //   scatter(), and sample_fission_neutron() off a nuclide drawn by nu
  //   sigma_f) per material and source energy;
  // - multigroup: the collided weight with the multigroup cross sections of
  //   the source energy's group, nu Sigma_s(g -> g') or chi_g' nu Sigma_f
  //   out, spread over the energy bins of g' with the lift's mass fractions,
  //   isotropic.
  //
  // diff[src][bin] is the mean CE deposit minus the multigroup one (on the
  // same rays, energies and roulette), low[src][bin] the mean multigroup
  // deposit, per source tag src. With mg_only, the CE part is skipped
  // (diff is zero) and each ray carries every group of the source exactly
  // (group-integrated emission), so low has no energy noise.
  // bin = ((tag * n_zone + zone) * NE + e) * D + d, D = n_mu * n_phi (d = 0
  // for tag f). Tag f deposits are productions (no 1 / k).
  const int64_t R = field.n_regions();
  const int G = field.n_groups();
  const int D = fb.n_mu * fb.n_phi;
  const int NE = fb.n_ebin;
  const int n_zone = fb.n_zone;
  const int64_t NB = static_cast<int64_t>(2) * n_zone * NE * D;
  const auto& fe = field.fine_edges();
  const int F = static_cast<int>(fe.size()) - 1;
  const int n_mat = static_cast<int>(model::materials.size());
  std::fill(diff, diff + 2 * NB, 0.0);
  std::fill(low, low + 2 * NB, 0.0);
  // Energy bins of each group
  vector<vector<int>> bins_of(G);
  {
    vector<int> e2g(NE, -1);
    for (int i = 0; i < F; ++i) {
      int g = field.group(std::sqrt(std::max(fe[i], 1e-11) * fe[i + 1]));
      int e = fb.fine2e[i];
      if (g >= 0 && e >= 0 && e < NE)
        e2g[e] = g;
    }
    for (int e = 0; e < NE; ++e)
      if (e2g[e] >= 0)
        bins_of[e2g[e]].push_back(e);
  }
  auto ebin = [&](double E) {
    int i = static_cast<int>(std::upper_bound(fe.begin(), fe.end(), E) - fe.begin()) - 1;
    return (i >= 0 && i < F) ? fb.fine2e[i] : -1;
  };
  auto dbin = [&](Direction uo) {
    int imu = std::min(fb.n_mu - 1,
      std::max(0, static_cast<int>((uo.z + 1.0) * 0.5 * fb.n_mu)));
    double phi = std::atan2(uo.y, uo.x);
    if (phi < 0.0)
      phi += 2.0 * PI;
    int iph = std::min(fb.n_phi - 1,
      std::max(0, static_cast<int>(phi / (2.0 * PI) * fb.n_phi)));
    return imu * fb.n_phi + iph;
  };
  XsProbe probe;
  ChannelRegistry registry;
  struct Tables {
    const FrozenField* field {nullptr};
    vector<double> wr;
    vector<vector<double>> cdf;
  };
  static Tables tab;
  if (tab.field != &field || tab.wr.size() != static_cast<size_t>(R)) {
    tab = Tables();
    tab.field = &field;
    tab.wr.assign(R, 0.0);
    tab.cdf.resize(R);
    for (int64_t r = 0; r < R; ++r) {
      if (field.region_material(r) == MATERIAL_VOID)
        continue;
      tab.cdf[r].resize(F);
      double c = 0.0;
      for (int i = 0; i < F; ++i) {
        double Em = 0.5 * (fe[i] + fe[i + 1]);
        double q = (field.group(Em) >= 0)
                     ? field.evaluate(r, Tag::s, Em) + field.evaluate(r, Tag::f, Em)
                     : 0.0;
        c += std::max(0.0, q) * (fe[i + 1] - fe[i]);
        tab.cdf[r][i] = c;
      }
      tab.wr[r] = c * field.volume(r);
    }
  }
  VoxelOptions vo;
  vo.mode = VoxelMode::tabulated;
  vo.weights = tab.wr;
  VoxelProposal voxel(field, vo);
  CharacteristicTracer tracer(field);
  SegmentList seg;
  const double survive = 0.25;
  struct Out {
    int e, d;
    double w;
  };
  struct Xs {
    int32_t mat {-2};
    double total, r_nf, r_scat;
    double mg_total, mg_nf;
    vector<Out> out;  //!< CE outgoing states of a scattering (weights sum 1)
    vector<Out> fout; //!< CE outgoing energy bins of a fission neutron
  };
  const int K = mg_only ? G : n_E;
  vector<double> E(K), T(K), Tm(K), share(2 * K);
  vector<int> live(K), gin(K);
  vector<Xs> xs(4 * K);
  vector<double> cce(static_cast<size_t>(K) * n_zone), cmg(cce.size());
  vector<int32_t> zone_mat(n_zone, MATERIAL_VOID);
  for (int64_t r = 0; r < R; ++r)
    zone_mat[fb.zone[r]] = field.region_material(r);
  const double sqrtkT0 = std::sqrt(K_BOLTZMANN * 293.6);

  // Forced collisions at the probe's state: n_out outgoing states
  auto forced = [&](Xs& cand, int32_t m, double Ein, Direction u, double sqrtkT,
                  double dm, uint64_t* sd) {
    cand.out.clear();
    cand.fout.clear();
    const Material& mat = *model::materials[m];
    for (int pass = 0; pass < 2; ++pass) {
      // pass 0: scattering, nuclide by its scattering cross section;
      // pass 1: fission, nuclide by nu sigma_f
      if (pass == 1 && !(cand.r_nf > 0.0))
        break;
      double wsum = 0.0;
      auto& dst = (pass == 0) ? cand.out : cand.fout;
      // Cross sections once per material and energy; every forced collision
      // restarts from the incident state
      probe.total(m, Ein, sqrtkT, dm);
      const int n_o = (pass == 0) ? n_out : n_out_f;
      for (int o = 0; o < n_o; ++o) {
        Particle& p = probe.scratch();
        double ts = 0.0;
        for (size_t n = 0; n < mat.nuclide_.size(); ++n) {
          const auto& nx = p.neutron_xs(mat.nuclide_[n]);
          double x = (pass == 0) ? nx.total - nx.absorption : nx.nu_fission;
          ts += mat.atom_density(n, dm) * x;
        }
        if (!(ts > 0.0))
          break;
        double x = prn(sd) * ts;
        int i_nuc = mat.nuclide_.back();
        for (size_t n = 0; n < mat.nuclide_.size(); ++n) {
          const auto& nx = p.neutron_xs(mat.nuclide_[n]);
          x -= mat.atom_density(n, dm) *
               ((pass == 0) ? nx.total - nx.absorption : nx.nu_fission);
          if (x < 0.0) {
            i_nuc = mat.nuclide_[n];
            break;
          }
        }
        p.u() = u;
        p.E() = probe.E();
        p.E_last() = probe.E();
        p.wgt() = 1.0;
        p.stream() = STREAM_TRACKING;
        p.seeds(STREAM_TRACKING) = *sd;
        p.local_secondary_bank().clear();
        p.n_secondaries() = 0;
        double y = 1.0;
        double Eo;
        Direction uo {0.0, 0.0, 1.0};
        if (pass == 0) {
          scatter(p, i_nuc);
          y = p.wgt() * (1.0 + static_cast<double>(p.local_secondary_bank().size()));
          Eo = p.E();
          uo = p.u();
        } else {
          const Reaction& rx = sample_fission(i_nuc, p);
          SourceSite site;
          sample_fission_neutron(i_nuc, rx, &site, p);
          Eo = site.E;
        }
        *sd = p.seeds(STREAM_TRACKING);
        p.local_secondary_bank().clear();
        p.n_secondaries() = 0;
        int e = ebin(Eo);
        if (e >= 0)
          dst.push_back({e, (pass == 0) ? dbin(uo) : 0, y});
        wsum += y;
      }
      for (auto& o : dst)
        o.w /= (wsum > 0.0) ? wsum : 1.0;
    }
  };

  for (int64_t i = 0; i < n_rays; ++i) {
    uint64_t s = future_seed(static_cast<uint64_t>(i) * 1000003ULL + 19, seed);
    int64_t region;
    auto rd = voxel.sample(&s, region);
    int32_t mat0;
    double kT0, dm0;
    if (!locate_point(field, rd.value, region, mat0, kT0, dm0) || region < 0)
      fatal_error("RMC forward residual: point outside the field.");
    const auto& c = tab.cdf[region];
    const double tot = c[F - 1];
    double mu = 2.0 * prn(&s) - 1.0, ph = 2.0 * PI * prn(&s);
    double st = std::sqrt(std::max(0.0, 1.0 - mu * mu));
    Direction u {st * std::cos(ph), st * std::sin(ph), mu};
    if (mg_only) {
      // Every group of the source, exactly: share = Q_t,g / density
      for (int g = 0; g < G; ++g) {
        E[g] = 0.0;
        gin[g] = g;
        share[2 * g] = field.emission(region, Tag::s, g) / rd.density;
        share[2 * g + 1] = field.emission(region, Tag::f, g) / rd.density;
      }
    } else {
      double shift = prn(&s);
      for (int k = 0; k < K; ++k) {
        double x = (k + shift) / K * tot;
        int b = static_cast<int>(std::upper_bound(c.begin(), c.end(), x) - c.begin());
        b = std::min(b, F - 1);
        E[k] = fe[b] + (fe[b + 1] - fe[b]) * prn(&s);
        double qs = std::max(0.0, field.evaluate(region, Tag::s, E[k]));
        double qf = std::max(0.0, field.evaluate(region, Tag::f, E[k]));
        double Em = 0.5 * (fe[b] + fe[b + 1]);
        double qb = std::max(0.0, field.evaluate(region, Tag::s, Em) +
                                    field.evaluate(region, Tag::f, Em));
        double dens = qb / tot;
        double w = (dens > 0.0) ? 4.0 * PI / (rd.density * dens * K) : 0.0;
        share[2 * k] = w * qs;
        share[2 * k + 1] = w * qf;
        gin[k] = field.group(E[k]);
      }
    }
    for (int k = 0; k < K; ++k) {
      T[k] = Tm[k] = 1.0;
      live[k] = (gin[k] >= 0 && (share[2 * k] != 0.0 || share[2 * k + 1] != 0.0));
      for (int a = 0; a < 4; ++a)
        xs[4 * k + a].mat = -2;
    }
    int n_live = 0;
    for (int k = 0; k < K; ++k)
      n_live += live[k];
    std::fill(cce.begin(), cce.end(), 0.0);
    std::fill(cmg.begin(), cmg.end(), 0.0);
    tracer.begin(rd.value, u);
    while (n_live > 0) {
      tracer.extend(32, seg);
      if (seg.size() == 0)
        break;
      for (int q = 0; q < seg.size() && n_live > 0; ++q) {
        int32_t m = seg.material[q];
        if (m == MATERIAL_VOID)
          continue;
        double len = seg.length[q];
        int z = (seg.region[q] >= 0) ? fb.zone[seg.region[q]] : -1;
        for (int k = 0; k < K; ++k) {
          if (!live[k])
            continue;
          Xs* e = nullptr;
          for (int a = 0; a < 4; ++a) {
            Xs& cand = xs[4 * k + a];
            if (cand.mat == m) {
              e = &cand;
              break;
            }
            if (cand.mat == -2 || a == 3) {
              cand.mat = m;
              cand.mg_total = mg.sigma_t(m, seg.sqrtkT[q], gin[k]);
              cand.mg_nf = (cand.mg_total > 0.0)
                             ? mg.nu_sigma_f(m, seg.sqrtkT[q], gin[k]) / cand.mg_total
                             : 0.0;
              if (!mg_only) {
                probe.total(m, E[k], seg.sqrtkT[q], seg.density_mult[q]);
                const auto& mx = probe.particle().macro_xs();
                cand.total = mx.total;
                cand.r_nf = (mx.total > 0.0) ? mx.nu_fission / mx.total : 0.0;
                double prod = 0.0;
                if (E[k] < 1.0e6)
                  prod = mx.total - mx.absorption;
                else
                  for (const auto& ch : registry.channels(m))
                    if (ch.kind != ChannelKind::fission)
                      prod += ChannelRegistry::production(ch, seg.density_mult[q], probe);
                cand.r_scat = (mx.total > 0.0) ? prod / mx.total : 0.0;
                forced(cand, m, E[k], u, seg.sqrtkT[q], seg.density_mult[q], &s);
              } else {
                cand.total = 0.0;
              }
              e = &cand;
              break;
            }
          }
          double tm = Tm[k] * std::exp(-e->mg_total * len);
          double t_out = mg_only ? 0.0 : T[k] * std::exp(-e->total * len);
          if (z >= 0) {
            if (!mg_only)
              cce[static_cast<size_t>(k) * n_zone + z] += T[k] - t_out;
            cmg[static_cast<size_t>(k) * n_zone + z] += Tm[k] - tm;
          }
          T[k] = t_out;
          Tm[k] = tm;
          if ((mg_only || T[k] < cutoff) && Tm[k] < cutoff) {
            if (prn(&s) < survive) {
              T[k] /= survive;
              Tm[k] /= survive;
            } else {
              live[k] = 0;
              --n_live;
            }
          }
        }
      }
    }
    // Deposit the first-collision emission of every (energy, zone)
    for (int k = 0; k < K; ++k) {
      if (gin[k] < 0)
        continue;
      for (int z = 0; z < n_zone; ++z) {
        double cc = cce[static_cast<size_t>(k) * n_zone + z];
        double cm = cmg[static_cast<size_t>(k) * n_zone + z];
        if (cc == 0.0 && cm == 0.0)
          continue;
        int32_t m = zone_mat[z];
        const Xs* e = nullptr;
        for (int a = 0; a < 4; ++a)
          if (xs[4 * k + a].mat == m)
            e = &xs[4 * k + a];
        if (!e || m < 0 || m >= n_mat)
          continue;
        const double* frac_s = fb.frac + (static_cast<int64_t>(0) * n_mat + m) * NE;
        const double* frac_f = fb.frac + (static_cast<int64_t>(1) * n_mat + m) * NE;
        for (int src = 0; src < 2; ++src) {
          double w = share[2 * k + src];
          if (w == 0.0)
            continue;
          double* dd = diff + src * NB;
          double* ll = low + src * NB;
          int64_t base_s = static_cast<int64_t>(z) * NE * D;
          int64_t base_f = (static_cast<int64_t>(n_zone) + z) * NE * D;
          if (!mg_only) {
            for (const auto& o : e->out)
              dd[base_s + static_cast<int64_t>(o.e) * D + o.d] += w * cc * e->r_scat * o.w;
            for (const auto& o : e->fout)
              dd[base_f + static_cast<int64_t>(o.e) * D] += w * cc * e->r_nf * o.w;
          }
          for (int go = 0; go < G; ++go) {
            double ms = (e->mg_total > 0.0)
                          ? w * cm * mg.nu_sigma_s(m, sqrtkT0, gin[k], go) / e->mg_total
                          : 0.0;
            double mf = w * cm * e->mg_nf * mg.chi(m, sqrtkT0, go);
            for (int eb : bins_of[go]) {
              double xs_ = ms * frac_s[eb] / D;
              for (int d = 0; d < D; ++d) {
                dd[base_s + static_cast<int64_t>(eb) * D + d] -= xs_;
                ll[base_s + static_cast<int64_t>(eb) * D + d] += xs_;
              }
              double xf = mf * frac_f[eb];
              dd[base_f + static_cast<int64_t>(eb) * D] -= xf;
              ll[base_f + static_cast<int64_t>(eb) * D] += xf;
            }
          }
        }
      }
    }
  }
  if (mg_only)
    std::fill(diff, diff + 2 * NB, 0.0);
  for (int64_t j = 0; j < 2 * NB; ++j) {
    diff[j] /= n_rays;
    low[j] /= n_rays;
  }
}

// field_reaction_tally's 'fission' output holds the capture rate (absorption
// less fission) when set (patch 0097, the variational estimator's R_0)
namespace {
int frt_capture = 0;
bool frt_box = false;
Position frt_lo, frt_hi;
}
void set_field_tally_capture(int on)
{
  frt_capture = on;
}
// Points of field_reaction_tally drawn in this sub-box of the field's box
// (patch 0097): exact for responses that vanish outside it
void set_field_tally_box(const double* lo, const double* hi)
{
  frt_box = lo != nullptr;
  if (frt_box) {
    frt_lo = {lo[0], lo[1], lo[2]};
    frt_hi = {hi[0], hi[1], hi[2]};
  }
}

void field_reaction_tally(const FrozenField& field, int64_t n_points,
  int n_E, const TailOptions& tail, uint64_t seed, FieldTallyResult& out,
  const MGTables* mg)
{
  const int64_t R = field.n_regions();
  const int G = field.n_groups();
  out.fission.assign(2 * R, 0.0);
  out.nu_fission.assign(2 * R, 0.0);
  out.fission_sq.assign(2 * R, 0.0);
  out.nu_fission_mg.assign(2 * R, 0.0);
  out.diff_sq.assign(2 * R, 0.0);
  BackwardFlux backward(field);
  XsProbe probe;
  Position lo = frt_box ? frt_lo : field.box_lower_left(), hi = frt_box ? frt_hi : field.box_upper_right();
  Position w = hi - lo;
  const double V_box = w.x * w.y * w.z;
  const double E_lo = 1e-5, E_hi = 2e7;
  vector<double> E(n_E), q(n_E), fsum(n_E, 0.0), psi_s, psi_f, mg_s, mg_f;

  for (int64_t i = 0; i < n_points; ++i) {
    uint64_t s = future_seed(static_cast<uint64_t>(i) * 1000003ULL + 7, seed);
    Position r {lo.x + w.x * prn(&s), lo.y + w.y * prn(&s), lo.z + w.z * prn(&s)};
    int64_t region;
    int32_t mat;
    double kT, dm;
    if (!locate_point(field, r, region, mat, kT, dm))
      fatal_error("RMC field tally: point outside the geometry.");
    if (region < 0 || mat == MATERIAL_VOID ||
        !model::materials[mat]->fissionable())
      continue;
    // Incident energies from the region's lifted MG flux
    double sum = 0.0;
    for (int g = 0; g < G; ++g)
      sum += field.flux(region, g);
    for (int k = 0; k < n_E; ++k) {
      if (sum > 0.0) {
        double x = prn(&s) * sum, c = 0.0;
        int g = 0;
        for (; g < G - 1; ++g) {
          c += field.flux(region, g);
          if (c > x)
            break;
        }
        double dens;
        E[k] = field.sample_shape(FrozenField::Shape::phi, region, g, &s, dens);
        q[k] = field.flux(region, g) / sum * dens;
        fsum[k] = sum;
      } else {
        E[k] = E_lo * std::exp(std::log(E_hi / E_lo) * prn(&s));
        q[k] = 1.0 / (E[k] * std::log(E_hi / E_lo));
      }
    }
    double mu = 2.0 * prn(&s) - 1.0, ph = 2.0 * PI * prn(&s);
    double st = std::sqrt(std::max(0.0, 1.0 - mu * mu));
    Direction u {st * std::cos(ph), st * std::sin(ph), mu};
    backward.evaluate_all(r, u, E, mg, tail, &s, psi_s, psi_f, mg_s, mg_f);
    // MG nu-fission rate of the MG flux on the same path (group-integrated
    // angular fluxes per unit solid angle)
    double sc_mg[2] = {0.0, 0.0};
    if (mg) {
      for (int g = 0; g < G; ++g) {
        double nsf = dm * mg->nu_sigma_f(mat, kT, g);
        sc_mg[0] += V_box * 4.0 * PI * nsf * mg_s[g];
        sc_mg[1] += V_box * 4.0 * PI * nsf * mg_f[g];
      }
    }
    double sc_f[2] = {0.0, 0.0}, sc_nf[2] = {0.0, 0.0};
    double ctrl = 0.0;
    for (int k = 0; k < n_E; ++k) {
      if (!(q[k] > 0.0))
        continue;
      probe.total(mat, E[k], kT, dm);
      const auto& xs = probe.particle().macro_xs();
      // 4 pi for the isotropic direction, V_box for the point
      double f = V_box * 4.0 * PI / (n_E * q[k]);
      const double xf = frt_capture ? (xs.absorption - xs.fission) : xs.fission;
      sc_f[0] += f * xf * psi_s[k];
      sc_f[1] += f * xf * psi_f[k];
      // lifted control of the capture mode: sigma_c(E) times the field's lifted
      // scalar flux at E over 4 pi, whose expectation sum_r V_r sum_g phi_rg
      // int sigma_c h_rg dE is known (q's density cancels: V_box sigma_c sum / n_E)
      if (frt_capture)
        ctrl += V_box * xf * fsum[k] / n_E;
      sc_nf[0] += f * xs.nu_fission * psi_s[k];
      sc_nf[1] += f * xs.nu_fission * psi_f[k];
    }
    for (int y = 0; y < 2; ++y) {
      out.fission[2 * region + y] += sc_f[y] / n_points;
      out.nu_fission[2 * region + y] += sc_nf[y] / n_points;
      out.fission_sq[2 * region + y] += sc_f[y] * sc_f[y];
      if (frt_capture) {
        // capture mode: nu_fission_mg holds the lifted control (column 0) and
        // diff_sq the squares of the controlled total (column 0)
        if (y == 0) {
          out.nu_fission_mg[2 * region] += ctrl / n_points;
          double dl = sc_f[0] + sc_f[1] - ctrl;
          out.diff_sq[2 * region] += dl * dl;
        }
      } else {
        out.nu_fission_mg[2 * region + y] += sc_mg[y] / n_points;
        double dlt = sc_nf[y] - sc_mg[y];
        out.diff_sq[2 * region + y] += dlt * dlt;
      }
    }
  }
}

double fission_chi(int i_nuclide, const XsProbe& probe, double E_out)
{
  const Nuclide& nuc = *data::nuclides[i_nuclide];
  if (!nuc.fissionable_)
    return 0.0;
  const double E_in = probe.E();
  if (!nuc.has_partial_fission_)
    return fission_energy_density(i_nuclide, *nuc.fission_rx_[0], E_in, E_out);
  const auto& micro = probe.particle().neutron_xs(i_nuclide);
  if (!(micro.fission > 0.0))
    return 0.0;
  double f = 0.0;
  for (const Reaction* rx : nuc.fission_rx_) {
    double xs = rx->xs(micro);
    if (xs > 0.0)
      f += xs / micro.fission *
           fission_energy_density(i_nuclide, *rx, E_in, E_out);
  }
  return f;
}

void connection(const FrozenField& field, const EmissionRecord& rec, Position x,
  int32_t mat, double sqrtkT, double dm, int l, double E_f, double d_max,
  double k, KernelScratch& tracer, XsProbe& probe, double& q, double& J)
{
  q = J = 0.0;
  Position lo = field.box_lower_left(), hi = field.box_upper_right();
  const double L[3] = {hi.x - lo.x, hi.y - lo.y, hi.z - lo.z};
  const double a[3] = {rec.r.x, rec.r.y, rec.r.z};
  const double c[3] = {x.x, x.y, x.z};
  const double lw[3] = {lo.x, lo.y, lo.z};
  // Images of the record's site under reflection in the box faces, with the
  // parity of each (an odd image flips that component of the departure
  // direction)
  vector<double> img[3];
  vector<int> par[3];
  for (int ax = 0; ax < 3; ++ax) {
    int n_max = static_cast<int>(std::ceil(d_max / (2.0 * L[ax]))) + 1;
    for (int n = -n_max; n <= n_max; ++n) {
      for (int odd = 0; odd < 2; ++odd) {
        double v = (odd ? 2.0 * lw[ax] - a[ax] : a[ax]) + 2.0 * n * L[ax];
        if (std::abs(v - c[ax]) < d_max) {
          img[ax].push_back(v);
          par[ax].push_back(odd);
        }
      }
    }
  }
  const double awr = (rec.kind == 1) ? data::nuclides[rec.nuclide]->awr_ : 0.0;
  const double kT0 = K_BOLTZMANN * 293.6;
  for (size_t ix = 0; ix < img[0].size(); ++ix)
    for (size_t iy = 0; iy < img[1].size(); ++iy)
      for (size_t iz = 0; iz < img[2].size(); ++iz) {
        Position d_vec {img[0][ix] - x.x, img[1][iy] - x.y, img[2][iz] - x.z};
        double d = d_vec.norm();
        if (!(d < d_max) || d <= 0.0)
          continue;
        Direction u = d_vec / d; // from the candidate back to the image
        // Departure direction at the real site: travel is along -u in the
        // unfolded picture; odd images flip the component
        Direction dep {par[0][ix] ? u.x : -u.x, par[1][iy] ? u.y : -u.y,
          par[2][iz] ? u.z : -u.z};
        double e, ang;
        if (rec.kind == 0) {
          e = rec.E;
          ang = 1.0 / (4.0 * PI);
        } else {
          double mu = std::max(-1.0, std::min(1.0, rec.u.dot(dep)));
          double root = awr * awr - 1.0 + mu * mu;
          if (root < 0.0)
            continue;
          double gam = (mu + std::sqrt(root)) / (awr + 1.0);
          gam *= gam;
          e = rec.E * gam;
          // p_lab(mu | E_in) from the inverse evaluator at the outgoing
          // energy: its density is p_lab / gamma
          auto im = elastic_stationary(rec.nuclide, kT0, e, mu);
          ang = im.density * gam / (2.0 * PI);
          if (!(ang > 0.0))
            continue;
        }
        // Optical depth along the reflected path of length d at energy e
        Particle& g = tracer.scratch();
        g.r() = x;
        g.u() = u;
        g.r_last() = x;
        g.u_last() = u;
        g.wgt() = 1.0;
        g.surface() = SURFACE_NONE;
        g.n_coord() = 1;
        if (!exhaustive_find_cell(g))
          continue;
        double tau = 0.0, done = 0.0;
        int32_t c_mat[2] = {-2, -2};
        double c_sig[2] = {0.0, 0.0};
        for (int crossings = 0; crossings < 100000 && done < d; ++crossings) {
          const Cell& cell = *model::cells[g.lowest_coord().cell()];
          int32_t inst = g.cell_instance();
          int32_t m = cell.material(inst);
          g.boundary() = distance_to_boundary(g);
          double len = std::min(g.boundary().distance(), d - done);
          if (m != MATERIAL_VOID) {
            int slot = (c_mat[0] == m) ? 0 : (c_mat[1] == m) ? 1 : -1;
            if (slot < 0) {
              slot = (c_mat[0] == -2) ? 0 : 1;
              c_mat[slot] = m;
              c_sig[slot] =
                probe.total(m, e, cell.sqrtkT(inst), cell.density_mult(inst));
            }
            tau += c_sig[slot] * len;
          }
          done += len;
          if (done >= d)
            break;
          for (int lev = 0; lev < g.n_coord(); ++lev)
            g.coord(lev).r() += len * g.coord(lev).u();
          g.event_cross_surface();
          if (!g.alive())
            break;
        }
        // Fission of nuclide l at the candidate, at the arriving energy
        probe.total(mat, e, sqrtkT, dm);
        const auto& micro = probe.particle().neutron_xs(l);
        if (!(micro.fission > 0.0))
          continue;
        double chi = fission_chi(l, probe, E_f);
        double base = ang * std::exp(-tau) / (d * d) * micro.fission * chi;
        q += base;
        J += rec.w * base * micro.nu_fission / micro.fission / k;
      }
}

bool grouped_fission_weight(const FrozenField& field,
  const vector<EmissionRecord>& group, Position x, int l, double E_f,
  double d_max, double k, KernelScratch& tracer, XsProbe& probe, double& W)
{
  int64_t region;
  int32_t mat;
  double kT, dm;
  if (!locate_point(field, x, region, mat, kT, dm) || mat == MATERIAL_VOID)
    return false;
  double num = 0.0, den = 0.0;
  for (const auto& rec : group) {
    double q, J;
    connection(field, rec, x, mat, kT, dm, l, E_f, d_max, k, tracer, probe, q, J);
    num += J;
    den += rec.m * q;
  }
  if (!(den > 0.0))
    return false;
  W = num / den;
  return true;
}

double near_kernel(Position x, Position xp, double E, double d_max,
  Position lo, Position hi, KernelScratch& tracer, XsProbe& probe,
  SegmentList& seg)
{
  // Images of xp under reflection in the box faces: per axis, a + 2 n L
  // and (2 lo - a) + 2 n L, with L the width
  const double L[3] = {hi.x - lo.x, hi.y - lo.y, hi.z - lo.z};
  const double a[3] = {xp.x, xp.y, xp.z};
  const double c[3] = {x.x, x.y, x.z};
  const double l[3] = {lo.x, lo.y, lo.z};
  vector<double> img[3];
  for (int ax = 0; ax < 3; ++ax) {
    int n_max = static_cast<int>(std::ceil(d_max / (2.0 * L[ax]))) + 1;
    for (int n = -n_max; n <= n_max; ++n) {
      for (double base : {a[ax], 2.0 * l[ax] - a[ax]}) {
        double v = base + 2.0 * n * L[ax];
        if (std::abs(v - c[ax]) < d_max)
          img[ax].push_back(v);
      }
    }
  }
  double sum = 0.0;
  for (double ix : img[0])
    for (double iy : img[1])
      for (double iz : img[2]) {
        Position d_vec {ix - x.x, iy - x.y, iz - x.z};
        double d = d_vec.norm();
        if (!(d < d_max) || d <= 0.0)
          continue;
        Direction u = d_vec / d;
        // Optical depth along the reflected path of length d, with OpenMC's
        // geometry (surface crossings and reflections; no mesh splitting)
        Particle& g = tracer.scratch();
        g.r() = x;
        g.u() = u;
        g.r_last() = x;
        g.u_last() = u;
        g.wgt() = 1.0;
        g.surface() = SURFACE_NONE;
        g.n_coord() = 1;
        if (!exhaustive_find_cell(g))
          continue;
        double tau = 0.0, done = 0.0;
        for (int crossings = 0; crossings < 100000 && done < d; ++crossings) {
          const Cell& cell = *model::cells[g.lowest_coord().cell()];
          int32_t inst = g.cell_instance();
          int32_t mat = cell.material(inst);
          g.boundary() = distance_to_boundary(g);
          double len = std::min(g.boundary().distance(), d - done);
          if (mat != MATERIAL_VOID)
            tau += probe.total(mat, E, cell.sqrtkT(inst), cell.density_mult(inst)) * len;
          done += len;
          if (done >= d)
            break;
          for (int lev = 0; lev < g.n_coord(); ++lev)
            g.coord(lev).r() += len * g.coord(lev).u();
          g.event_cross_surface();
          if (!g.alive())
            break;
        }
        sum += std::exp(-tau) / (4.0 * PI * d * d);
      }
  return sum;
}

} // namespace rmc
} // namespace openmc

namespace openmc {
namespace rmc {

int64_t tc_stats[8] = {0, 0, 0, 0, 0, 0, 0, 0};
double tc_time[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
double tc_time_b = 0.0, tc_time_s = 0.0;
thread_local const double* tc_label = nullptr;  // per-candidate image label (unfolded y)
// optional per-record memo of the first factor Sigma_el,nuc1(E_rec) by
// (material, nuclide), kept across the candidates of one record
struct SelMemo {
  int32_t m[6];
  int nuc[6];
  double v[6];
  int n {0};
};
thread_local SelMemo* tc_sel_memo = nullptr;
vector<double>& tc_labels() { static vector<double> v; return v; }  // first trace, on_path, roots, second-leg OD (s)
uint64_t tc_cnt[4] = {0, 0, 0, 0};
namespace { inline double tc_now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); } }

namespace {

struct PathSeg {
  Position p;   // start of the segment
  Direction u;  // direction along it
  double s0;    // path length at its start
  double len;
  int32_t mat;
  double sig;   // Sigma_t at the path's energy
  double tau0;  // optical depth at its start
};

// A run of collinear contiguous segments (a straight piece between
// reflections): segments [a, b), start, direction and length
struct PathRun {
  size_t a, b;
  Position p0;
  Direction u;
  double len;
};

void path_runs(const vector<PathSeg>& segs, vector<PathRun>& runs)
{
  runs.clear();
  for (size_t si = 0; si < segs.size();) {
    size_t re = si + 1;
    double rlen = segs[si].len;
    while (re < segs.size()) {
      const auto& a0 = segs[re - 1];
      const auto& a1 = segs[re];
      Position pe = a0.p + a0.len * a0.u;
      if (std::abs(a1.u.x - a0.u.x) + std::abs(a1.u.y - a0.u.y) + std::abs(a1.u.z - a0.u.z) > 1e-12 ||
          std::abs(a1.p.x - pe.x) + std::abs(a1.p.y - pe.y) + std::abs(a1.p.z - pe.z) > 1e-9)
        break;
      rlen += a1.len;
      ++re;
    }
    runs.push_back({si, re, segs[si].p, segs[si].u, rlen});
    si = re;
  }
}
thread_local const vector<PathRun>* tc_runs = nullptr;
// The record path's bounding sphere and its distinct directions (the runs'),
// for a test of the whole pair before its runs
struct PathInfo {
  Position c;
  double rho {0.0};
  int nd {0};
  Direction ud[8];
};
void path_info(const vector<PathSeg>& segs, const vector<PathRun>& runs, PathInfo& pi)
{
  pi.nd = 0;
  pi.rho = 0.0;
  if (segs.empty())
    return;
  double lo[3] = {1e300, 1e300, 1e300}, hi[3] = {-1e300, -1e300, -1e300};
  for (const auto& sg : segs) {
    const double a[3] = {sg.p.x, sg.p.y, sg.p.z};
    const double b[3] = {sg.p.x + sg.len * sg.u.x, sg.p.y + sg.len * sg.u.y, sg.p.z + sg.len * sg.u.z};
    for (int ax = 0; ax < 3; ++ax) {
      lo[ax] = std::min({lo[ax], a[ax], b[ax]});
      hi[ax] = std::max({hi[ax], a[ax], b[ax]});
    }
  }
  pi.c = {0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), 0.5 * (lo[2] + hi[2])};
  // the half diagonal, enlarged so that rounding cannot exclude an end
  pi.rho = 0.5 * std::sqrt((hi[0] - lo[0]) * (hi[0] - lo[0]) + (hi[1] - lo[1]) * (hi[1] - lo[1]) +
                           (hi[2] - lo[2]) * (hi[2] - lo[2])) * (1.0 + 1e-12) + 1e-12;
  for (const auto& R : runs) {
    bool seen = false;
    for (int k = 0; k < pi.nd; ++k)
      if (pi.ud[k].x == R.u.x && pi.ud[k].y == R.u.y && pi.ud[k].z == R.u.z)
        seen = true;
    if (!seen) {
      if (pi.nd == 8) {
        pi.nd = -1;  // too many directions: no pair test
        return;
      }
      pi.ud[pi.nd++] = R.u;
    }
  }
}
thread_local const PathInfo* tc_pinfo = nullptr;

// The runs of a record path in structure-of-arrays form, padded to a
// multiple of 8, for the vectorized run tests of one candidate
struct RunSoA {
  int n {0};
  vector<double> x, y, z, ux, uy, uz, len;
};
void run_soa(const vector<PathRun>& runs, RunSoA& rs)
{
  rs.n = static_cast<int>(runs.size());
  const int np = (rs.n + 7) / 8 * 8;
  for (auto* v : {&rs.x, &rs.y, &rs.z, &rs.ux, &rs.uy, &rs.uz, &rs.len})
    v->assign(np, 0.0);
  for (int k = 0; k < rs.n; ++k) {
    rs.x[k] = runs[k].p0.x;
    rs.y[k] = runs[k].p0.y;
    rs.z[k] = runs[k].p0.z;
    rs.ux[k] = runs[k].u.x;
    rs.uy[k] = runs[k].u.y;
    rs.uz[k] = runs[k].u.z;
    rs.len[k] = runs[k].len;
  }
  for (int k = rs.n; k < np; ++k)
    rs.ux[k] = 1.0;  // inert padding
}
thread_local const RunSoA* tc_rsoa = nullptr;



// The reflected straight path from p along u up to length L, with its
// segments by cell (OpenMC geometry, reflective faces)
void trace_path(Position p, Direction u, double E, double L, KernelScratch& tr,
  XsProbe& probe, vector<PathSeg>& out)
{
  out.clear();
  // in the row (RowScope): local position and the pin, x faces crossed
  const bool rw = row_mode();
  int pin = 0;
  if (rw) {
    pin = row_pin(p.x, u.x);
    p = row_fold(p, pin);
  }
  Particle& g = tr.scratch();
  g.r() = p;
  g.u() = u;
  g.r_last() = p;
  g.u_last() = u;
  g.wgt() = 1.0;
  g.surface() = SURFACE_NONE;
  g.n_coord() = 1;
  if (!exhaustive_find_cell(g))
    return;
  double s = 0.0, tau = 0.0;
  int32_t xm_m[4];
  double xm_k[4], xm_d[4], xm_s[4];
  int n_xm = 0;
  for (int c = 0; c < 100000 && s < L; ++c) {
    const Cell& cell = *model::cells[g.lowest_coord().cell()];
    int32_t inst = g.cell_instance();
    int32_t m = cell.material(inst);
    g.boundary() = distance_to_boundary(g);
    double len = std::min(g.boundary().distance(), L - s);
    // the energy is fixed along the path: Sigma_t by material state, memoized
    double sig = 0.0;
    if (m != MATERIAL_VOID) {
      const double skT = cell.sqrtkT(inst), dmu = cell.density_mult(inst);
      int hit = -1;
      for (int q = 0; q < n_xm; ++q)
        if (xm_m[q] == m && xm_k[q] == skT && xm_d[q] == dmu) {
          hit = q;
          break;
        }
      if (hit >= 0) {
        sig = xm_s[hit];
      } else {
        sig = probe.total(m, E, skT, dmu);
        if (n_xm < 4) {
          xm_m[n_xm] = m;
          xm_k[n_xm] = skT;
          xm_d[n_xm] = dmu;
          xm_s[n_xm++] = sig;
        }
      }
    }
    out.push_back({rw ? row_unfold(g.r(), pin) : g.r(), g.u(), s, len, m, sig, tau});
    tau += sig * len;
    s += len;
    if (s >= L)
      break;
    for (int lev = 0; lev < g.n_coord(); ++lev)
      g.coord(lev).r() += len * g.coord(lev).u();
    const double ux_ = g.u().x;
    g.event_cross_surface();
    if (!g.alive())
      break;
    if (rw)
      row_cross(g, ux_, pin);
  }
}


// Analytic path in the fast pin cell or lattice (reflective box, one
// z-cylinder per pin) when every piece inside a cylinder has one material
// state and every piece outside all of them another: the breakpoints are the
// CSG tracer's (the faces, the pins' boundaries and the cylinders), without
// the OpenMC particle machinery.
struct PinPath {
  int ok {-1};  // -1 unchecked, 0 not applicable, 1 on
  // material states, the outside first; state of every pin's cylinder
  vector<int32_t> m;
  vector<double> k, d;
  vector<int> in;
};
PinPath& pin_path_state()
{
  static PinPath pp;
  return pp;
}
bool pin_path_on()
{
  static const bool off = std::getenv("RMC_TC_CSG") != nullptr;
  PinPath& pp = pin_path_state();
  const FastPin& fp = fast_pin();
  if (off || !fp.on)
    return false;
  if (pp.ok < 0) {
    pp = PinPath();
    pp.ok = 1;
    pp.in.assign(static_cast<size_t>(fp.mx) * fp.my, -1);
    auto state = [&](size_t q) {
      for (size_t i = 0; i < pp.m.size(); ++i)
        if (pp.m[i] == fp.material[q] && pp.k[i] == fp.sqrtkT[q] && pp.d[i] == fp.dm[q])
          return static_cast<int>(i);
      pp.m.push_back(fp.material[q]);
      pp.k.push_back(fp.sqrtkT[q]);
      pp.d.push_back(fp.dm[q]);
      return static_cast<int>(pp.m.size()) - 1;
    };
    for (int in = 0; in < 2; ++in)
      for (int iy = 0; iy < fp.ny; ++iy)
        for (int ix = 0; ix < fp.nx; ++ix) {
          const size_t q = fp.at(ix, iy, in);
          if (fp.region[q] < 0 && fp.material[q] == MATERIAL_VOID)
            continue;  // piece absent (e.g. the cylinder misses this cell)
          const int s = state(q);
          if (!in) {
            if (s != 0)
              pp.ok = 0;
            continue;
          }
          int& own = pp.in[(iy / (fp.ny / fp.my)) * fp.mx + ix / (fp.nx / fp.mx)];
          if (own < 0)
            own = s;
          else if (own != s)
            pp.ok = 0;
        }
    if (pp.m.empty())
      pp.ok = 0;
    for (int s : pp.in)
      if (s < 0)
        pp.ok = 0;
  }
  return pp.ok == 1;
}

// Segments (or only the optical depth, out == nullptr) of the reflected
// path from p along u up to length L at energy E in the fast pin cell
double pin_trace(Position p, Direction u, double E, double L, XsProbe& probe,
  vector<PathSeg>* out)
{
  const FastPin& fp = fast_pin();
  const PinPath& pp = pin_path_state();
  if (out)
    out->clear();
  static thread_local vector<double> sg;
  sg.assign(pp.m.size(), -1.0);
  const double R2 = fp.R * fp.R;
  // in the row (RowScope): local position and the pin, x faces crossed
  const bool rw = row_mode();
  int pin = 0;
  if (rw) {
    pin = row_pin(p.x, u.x);
    p = row_fold(p, pin);
  }
  // the pin of the lattice, the position nudged along the direction off a face
  int jx = 0, jy = 0;
  if (fp.mx > 1)
    jx = std::min(std::max(static_cast<int>(std::floor((p.x + 1e-12 * u.x - fp.x0) / fp.wx)), 0), fp.mx - 1);
  if (fp.my > 1)
    jy = std::min(std::max(static_cast<int>(std::floor((p.y + 1e-12 * u.y - fp.y0) / fp.wy)), 0), fp.my - 1);
  double cx = fp.cx + jx * fp.wx, cy = fp.cy + jy * fp.wy;
  // the faces of a pin: the box's own where it has them
  auto xf = [&](int j) { return j == fp.mx ? fp.x1 : fp.x0 + j * fp.wx; };
  auto yf = [&](int j) { return j == fp.my ? fp.y1 : fp.y0 + j * fp.wy; };
  int in = ((p.x - cx) * (p.x - cx) + (p.y - cy) * (p.y - cy) < R2) ? 1 : 0;
  double s = 0.0, tau = 0.0;
  const double INF = 1e300;
  for (int c = 0; c < 100000 && s < L; ++c) {
    double tx = INF, ty = INF, tz = INF, tc = INF;
    if (u.x > 0.0)
      tx = (xf(jx + 1) - p.x) / u.x;
    else if (u.x < 0.0)
      tx = (xf(jx) - p.x) / u.x;
    if (u.y > 0.0)
      ty = (yf(jy + 1) - p.y) / u.y;
    else if (u.y < 0.0)
      ty = (yf(jy) - p.y) / u.y;
    if (u.z > 0.0)
      tz = (fp.z1 - p.z) / u.z;
    else if (u.z < 0.0)
      tz = (fp.z0 - p.z) / u.z;
    const double a = u.x * u.x + u.y * u.y;
    if (a > 0.0) {
      const double dx = p.x - cx, dy = p.y - cy;
      const double b = dx * u.x + dy * u.y;
      const double cc = dx * dx + dy * dy - R2;
      const double disc = b * b - a * cc;
      if (in) {
        tc = (-b + std::sqrt(std::max(disc, 0.0))) / a;
      } else if (disc > 0.0 && b < 0.0) {
        const double t = (-b - std::sqrt(disc)) / a;
        if (t > 0.0)
          tc = t;
      }
    }
    tx = std::max(tx, 0.0);
    ty = std::max(ty, 0.0);
    tz = std::max(tz, 0.0);
    tc = std::max(tc, 0.0);
    const double dd = std::min(std::min(tx, ty), std::min(tz, tc));
    const double len = std::min(dd, L - s);
    const int q = in ? pp.in[static_cast<size_t>(jy) * fp.mx + jx] : 0;
    if (sg[q] < 0.0)
      sg[q] = (pp.m[q] != MATERIAL_VOID) ? probe.total(pp.m[q], E, pp.k[q], pp.d[q]) : 0.0;
    if (out)
      out->push_back({rw ? row_unfold(p, pin) : p, u, s, len, pp.m[q], sg[q], tau});
    tau += sg[q] * len;
    s += len;
    if (s >= L)
      break;
    p.x += dd * u.x;
    p.y += dd * u.y;
    p.z += dd * u.z;
    const double eps = 1e-12 * (1.0 + dd);
    if (tx - dd <= eps) {
      const int np = pin + (u.x > 0.0 ? 1 : -1), nj = jx + (u.x > 0.0 ? 1 : -1);
      if (nj >= 0 && nj < fp.mx) {
        // into the next pin of the lattice
        p.x = xf(u.x > 0.0 ? nj : jx);
        jx = nj;
        cx = fp.cx + jx * fp.wx;
      } else if (rw && np >= 0 && np < row().n) {
        // into the neighbouring pin of the row
        p.x = u.x > 0.0 ? fp.x0 : fp.x1;
        pin = np;
      } else {
        p.x = u.x > 0.0 ? fp.x1 : fp.x0;
        u.x = -u.x;
      }
    }
    if (ty - dd <= eps) {
      const int nj = jy + (u.y > 0.0 ? 1 : -1);
      if (nj >= 0 && nj < fp.my) {
        p.y = yf(u.y > 0.0 ? nj : jy);
        jy = nj;
        cy = fp.cy + jy * fp.wy;
      } else {
        p.y = u.y > 0.0 ? fp.y1 : fp.y0;
        u.y = -u.y;
      }
    }
    if (tz - dd <= eps) {
      p.z = u.z > 0.0 ? fp.z1 : fp.z0;
      u.z = -u.z;
    }
    if (tc - dd <= eps)
      in = 1 - in;
  }
  return tau;
}

// Optical depth over length d from x along u at energy E (reflected path)
double optical_depth(Position x, Direction u, double E, double d,
  KernelScratch& tr, XsProbe& probe, vector<PathSeg>& tmp)
{
  if (pin_path_on())
    return pin_trace(x, u, E, d, probe, nullptr);
  trace_path(x, u, E, d, tr, probe, tmp);
  double tau = 0.0;
  for (const auto& s : tmp)
    tau += s.sig * s.len;
  return tau;
}

// Macroscopic elastic cross section of one nuclide of material m at E
double elastic_of(int32_t m, int nuc, double E, XsProbe& probe)
{
  const Material& mat = *model::materials[m];
  for (size_t j = 0; j < mat.nuclide_.size(); ++j) {
    if (mat.nuclide_[j] != nuc)
      continue;
    static const double skT0 = std::sqrt(K_BOLTZMANN * 293.6);
    static const bool no_reuse = std::getenv("RMC_TC_NOXSREUSE") != nullptr;
    // the nuclide's micro data at (E, 293.6 K) may already be on the probe
    // (the second flight's optical depth starts in this material): reuse
    // it, as OpenMC's own cache would
    const auto& micro = probe.particle().neutron_xs(nuc);
    if (no_reuse || !(micro.last_E == E && micro.last_sqrtkT == skT0 && micro.index_sab < 0))
      probe.total(m, E, skT0, 1.0);
    return mat.atom_density(j, 1.0) * probe.micro_elastic(nuc);
  }
  return 0.0;
}

} // namespace

bool row_cross(Particle& g, double ux_before, int& pin)
{
  // A reflection at one of the cell's x faces (the direction's x component
  // flipped, the position on the face): in the row's interior it is a
  // crossing into the neighbouring pin, i.e. the same direction from the
  // opposite face of the (identical) cell
  const FastPin& fp = fast_pin();
  // the reflected direction is renormalized, so its x component is the
  // negative of the old one only up to round-off (an exact comparison missed
  // most crossings and left the particle in its pin; found in round 25)
  if (!(g.u().x * ux_before < 0.0) || std::abs(g.u().x + ux_before) > 1e-9)
    return false;
  const double x = g.r().x;
  const double tol = 1e-9 * (1.0 + std::abs(fp.x1 - fp.x0));
  const bool right = ux_before > 0.0 && std::abs(x - fp.x1) < tol;
  const bool left = ux_before < 0.0 && std::abs(x - fp.x0) < tol;
  if (!right && !left)
    return false;
  const int np = pin + (right ? 1 : -1);
  if (np < 0 || np >= row().n)
    return false;   // the row's end: the reflection stands
  pin = np;
  Position r = g.r();
  r.x = right ? fp.x0 : fp.x1;
  Direction u = g.u();
  u.x = ux_before;
  g.r() = r;
  g.u() = u;
  g.r_last() = r;
  g.u_last() = u;
  g.surface() = SURFACE_NONE;
  g.n_coord() = 1;
  if (!exhaustive_find_cell(g))
    fatal_error(fmt::format("RMC row: crossing into pin {} at ({}, {}, {}) lost the geometry", pin, r.x, r.y, r.z));
  return true;
}

double two_collision_density(const EmissionRecord& rec, Position y, double E2,
  Direction u2, int nuc, int32_t mat_c, double s_max, double d_max,
  double E_min, Position lo, Position hi, KernelScratch& tr, XsProbe& probe)
{
  // Density with which the realized particle rec (site r, direction u,
  // energy E) produces the outgoing state (y, E2, u2) after an elastic
  // collision with nuclide `nuc` at a site x on its own path (within s_max,
  // in material mat_c) and a second elastic collision with the same nuclide
  // at y (flight from x shorter than d_max, y in material mat_c), both off a
  // stationary target. Per unit volume at y, unit E2 and unit solid angle of
  // u2: the root sum over the first site s of
  //   Sigma_el(E) e^{-tau_1} p(mu_1)/2pi * e^{-tau_2}/d^2 Sigma_el(E')
  //   p(mu_2)/2pi / |dE2/ds|,
  // with E' = E gamma(mu_1) and E2 = E' gamma(mu_2).
  static thread_local vector<PathSeg> segs, tmp;
  const double A = data::nuclides[nuc]->awr_;
  const double kT0 = K_BOLTZMANN * 293.6;
  trace_path(rec.r, rec.u, rec.E, s_max, tr, probe, segs);
  if (segs.empty())
    return 0.0;
  const double L[3] = {hi.x - lo.x, hi.y - lo.y, hi.z - lo.z};
  const double c[3] = {y.x, y.y, y.z};
  const double a[3] = {rec.r.x, rec.r.y, rec.r.z};
  const double lw[3] = {lo.x, lo.y, lo.z};
  const double reach = d_max + s_max;
  vector<double> img[3];
  vector<int> par[3];
  for (int ax = 0; ax < 3; ++ax) {
    int n_max = static_cast<int>(std::ceil(reach / (2.0 * L[ax]))) + 1;
    for (int n = -n_max; n <= n_max; ++n)
      for (int odd = 0; odd < 2; ++odd) {
        double v = (odd ? 2.0 * lw[ax] - c[ax] : c[ax]) + 2.0 * n * L[ax];
        if (std::abs(v - a[ax]) < reach) {
          img[ax].push_back(v);
          par[ax].push_back(odd);
        }
      }
  }
  const double sel1 = elastic_of(mat_c, nuc, rec.E, probe);
  static const bool dbg = std::getenv("RMC_TC_DEBUG") != nullptr;
  if (dbg) {
    std::fprintf(stderr, "tc: segs %zu sel1 %g images %zu %zu %zu\n", segs.size(), sel1,
      img[0].size(), img[1].size(), img[2].size());
    for (const auto& sg : segs)
      std::fprintf(stderr, "   seg mat %d len %g sig %g u %g %g %g\n", sg.mat, sg.len, sg.sig, sg.u.x, sg.u.y, sg.u.z);
  }
  if (!(sel1 > 0.0))
    return 0.0;
  double total = 0.0;
  constexpr int NG = 96;
  for (const auto& sg : segs) {
    if (sg.mat != mat_c || !(sg.len > 0.0))
      continue;
    for (size_t ix = 0; ix < img[0].size(); ++ix)
      for (size_t iy = 0; iy < img[1].size(); ++iy)
        for (size_t iz = 0; iz < img[2].size(); ++iz) {
          Position yi {img[0][ix], img[1][iy], img[2][iz]};
          const int px = par[0][ix], py = par[1][iy], pz = par[2][iz];
          auto F = [&](double t, double& d, Direction& dep, Direction& arr,
                     double& Ep, double& mu1, double& mu2, double& g1,
                     double& g2) {
            Position x = sg.p + t * sg.u;
            Position v = yi - x;
            d = v.norm();
            dep = v / d;
            arr = {px ? -dep.x : dep.x, py ? -dep.y : dep.y, pz ? -dep.z : dep.z};
            mu1 = std::max(-1.0, std::min(1.0, sg.u.dot(dep)));
            g1 = gamma_A(A, mu1);
            Ep = rec.E * g1;
            mu2 = std::max(-1.0, std::min(1.0, arr.dot(u2)));
            g2 = gamma_A(A, mu2);
            return Ep * g2 - E2;
          };
          double d, Ep, mu1, mu2, g1, g2;
          Direction dep, arr;
          double tprev = 0.0;
          double fprev = F(0.0, d, dep, arr, Ep, mu1, mu2, g1, g2);
          double dprev = d;
          for (int k = 1; k <= NG; ++k) {
            double t = sg.len * k / NG;
            double f = F(t, d, dep, arr, Ep, mu1, mu2, g1, g2);
            double dk = d;
            if ((fprev < 0.0) != (f < 0.0) && std::min(dprev, dk) < d_max) {
              double t0 = tprev, t1 = t, f0 = fprev;
              for (int it = 0; it < 50; ++it) {
                double tm = 0.5 * (t0 + t1);
                double fm = F(tm, d, dep, arr, Ep, mu1, mu2, g1, g2);
                if ((fm < 0.0) == (f0 < 0.0)) {
                  t0 = tm;
                  f0 = fm;
                } else
                  t1 = tm;
              }
              double ts = 0.5 * (t0 + t1);
              F(ts, d, dep, arr, Ep, mu1, mu2, g1, g2);
              if (d < d_max && d > 0.0 && Ep > E_min && E2 > E_min) {
                double h = std::max(1e-7, 1e-6 * sg.len);
                double dd_, Ep_, m1_, m2_, g1_, g2_;
                Direction de_, ar_;
                double fa = F(std::min(sg.len, ts + h), dd_, de_, ar_, Ep_, m1_, m2_, g1_, g2_);
                double fb = F(std::max(0.0, ts - h), dd_, de_, ar_, Ep_, m1_, m2_, g1_, g2_);
                double dEds = (fa - fb) / (std::min(sg.len, ts + h) - std::max(0.0, ts - h));
                F(ts, d, dep, arr, Ep, mu1, mu2, g1, g2);
                auto im1 = elastic_stationary(nuc, kT0, Ep, mu1);
                auto im2 = elastic_stationary(nuc, kT0, E2, mu2);
                double p1 = im1.density * g1 / (2.0 * PI);
                double p2 = im2.density * g2 / (2.0 * PI);
                if (dbg)
                  std::fprintf(stderr, "   root t %g d %g Ep %g mu1 %g mu2 %g p1 %g p2 %g dEds %g\n", ts, d, Ep, mu1, mu2, p1, p2, dEds);
                if (p1 > 0.0 && p2 > 0.0 && std::abs(dEds) > 0.0) {
                  double tau1 = sg.tau0 + sg.sig * ts;
                  Direction back {-arr.x, -arr.y, -arr.z};
                  double tau2 = optical_depth(y, back, Ep, d, tr, probe, tmp);
                  double sel2 = elastic_of(mat_c, nuc, Ep, probe);
                  total += sel1 * std::exp(-tau1) * p1 * std::exp(-tau2) /
                           (d * d) * sel2 * p2 / std::abs(dEds);
                }
              }
            }
            tprev = t;
            fprev = f;
            dprev = dk;
          }
        }
  }
  return total;
}

extern thread_local const LaneStore* tc_lane_store;

// gamma_A inline (kinematics.cpp): (A - 1)^2 / (s - mu)^2, s = sqrt(A^2 - 1 + mu^2)
inline double gamma_in(double A, double mu)
{
  double r = (A - 1.0) / (std::sqrt(A * A - 1.0 + mu * mu) - mu);
  return r * r;
}

// Parameters of one (candidate, record) pair for the run tests
struct RunTestPar {
  double yx, yy, yz, vx, vy, vz, E, E2, A1, A2, al2, d_max;
};

// The flat loop's run tests (axis box grown by d_max, distance to the run,
// may_root) for every run at once, branch-free, with exactly the scalar
// arithmetic: pass[k] = 1 where the run may hold a root
#define RMC_RUN_TEST_BODY                                                       \
  for (int k = 0; k < np; ++k) {                                                \
    const double p0x = X[k], p0y = Y[k], p0z = Z[k];                            \
    const double ux = UX[k], uy = UY[k], uz = UZ[k], len = LEN[k];              \
    const double qex = p0x + len * ux, qey = p0y + len * uy, qez = p0z + len * uz; \
    const bool inb =                                                            \
      P.yx >= std::min(p0x, qex) - P.d_max && P.yx <= std::max(p0x, qex) + P.d_max && \
      P.yy >= std::min(p0y, qey) - P.d_max && P.yy <= std::max(p0y, qey) + P.d_max && \
      P.yz >= std::min(p0z, qez) - P.d_max && P.yz <= std::max(p0z, qez) + P.d_max; \
    const double dx = P.yx - p0x, dy = P.yy - p0y, dz = P.yz - p0z;             \
    const double tt = std::max(0.0, std::min(len, dx * ux + dy * uy + dz * uz)); \
    const double cx = dx - tt * ux, cy = dy - tt * uy, cz = dz - tt * uz;       \
    const bool near = std::sqrt(cx * cx + cy * cy + cz * cz) < P.d_max;         \
    const double r0x = dx, r0y = dy, r0z = dz;                                  \
    const double r1x = r0x - len * ux, r1y = r0y - len * uy, r1z = r0z - len * uz; \
    const double n0 = std::sqrt(r0x * r0x + r0y * r0y + r0z * r0z);             \
    const double n1 = std::sqrt(r1x * r1x + r1y * r1y + r1z * r1z);             \
    const bool deg0 = !(n0 > 0.0 && n1 > 0.0);                                  \
    const double d0x = r0x / n0, d0y = r0y / n0, d0z = r0z / n0;                \
    const double d1x = r1x / n1, d1y = r1y / n1, d1z = r1z / n1;                \
    const double c0 = d0x * ux + d0y * uy + d0z * uz;                           \
    const double m1hi = std::clamp(c0, -1.0, 1.0);                              \
    const double m1lo = std::clamp(d1x * ux + d1y * uy + d1z * uz, -1.0, 1.0);  \
    const double g1hi = gamma_in(P.A1, m1hi), g1lo = gamma_in(P.A1, m1lo);      \
    const bool rej1 = (P.E * g1hi - P.E2 < -1e-9 * P.E2) || (P.E * g1lo * P.al2 - P.E2 > 1e-9 * P.E2); \
    double wx = -ux + d0x * c0, wy = -uy + d0y * c0, wz = -uz + d0z * c0;       \
    const double nw = std::sqrt(wx * wx + wy * wy + wz * wz);                   \
    const bool deg1 = !(nw > 1e-9);                                             \
    wx /= nw;                                                                   \
    wy /= nw;                                                                   \
    wz /= nw;                                                                   \
    const double A = d0x * P.vx + d0y * P.vy + d0z * P.vz, B = wx * P.vx + wy * P.vy + wz * P.vz; \
    const double fx = d1x * d0x + d1y * d0y + d1z * d0z, fy = d1x * wx + d1y * wy + d1z * wz; \
    const double nf = std::sqrt(fx * fx + fy * fy);                             \
    const double Rm = std::sqrt(A * A + B * B);                                 \
    const bool degarc = !(nf > 0.0) || fy < 0.0;                                \
    const double fe = (A * fx + B * fy) / nf;                                   \
    const double tol = 1e-12 * (Rm + 1.0);                                      \
    const double cr = A * fy - B * fx;                                          \
    double m2hi = (B >= -tol && cr >= -tol) ? Rm : std::max(A, fe);             \
    double m2lo = (-B >= -tol && -cr >= -tol) ? -Rm : std::min(A, fe);          \
    m2hi = degarc ? Rm : m2hi;                                                  \
    m2lo = degarc ? -Rm : m2lo;                                                 \
    m2lo = std::clamp(m2lo, -1.0, 1.0);                                         \
    m2hi = std::clamp(m2hi, -1.0, 1.0);                                         \
    const double Fhi = P.E * gamma_in(P.A1, m1hi) * gamma_in(P.A2, m2hi) - P.E2; \
    const double Flo = P.E * gamma_in(P.A1, m1lo) * gamma_in(P.A2, m2lo) - P.E2; \
    const bool fin = !(Fhi < -1e-9 * P.E2 || Flo > 1e-9 * P.E2);                \
    const bool mr = deg0 || (!rej1 && (deg1 || fin));                           \
    pass[k] = static_cast<int8_t>(inb && near && mr);                           \
  }

#define RMC_AVX2 __attribute__((target("avx2"), always_inline)) static inline
// std::min(a, b) = b < a ? b : a, std::max(a, b) = a < b ? b : a
RMC_AVX2 __m256d v_min(__m256d a, __m256d b) { return _mm256_blendv_pd(a, b, _mm256_cmp_pd(b, a, _CMP_LT_OQ)); }
RMC_AVX2 __m256d v_max(__m256d a, __m256d b) { return _mm256_blendv_pd(a, b, _mm256_cmp_pd(a, b, _CMP_LT_OQ)); }
// std::clamp(v, -1, 1) = v < -1 ? -1 : (1 < v ? 1 : v)
RMC_AVX2 __m256d v_clamp1(__m256d v)
{
  const __m256d one = _mm256_set1_pd(1.0), mone = _mm256_set1_pd(-1.0);
  __m256d t = _mm256_blendv_pd(v, one, _mm256_cmp_pd(one, v, _CMP_LT_OQ));
  return _mm256_blendv_pd(t, mone, _mm256_cmp_pd(v, mone, _CMP_LT_OQ));
}
RMC_AVX2 __m256d v_gam(__m256d Am1, __m256d Aq, __m256d mu)
{
  __m256d r = _mm256_div_pd(Am1, _mm256_sub_pd(_mm256_sqrt_pd(_mm256_add_pd(Aq, _mm256_mul_pd(mu, mu))), mu));
  return _mm256_mul_pd(r, r);
}
RMC_AVX2 __m256d v_dot3(__m256d ax, __m256d ay, __m256d az, __m256d bx, __m256d by, __m256d bz)
{
  return _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(ax, bx), _mm256_mul_pd(ay, by)), _mm256_mul_pd(az, bz));
}
RMC_AVX2 __m256d v_not(__m256d m) { return _mm256_xor_pd(m, _mm256_castsi256_pd(_mm256_set1_epi64x(-1))); }
RMC_AVX2 __m256d v_axis_in(__m256d yv, __m256d a, __m256d b, __m256d dmax)
{
  __m256d lo = _mm256_sub_pd(v_min(a, b), dmax), hi = _mm256_add_pd(v_max(a, b), dmax);
  return _mm256_and_pd(_mm256_cmp_pd(yv, lo, _CMP_GE_OQ), _mm256_cmp_pd(yv, hi, _CMP_LE_OQ));
}

__attribute__((target("avx2"))) void run_tests_avx2(const RunSoA& rs, const RunTestPar& P, int8_t* pass)
{
  // the scalar body's operations lane by lane (IEEE add, mul, div, sqrt and
  // the same select order for min, max and clamp), four runs at a time
  const int np = static_cast<int>(rs.x.size());
  const __m256d zero = _mm256_set1_pd(0.0), one = _mm256_set1_pd(1.0), mone = _mm256_set1_pd(-1.0);
  const __m256d yx = _mm256_set1_pd(P.yx), yy = _mm256_set1_pd(P.yy), yz = _mm256_set1_pd(P.yz);
  const __m256d vx = _mm256_set1_pd(P.vx), vy = _mm256_set1_pd(P.vy), vz = _mm256_set1_pd(P.vz);
  const __m256d E = _mm256_set1_pd(P.E), E2 = _mm256_set1_pd(P.E2), dmax = _mm256_set1_pd(P.d_max);
  const __m256d tolE = _mm256_set1_pd(1e-9 * P.E2), mtolE = _mm256_set1_pd(-1e-9 * P.E2);
  const __m256d al2 = _mm256_set1_pd(P.al2);
  const __m256d A1m1 = _mm256_set1_pd(P.A1 - 1.0), A1q = _mm256_set1_pd(P.A1 * P.A1 - 1.0);
  const __m256d A2m1 = _mm256_set1_pd(P.A2 - 1.0), A2q = _mm256_set1_pd(P.A2 * P.A2 - 1.0);
  for (int k = 0; k < np; k += 4) {
    const __m256d p0x = _mm256_loadu_pd(&rs.x[k]), p0y = _mm256_loadu_pd(&rs.y[k]), p0z = _mm256_loadu_pd(&rs.z[k]);
    const __m256d ux = _mm256_loadu_pd(&rs.ux[k]), uy = _mm256_loadu_pd(&rs.uy[k]), uz = _mm256_loadu_pd(&rs.uz[k]);
    const __m256d len = _mm256_loadu_pd(&rs.len[k]);
    const __m256d qex = _mm256_add_pd(p0x, _mm256_mul_pd(len, ux));
    const __m256d qey = _mm256_add_pd(p0y, _mm256_mul_pd(len, uy));
    const __m256d qez = _mm256_add_pd(p0z, _mm256_mul_pd(len, uz));
    __m256d ok = _mm256_and_pd(_mm256_and_pd(v_axis_in(yx, p0x, qex, dmax), v_axis_in(yy, p0y, qey, dmax)), v_axis_in(yz, p0z, qez, dmax));
    const __m256d dx = _mm256_sub_pd(yx, p0x), dy = _mm256_sub_pd(yy, p0y), dz = _mm256_sub_pd(yz, p0z);
    const __m256d tt = v_max(zero, v_min(len, v_dot3(dx, dy, dz, ux, uy, uz)));
    const __m256d cx = _mm256_sub_pd(dx, _mm256_mul_pd(tt, ux)), cy = _mm256_sub_pd(dy, _mm256_mul_pd(tt, uy)),
                  cz = _mm256_sub_pd(dz, _mm256_mul_pd(tt, uz));
    ok = _mm256_and_pd(ok, _mm256_cmp_pd(_mm256_sqrt_pd(v_dot3(cx, cy, cz, cx, cy, cz)), dmax, _CMP_LT_OQ));
    const __m256d r1x = _mm256_sub_pd(dx, _mm256_mul_pd(len, ux)), r1y = _mm256_sub_pd(dy, _mm256_mul_pd(len, uy)),
                  r1z = _mm256_sub_pd(dz, _mm256_mul_pd(len, uz));
    const __m256d n0 = _mm256_sqrt_pd(v_dot3(dx, dy, dz, dx, dy, dz));
    const __m256d n1 = _mm256_sqrt_pd(v_dot3(r1x, r1y, r1z, r1x, r1y, r1z));
    const __m256d deg0 = _mm256_xor_pd(_mm256_and_pd(_mm256_cmp_pd(n0, zero, _CMP_GT_OQ), _mm256_cmp_pd(n1, zero, _CMP_GT_OQ)),
      _mm256_castsi256_pd(_mm256_set1_epi64x(-1)));
    const __m256d d0x = _mm256_div_pd(dx, n0), d0y = _mm256_div_pd(dy, n0), d0z = _mm256_div_pd(dz, n0);
    const __m256d d1x = _mm256_div_pd(r1x, n1), d1y = _mm256_div_pd(r1y, n1), d1z = _mm256_div_pd(r1z, n1);
    const __m256d c0 = v_dot3(d0x, d0y, d0z, ux, uy, uz);
    const __m256d m1hi = v_clamp1(c0), m1lo = v_clamp1(v_dot3(d1x, d1y, d1z, ux, uy, uz));
    const __m256d g1hi = v_gam(A1m1, A1q, m1hi), g1lo = v_gam(A1m1, A1q, m1lo);
    const __m256d rej1 = _mm256_or_pd(_mm256_cmp_pd(_mm256_sub_pd(_mm256_mul_pd(E, g1hi), E2), mtolE, _CMP_LT_OQ),
      _mm256_cmp_pd(_mm256_sub_pd(_mm256_mul_pd(_mm256_mul_pd(E, g1lo), al2), E2), tolE, _CMP_GT_OQ));
    __m256d wx = _mm256_add_pd(_mm256_sub_pd(zero, ux), _mm256_mul_pd(d0x, c0));
    __m256d wy = _mm256_add_pd(_mm256_sub_pd(zero, uy), _mm256_mul_pd(d0y, c0));
    __m256d wz = _mm256_add_pd(_mm256_sub_pd(zero, uz), _mm256_mul_pd(d0z, c0));
    const __m256d nw = _mm256_sqrt_pd(v_dot3(wx, wy, wz, wx, wy, wz));
    const __m256d deg1 = _mm256_xor_pd(_mm256_cmp_pd(nw, _mm256_set1_pd(1e-9), _CMP_GT_OQ),
      _mm256_castsi256_pd(_mm256_set1_epi64x(-1)));
    wx = _mm256_div_pd(wx, nw);
    wy = _mm256_div_pd(wy, nw);
    wz = _mm256_div_pd(wz, nw);
    const __m256d A = v_dot3(d0x, d0y, d0z, vx, vy, vz), B = v_dot3(wx, wy, wz, vx, vy, vz);
    const __m256d fx = v_dot3(d1x, d1y, d1z, d0x, d0y, d0z), fy = v_dot3(d1x, d1y, d1z, wx, wy, wz);
    const __m256d nf = _mm256_sqrt_pd(_mm256_add_pd(_mm256_mul_pd(fx, fx), _mm256_mul_pd(fy, fy)));
    const __m256d Rm = _mm256_sqrt_pd(_mm256_add_pd(_mm256_mul_pd(A, A), _mm256_mul_pd(B, B)));
    const __m256d degarc = _mm256_or_pd(
      _mm256_xor_pd(_mm256_cmp_pd(nf, zero, _CMP_GT_OQ), _mm256_castsi256_pd(_mm256_set1_epi64x(-1))),
      _mm256_cmp_pd(fy, zero, _CMP_LT_OQ));
    const __m256d fe = _mm256_div_pd(_mm256_add_pd(_mm256_mul_pd(A, fx), _mm256_mul_pd(B, fy)), nf);
    const __m256d tol = _mm256_mul_pd(_mm256_set1_pd(1e-12), _mm256_add_pd(Rm, one));
    const __m256d mtol = _mm256_sub_pd(zero, tol);
    const __m256d cr = _mm256_sub_pd(_mm256_mul_pd(A, fy), _mm256_mul_pd(B, fx));
    const __m256d nB = _mm256_sub_pd(zero, B), ncr = _mm256_sub_pd(zero, cr), nRm = _mm256_sub_pd(zero, Rm);
    __m256d m2hi = _mm256_blendv_pd(v_max(A, fe), Rm,
      _mm256_and_pd(_mm256_cmp_pd(B, mtol, _CMP_GE_OQ), _mm256_cmp_pd(cr, mtol, _CMP_GE_OQ)));
    __m256d m2lo = _mm256_blendv_pd(v_min(A, fe), nRm,
      _mm256_and_pd(_mm256_cmp_pd(nB, mtol, _CMP_GE_OQ), _mm256_cmp_pd(ncr, mtol, _CMP_GE_OQ)));
    m2hi = v_clamp1(_mm256_blendv_pd(m2hi, Rm, degarc));
    m2lo = v_clamp1(_mm256_blendv_pd(m2lo, nRm, degarc));
    const __m256d Fhi = _mm256_sub_pd(_mm256_mul_pd(_mm256_mul_pd(E, v_gam(A1m1, A1q, m1hi)), v_gam(A2m1, A2q, m2hi)), E2);
    const __m256d Flo = _mm256_sub_pd(_mm256_mul_pd(_mm256_mul_pd(E, v_gam(A1m1, A1q, m1lo)), v_gam(A2m1, A2q, m2lo)), E2);
    const __m256d fin = _mm256_xor_pd(
      _mm256_or_pd(_mm256_cmp_pd(Fhi, mtolE, _CMP_LT_OQ), _mm256_cmp_pd(Flo, tolE, _CMP_GT_OQ)),
      _mm256_castsi256_pd(_mm256_set1_epi64x(-1)));
    const __m256d notrej = _mm256_xor_pd(rej1, _mm256_castsi256_pd(_mm256_set1_epi64x(-1)));
    const __m256d mr = _mm256_or_pd(deg0, _mm256_and_pd(notrej, _mm256_or_pd(deg1, fin)));
    const int m = _mm256_movemask_pd(_mm256_and_pd(ok, mr));
    for (int l = 0; l < 4; ++l)
      pass[k + l] = static_cast<int8_t>((m >> l) & 1);
  }
}
void run_tests_base(const RunSoA& rs, const RunTestPar& P, int8_t* pass)
{
  const int np = static_cast<int>(rs.x.size());
  const double *X = rs.x.data(), *Y = rs.y.data(), *Z = rs.z.data();
  const double *UX = rs.ux.data(), *UY = rs.uy.data(), *UZ = rs.uz.data(), *LEN = rs.len.data();
  RMC_RUN_TEST_BODY
}
void run_tests(const RunSoA& rs, const RunTestPar& P, int8_t* pass)
{
  static const bool avx2 = __builtin_cpu_supports("avx2") && !std::getenv("RMC_TC_NOAVX");
  if (avx2)
    run_tests_avx2(rs, P, pass);
  else
    run_tests_base(rs, P, pass);
}

double two_collision_on_path(const EmissionRecord& rec, const vector<PathSeg>& segs,
  Position y, double E2, Direction u2, int nuc1, int nuc2, int32_t mat_y,
  double s_max, double d_max, double E_min, Position lo, Position hi,
  KernelScratch& tr, XsProbe& probe, const LaneSeg* lane = nullptr,
  const LaneChunk* chunk = nullptr, double* tot_abs = nullptr);

// Feasibility of (E -> E2) by two stationary-target elastic collisions
// with nuclides nuc1, nuc2 (exact: the density is zero outside)
bool two_collision_feasible(double E, double E2, int nuc1, int nuc2, double E_min)
{
  if (!(E > E_min) || !(E2 > E_min))
    return false;
  const double a1 = data::nuclides[nuc1]->awr_, a2 = data::nuclides[nuc2]->awr_;
  const double al1 = ((a1 - 1.0) / (a1 + 1.0)) * ((a1 - 1.0) / (a1 + 1.0));
  const double al2 = ((a2 - 1.0) / (a2 + 1.0)) * ((a2 - 1.0) / (a2 + 1.0));
  return !(E2 > E * (1.0 + 1e-12) || E2 < E * al1 * al2 * (1.0 - 1e-12));
}

double two_collision_general(const EmissionRecord& rec, Position y, double E2,
  Direction u2, int nuc1, int nuc2, int32_t mat_y, double s_max, double d_max,
  double E_min, Position lo, Position hi, KernelScratch& tr, XsProbe& probe)
{
  if (!two_collision_feasible(rec.E, E2, nuc1, nuc2, E_min))
    return 0.0;
  static thread_local vector<PathSeg> segs;
  trace_path(rec.r, rec.u, rec.E, s_max, tr, probe, segs);
  return two_collision_on_path(rec, segs, y, E2, u2, nuc1, nuc2, mat_y, s_max, d_max,
    E_min, lo, hi, tr, probe);
}

double two_collision_on_path(const EmissionRecord& rec, const vector<PathSeg>& segs,
  Position y, double E2, Direction u2, int nuc1, int nuc2, int32_t mat_y,
  double s_max, double d_max, double E_min, Position lo, Position hi,
  KernelScratch& tr, XsProbe& probe, const LaneSeg* lane, const LaneChunk* chunk,
  double* tot_abs)
{
  double total_abs = 0.0;
  struct AbsOut {
    double& v;
    double* o;
    ~AbsOut()
    {
      if (o)
        *o = v;
    }
  } abs_out {total_abs, tot_abs};
  ++tc_stats[0];
  struct TcT { double t0 = tc_now(); ~TcT() { tc_time[1] += tc_now() - t0; } } tc_tt;
  // Density with which the realized particle rec (site r, direction u,
  // energy E) produces the outgoing state (y, E2, u2) after an elastic
  // collision with nuclide `nuc` at a site x on its own path (within s_max,
  // in material mat_c) and a second elastic collision with the same nuclide
  // at y (flight from x shorter than d_max, y in material mat_c), both off a
  // stationary target. Per unit volume at y, unit E2 and unit solid angle of
  // u2: the root sum over the first site s of
  //   Sigma_el(E) e^{-tau_1} p(mu_1)/2pi * e^{-tau_2}/d^2 Sigma_el(E')
  //   p(mu_2)/2pi / |dE2/ds|,
  // with E' = E gamma(mu_1) and E2 = E' gamma(mu_2).
  static thread_local vector<PathSeg> tmp;
  const double A1 = data::nuclides[nuc1]->awr_;
  const double A2 = data::nuclides[nuc2]->awr_;
  const double kT0 = K_BOLTZMANN * 293.6;
  if (segs.empty())
    return 0.0;
  const double L[3] = {hi.x - lo.x, hi.y - lo.y, hi.z - lo.z};
  const double c[3] = {y.x, y.y, y.z};
  const double a[3] = {rec.r.x, rec.r.y, rec.r.z};
  const double lw[3] = {lo.x, lo.y, lo.z};
  const double reach = d_max + s_max;
  // images of y per axis within reach of the record, sorted by coordinate
  static thread_local vector<std::pair<double, int>> imgp_tls[3];
  vector<std::pair<double, int>>* const imgp = imgp_tls;  // one TLS lookup
  for (int ax = 0; ax < 3 && !tc_label; ++ax) {
    imgp[ax].clear();
    int n_max = static_cast<int>(std::ceil(reach / (2.0 * L[ax]))) + 1;
    for (int n = -n_max; n <= n_max; ++n)
      for (int odd = 0; odd < 2; ++odd) {
        double v = (odd ? 2.0 * lw[ax] - c[ax] : c[ax]) + 2.0 * n * L[ax];
        if (std::abs(v - a[ax]) < reach)
          imgp[ax].push_back({v, odd});
      }
    std::sort(imgp[ax].begin(), imgp[ax].end());
  }
  if (tc_label) {
    // the candidate carries the image of its own second flight (the copy of
    // y in the reflected tiling that its straight unfolded flight reached):
    // densities are evaluated jointly in (state, image label), so only
    // that image contributes
    for (int ax = 0; ax < 3; ++ax) {
      double v = tc_label[ax];
      int tile = static_cast<int>(std::floor((v - lw[ax]) / L[ax]));
      imgp[ax].clear();
      if (std::abs(v - a[ax]) < reach)
        imgp[ax].push_back({v, tile & 1});
    }
  }
  static const bool dbg = false;
  const double sel1 = 1.0;
  if (dbg) {
    std::fprintf(stderr, "tc: segs %zu sel1 %g images %zu %zu %zu\n", segs.size(), sel1,
      imgp[0].size(), imgp[1].size(), imgp[2].size());
    for (const auto& sg : segs)
      std::fprintf(stderr, "   seg mat %d len %g sig %g u %g %g %g\n", sg.mat, sg.len, sg.sig, sg.u.x, sg.u.y, sg.u.z);
  }
  if (!(sel1 > 0.0))
    return 0.0;
  double total = 0.0;
  constexpr int NG = 32;
  // RMC_TC_V1: the earlier root refinement (Illinois, finite-difference
  // derivative) and grid scan of the non-monotone pieces, for comparison
  static const bool tc_v1 = std::getenv("RMC_TC_V1") != nullptr;
  // depth of the halving of an unexcluded interval without a sign change
  static const double tc_tan = std::getenv("RMC_TC_TAN") ? std::atof(std::getenv("RMC_TC_TAN")) : 1e-5;
  tc_stats[1] += segs.size();
  tc_stats[2] += imgp[0].size() * imgp[1].size() * imgp[2].size();
  int32_t sel_memo_m[4];
  double sel_memo_v[4];
  int n_sel_memo = 0;
  // Range of F(t) = E gamma1(mu1) gamma2(mu2) - E2 on a straight piece from
  // p0 along u of length len, for the image yi with parities (px, py, pz):
  // mu1 decreases monotonically along the piece and mu2 = A cos(th) +
  // B sin(th) on the arc the departure direction sweeps. False only when no
  // sign change is possible (the same bound as the per-segment test below,
  // which is tighter on a sub-piece).
  const double al2_ = ((A2 - 1.0) / (A2 + 1.0)) * ((A2 - 1.0) / (A2 + 1.0));
  const double A1m = A1 * A1 - 1.0, A2m = A2 * A2 - 1.0, iA1p = 1.0 / (A1 + 1.0), iA2p = 1.0 / (A2 + 1.0);
  auto may_root = [&](const Position& yi, int px, int py, int pz, const Position& p0,
                    const Direction& u, double len) {
    const double ux = u.x, uy = u.y, uz = u.z;
    const double r0x = yi.x - p0.x, r0y = yi.y - p0.y, r0z = yi.z - p0.z;
    const double r1x = r0x - len * ux, r1y = r0y - len * uy, r1z = r0z - len * uz;
    const double n0 = std::sqrt(r0x * r0x + r0y * r0y + r0z * r0z);
    const double n1 = std::sqrt(r1x * r1x + r1y * r1y + r1z * r1z);
    if (!(n0 > 0.0 && n1 > 0.0))
      return true;
    const double d0x = r0x / n0, d0y = r0y / n0, d0z = r0z / n0;
    const double d1x = r1x / n1, d1y = r1y / n1, d1z = r1z / n1;
    const double c0 = d0x * ux + d0y * uy + d0z * uz;
    const double m1hi = std::clamp(c0, -1.0, 1.0);
    const double m1lo = std::clamp(d1x * ux + d1y * uy + d1z * uz, -1.0, 1.0);
    // first the bounds from the first collision alone (gamma2 in
    // [alpha2, 1]): the same test with the second factor's full range
    {
      const double g1hi = gamma_in(A1, m1hi);
      if (rec.E * g1hi - E2 < -1e-9 * E2)
        return false;
      const double g1lo = gamma_in(A1, m1lo);
      if (rec.E * g1lo * al2_ - E2 > 1e-9 * E2)
        return false;
    }
    const double vx = px ? -u2.x : u2.x, vy = py ? -u2.y : u2.y, vz = pz ? -u2.z : u2.z;
    // e2: the unit component of -u orthogonal to d0; the departure direction
    // sweeps the arc theta in [0, th1] from d0 toward e2, with d1 = (fx, fy)
    double wx = -ux + d0x * c0, wy = -uy + d0y * c0, wz = -uz + d0z * c0;
    const double nw = std::sqrt(wx * wx + wy * wy + wz * wz);
    if (!(nw > 1e-9))
      return true;
    wx /= nw;
    wy /= nw;
    wz /= nw;
    const double A = d0x * vx + d0y * vy + d0z * vz, B = wx * vx + wy * vy + wz * vz;
    const double fx = d1x * d0x + d1y * d0y + d1z * d0z, fy = d1x * wx + d1y * wy + d1z * wz;
    const double nf = std::sqrt(fx * fx + fy * fy);
    const double Rm = std::sqrt(A * A + B * B);
    double m2lo, m2hi;
    if (!(nf > 0.0) || fy < 0.0) {
      m2lo = -Rm;  // degenerate arc: no narrowing (looser than any test)
      m2hi = Rm;
    } else {
      const double fe = (A * fx + B * fy) / nf;
      m2lo = std::min(A, fe);
      m2hi = std::max(A, fe);
      // extrema of A cos + B sin at the angle of (A, B) and its opposite,
      // counted when inside the arc (the tolerance only loosens the test)
      const double tol = 1e-12 * (Rm + 1.0);
      const double cr = A * fy - B * fx;
      if (B >= -tol && cr >= -tol)
        m2hi = Rm;
      if (-B >= -tol && -cr >= -tol)
        m2lo = -Rm;
    }
    m2lo = std::clamp(m2lo, -1.0, 1.0);
    m2hi = std::clamp(m2hi, -1.0, 1.0);
    const double Fhi = rec.E * gamma_in(A1, m1hi) * gamma_in(A2, m2hi) - E2;
    const double Flo = rec.E * gamma_in(A1, m1lo) * gamma_in(A2, m2lo) - E2;
    return !(Fhi < -1e-9 * E2 || Flo > 1e-9 * E2);
  };
  // the root search and the roots of one (segment, image) pair whose
  // may_root test passed
  auto pair_seg = [&](size_t si, const PathSeg& sg, const Position& yi, int px, int py, int pz,
                      double sel1s) {
          ++tc_stats[3];
          const double sgpx = sg.p.x, sgpy = sg.p.y, sgpz = sg.p.z;
          const double sgux = sg.u.x, sguy = sg.u.y, sguz = sg.u.z;
          const double yix = yi.x, yiy = yi.y, yiz = yi.z;
          const double u2x = px ? -u2.x : u2.x, u2y = py ? -u2.y : u2.y, u2z = pz ? -u2.z : u2.z;
          auto F = [&](double t, double& d, Direction& dep, Direction& arr,
                     double& Ep, double& mu1, double& mu2, double& g1,
                     double& g2) {
            const double vx = yix - (sgpx + t * sgux), vy = yiy - (sgpy + t * sguy),
                         vz = yiz - (sgpz + t * sguz);
            d = std::sqrt(vx * vx + vy * vy + vz * vz);
            const double id = 1.0 / d;
            const double ex = vx * id, ey = vy * id, ez = vz * id;
            dep = {ex, ey, ez};
            arr = {px ? -ex : ex, py ? -ey : ey, pz ? -ez : ez};
            mu1 = std::max(-1.0, std::min(1.0, sgux * ex + sguy * ey + sguz * ez));
            // gamma = ((A - 1)/(s - mu))^2 = ((s + mu)/(A + 1))^2, s = sqrt(A^2 - 1 + mu^2)
            const double r1 = (std::sqrt(A1m + mu1 * mu1) + mu1) * iA1p;
            g1 = r1 * r1;
            Ep = rec.E * g1;
            // arr . u2 = dep . (parity-flipped u2)
            mu2 = std::max(-1.0, std::min(1.0, u2x * ex + u2y * ey + u2z * ez));
            const double r2 = (std::sqrt(A2m + mu2 * mu2) + mu2) * iA2p;
            g2 = r2 * r2;
            return Ep * g2 - E2;
          };
          // dF/dt after F at the same t: with dgamma/dmu = 2 gamma / s,
          // mu1' = (mu1^2 - 1)/d and mu2' = (mu1 mu2 - u2'.u)/d
          const double u2du = u2x * sgux + u2y * sguy + u2z * sguz;
          auto dFdt = [&](double d_, double mu1_, double mu2_, double g1_, double g2_) {
            const double s1 = std::sqrt(A1 * A1 - 1.0 + mu1_ * mu1_);
            const double s2 = std::sqrt(A2 * A2 - 1.0 + mu2_ * mu2_);
            return 2.0 * rec.E * g1_ * g2_ *
                   ((mu1_ * mu1_ - 1.0) / s1 + (mu1_ * mu2_ - u2du) / s2) / d_;
          };
          double d, Ep, mu1, mu2, g1, g2;
          Direction dep, arr;
          // only the grid cells with an end inside the sphere of radius
          // d_max around the image can hold a counted root: the grid is
          // the same, so the roots found are the same
          int k_a = 0, k_b = NG;
          {
            Position rv = yi - sg.p;
            double tc = rv.dot(sg.u);
            double q2 = rv.dot(rv) - tc * tc;
            double h2 = d_max * d_max - q2;
            if (h2 <= 0.0)
              return;
            double h = std::sqrt(h2);
            double dt = sg.len / NG;
            k_a = std::max(0, static_cast<int>(std::floor((tc - h) / dt)) - 1);
            k_b = std::min(NG, static_cast<int>(std::ceil((tc + h) / dt)) + 1);
            if (k_a >= k_b)
              return;
          }
          auto root_at = [&](double ta_, double tb_, double fa0_, double fb0_) {
              // Illinois regula falsi on the bracketing cell, to 1e-13 of
              // the segment (the 50 bisections it replaces reached 1e-15)
              double t0 = ta_, t1 = tb_, f0 = fa0_, f1 = fb0_;
              int side = 0;
              ++tc_stats[4];
              double tc_r0 = tc_now();
              double ts = 0.5 * (t0 + t1);
              if (!tc_v1) {
                // safeguarded Newton in the bracket: a regula falsi start,
                // Newton steps kept inside the shrinking bracket (bisection
                // otherwise), to 1e-13 of the segment
                double tm = (f1 != f0) ? (t0 * f1 - t1 * f0) / (f1 - f0) : 0.5 * (t0 + t1);
                if (!(tm > t0 && tm < t1))
                  tm = 0.5 * (t0 + t1);
                for (int it = 0; it < 100; ++it) {
                  double fm = F(tm, d, dep, arr, Ep, mu1, mu2, g1, g2);
                  double dm = dFdt(d, mu1, mu2, g1, g2);
                  ts = tm;
                  if (fm == 0.0 || std::abs(fm) <= 1e-14 * E2)
                    break;
                  if ((fm < 0.0) == (f0 < 0.0)) {
                    t0 = tm;
                    f0 = fm;
                  } else {
                    t1 = tm;
                    f1 = fm;
                  }
                  if ((t1 - t0) <= 1e-13 * sg.len)
                    break;
                  double tn = (dm != 0.0) ? tm - fm / dm : 0.5 * (t0 + t1);
                  if (!(tn > t0 && tn < t1) || std::abs(tn - tm) > 0.5 * (t1 - t0))
                    tn = 0.5 * (t0 + t1);
                  if (std::abs(tn - tm) <= 1e-14 * sg.len) {
                    ts = tn;
                    break;
                  }
                  tm = tn;
                }
              }
              for (int it = 0; tc_v1 && it < 100 && (t1 - t0) > 1e-13 * sg.len; ++it) {
                double tm = (f1 != f0) ? (t0 * f1 - t1 * f0) / (f1 - f0) : 0.5 * (t0 + t1);
                if (!(tm > t0 && tm < t1))
                  tm = 0.5 * (t0 + t1);
                double fm = F(tm, d, dep, arr, Ep, mu1, mu2, g1, g2);
                ts = tm;
                if (fm == 0.0)
                  break;
                if ((fm < 0.0) == (f0 < 0.0)) {
                  t0 = tm;
                  f0 = fm;
                  if (side == -1)
                    f1 *= 0.5;
                  side = -1;
                } else {
                  t1 = tm;
                  f1 = fm;
                  if (side == 1)
                    f0 *= 0.5;
                  side = 1;
                }
                if (std::abs(fm) <= 1e-14 * E2)
                  break;
              }
              F(ts, d, dep, arr, Ep, mu1, mu2, g1, g2);
              if (d < d_max && d > 0.0 && Ep > E_min && E2 > E_min) {
                double dEds;
                if (!tc_v1) {
                  dEds = dFdt(d, mu1, mu2, g1, g2);
                } else {
                  double h = std::max(1e-7, 1e-6 * sg.len);
                  double dd_, Ep_, m1_, m2_, g1_, g2_;
                  Direction de_, ar_;
                  double fa = F(std::min(sg.len, ts + h), dd_, de_, ar_, Ep_, m1_, m2_, g1_, g2_);
                  double fb = F(std::max(0.0, ts - h), dd_, de_, ar_, Ep_, m1_, m2_, g1_, g2_);
                  dEds = (fa - fb) / (std::min(sg.len, ts + h) - std::max(0.0, ts - h));
                  F(ts, d, dep, arr, Ep, mu1, mu2, g1, g2);
                }
                auto im1 = elastic_stationary(nuc1, kT0, Ep, mu1);
                auto im2 = elastic_stationary(nuc2, kT0, E2, mu2);
                double p1 = im1.density * g1 / (2.0 * PI);
                double p2 = im2.density * g2 / (2.0 * PI);
                if (dbg)
                  std::fprintf(stderr, "   root t %g d %g Ep %g mu1 %g mu2 %g p1 %g p2 %g dEds %g\n", ts, d, Ep, mu1, mu2, p1, p2, dEds);
                if (p1 > 0.0 && p2 > 0.0 && std::abs(dEds) > 0.0) {
                  // first factor: the record's collision density at ts
                  // (bank record: e^{-tau1}), or a lane's signed and
                  // absolute emission densities per unit length
                  double f1 = 0.0, f1a = 0.0;
                  if (lane) {
                    const LaneSeg& L = lane[si];
                    double a1, a2;
                    double tc_l0 = tc_now();
                    lane_far_terms(*tc_lane_store, *chunk, L, ts, a1, a2);
                    tc_time[4] += tc_now() - tc_l0;
                    bool share = chunk->merge == 2 || (chunk->merge == 1 && (a1 < 0.0) != (a2 < 0.0));
                    f1 = chunk->c * (a1 + a2);
                    f1a = chunk->c * (share ? std::abs(a1 + a2) : std::abs(a1) + std::abs(a2));
                  } else {
                    double tau1 = sg.tau0 + sg.sig * ts;
                    f1 = f1a = std::exp(-tau1);
                  }
                  Direction back {-arr.x, -arr.y, -arr.z};
                  ++tc_stats[5];
                  double tc_o0 = tc_now();
                  double tau2 = optical_depth(y, back, Ep, d, tr, probe, tmp);
                  tc_time[3] += tc_now() - tc_o0;
                  double sel2 = elastic_of(mat_y, nuc2, Ep, probe);
                  double rest = sel1s * p1 * std::exp(-tau2) / (d * d) * sel2 * p2 / std::abs(dEds);
                  total += f1 * rest;
                  total_abs += f1a * rest;
                }
              }
              tc_time[2] += tc_now() - tc_r0;
          };
          // monotone-piece root search by default: the 32-cell grid misses a cell
          // holding two roots (RMC_TC_GRID=1 restores it for comparison)
          static const bool mono = std::getenv("RMC_TC_GRID") == nullptr;
          if (!mono) {
            double tprev = sg.len * k_a / NG;
            double fprev = F(tprev, d, dep, arr, Ep, mu1, mu2, g1, g2);
            double dprev = d;
            tc_stats[6] += k_b - k_a + 1;
            for (int k = k_a + 1; k <= k_b; ++k) {
              double t = sg.len * k / NG;
              double f = F(t, d, dep, arr, Ep, mu1, mu2, g1, g2);
              double dk = d;
              if ((fprev < 0.0) != (f < 0.0) && std::min(dprev, dk) < d_max)
                root_at(tprev, t, fprev, f);
              tprev = t;
              fprev = f;
              dprev = dk;
            }
          } else {
            // Monotone pieces: on the part of the segment within d_max of
            // the image, theta (the departure direction's angle from d0 in
            // the plane of d0 and the segment) increases with t, mu1 and
            // gamma1 decrease, and mu2 = A cos(th) + B sin(th) has its
            // extrema at atan2(B, A) and +pi. Between the extrema mapped
            // to t, where mu2 decreases, F is monotone (one root at most,
            // bracketed by the piece's ends); elsewhere the grid is used.
            Position rv = yi - sg.p;
            double n0 = rv.norm();
            double tcl = rv.dot(sg.u);
            double hh = std::sqrt(std::max(0.0, d_max * d_max - (rv.dot(rv) - tcl * tcl)));
            double tlo = std::max(0.0, tcl - hh), thi = std::min(sg.len, tcl + hh);
            if (!(thi > tlo) || !(n0 > 0.0))
              return;
            Direction d0 = rv / n0;
            double cc = d0.dot(sg.u);
            Position up = sg.u - d0 * cc;
            double nw = up.norm();
            Direction v {px ? -u2.x : u2.x, py ? -u2.y : u2.y, pz ? -u2.z : u2.z};
            double cut[4];
            int nc = 0;
            cut[nc++] = tlo;
            if (nw > 1e-12) {
              Direction e2 = up / (-nw);
              double A = d0.dot(v), B = e2.dot(v);
              auto th_of = [&](double t) { return std::atan2(t * nw, n0 - t * cc); };
              if (tc_v1) {
                double th0 = th_of(tlo), th1 = th_of(thi);
                double ex[2] = {std::atan2(B, A), std::atan2(B, A) + PI};
                for (double& e : ex) {
                  while (e < th0) e += 2.0 * PI;
                  while (e > th0 + 2.0 * PI) e -= 2.0 * PI;
                }
                std::sort(ex, ex + 2);
                for (double e : ex)
                  if (e > th0 && e < th1) {
                    double tt = n0 * std::sin(e) / (nw * std::cos(e) + cc * std::sin(e));
                    if (tt > cut[nc - 1] && tt < thi)
                      cut[nc++] = tt;
                  }
              } else {
                // theta(t) increases from 0 toward pi along the segment, so an
                // extremum direction (+-(A, B)) is reached at the unique
                // t = n0 sin e / (nw cos e + cc sin e) with sin e > 0 and a
                // positive denominator (no trigonometry)
                const double Rm = std::sqrt(A * A + B * B);
                double tx[2];
                int nx = 0;
                if (Rm > 0.0)
                  for (int sgn = 1; sgn >= -1; sgn -= 2) {
                    const double se = sgn * B / Rm, ce = sgn * A / Rm;
                    const double den = nw * ce + cc * se;
                    if (se > 0.0 && den > 0.0) {
                      const double tt = n0 * se / den;
                      if (tt > tlo && tt < thi)
                        tx[nx++] = tt;
                    }
                  }
                if (nx == 2 && tx[1] < tx[0])
                  std::swap(tx[0], tx[1]);
                for (int q = 0; q < nx; ++q)
                  if (tx[q] > cut[nc - 1])
                    cut[nc++] = tx[q];
              }
              cut[nc++] = thi;
              double f_last = 0.0, g1_last = 0.0, g2_last = 0.0;
              for (int q = 0; q + 1 < nc; ++q) {
                double ta = cut[q], tb = cut[q + 1];
                double dmu2;
                if (tc_v1) {
                  double thm = th_of(0.5 * (ta + tb));
                  dmu2 = -A * std::sin(thm) + B * std::cos(thm);
                } else {
                  // sign of -A sin(th) + B cos(th) at the midpoint, from
                  // (cos th, sin th) proportional to (n0 - t cc, t nw)
                  const double tm_ = 0.5 * (ta + tb);
                  dmu2 = -A * tm_ * nw + B * (n0 - tm_ * cc);
                }
                double fa, fb, g1a, g2a, g1b, g2b;
                if (!tc_v1 && q > 0) {
                  fa = f_last;  // the previous piece's end
                  g1a = g1_last;
                  g2a = g2_last;
                } else {
                  fa = F(ta, d, dep, arr, Ep, mu1, mu2, g1, g2);
                  g1a = g1;
                  g2a = g2;
                  ++tc_stats[6];
                }
                fb = F(tb, d, dep, arr, Ep, mu1, mu2, g1, g2);
                g1b = g1;
                g2b = g2;
                ++tc_stats[6];
                f_last = fb;
                g1_last = g1b;
                g2_last = g2b;
                if (dmu2 <= 0.0) {
                  if ((fa < 0.0) != (fb < 0.0))
                    root_at(ta, tb, fa, fb);
                } else if (!tc_v1) {
                  // gamma1 decreases and gamma2 increases on the piece, so on
                  // any [a, b] in it F lies in [E g1(b) g2(a), E g1(a) g2(b)] - E2:
                  // intervals whose range excludes zero hold no root (exact),
                  // the others are halved down to len/256 (finer than the grid)
                  struct Iv { double a, b, fa, fb, g1a, g2a, g1b, g2b; };
                  Iv stk[64];
                  int ns = 0;
                  stk[ns++] = {ta, tb, fa, fb, g1a, g2a, g1b, g2b};
                  const double wmin = sg.len / 256.0;
                  while (ns > 0) {
                    Iv iv = stk[--ns];
                    if (rec.E * iv.g1b * iv.g2a - E2 > 0.0 || rec.E * iv.g1a * iv.g2b - E2 < 0.0)
                      continue;
                    // a bracket of width wmin is refined as one root; an
                    // interval without a sign change that the range test
                    // cannot exclude (F near zero inside: a close pair of
                    // roots about a tangency) is halved on, down to 1e-7 of
                    // the segment
                    const bool flip = (iv.fa < 0.0) != (iv.fb < 0.0);
                    if ((flip && iv.b - iv.a <= wmin) || iv.b - iv.a <= tc_tan * sg.len || ns >= 62) {
                      if (flip)
                        root_at(iv.a, iv.b, iv.fa, iv.fb);
                      continue;
                    }
                    double tm = 0.5 * (iv.a + iv.b);
                    double fm = F(tm, d, dep, arr, Ep, mu1, mu2, g1, g2);
                    ++tc_stats[6];
                    stk[ns++] = {tm, iv.b, fm, iv.fb, g1, g2, iv.g1b, iv.g2b};
                    stk[ns++] = {iv.a, tm, iv.fa, fm, iv.g1a, iv.g2a, g1, g2};
                  }
                } else {
                  int ng = std::max(2, static_cast<int>(std::ceil(NG * (tb - ta) / sg.len)));
                  double tp = ta, fp = fa;
                  for (int k = 1; k <= ng; ++k) {
                    double t = (k == ng) ? tb : ta + (tb - ta) * k / ng;
                    double f = (k == ng) ? fb : F(t, d, dep, arr, Ep, mu1, mu2, g1, g2);
                    ++tc_stats[6];
                    if ((fp < 0.0) != (f < 0.0))
                      root_at(tp, t, fp, f);
                    tp = t;
                    fp = f;
                  }
                }
              }
            } else {
              cut[nc++] = thi;
              double fa = F(tlo, d, dep, arr, Ep, mu1, mu2, g1, g2);
              double fb = F(thi, d, dep, arr, Ep, mu1, mu2, g1, g2);
              if ((fa < 0.0) != (fb < 0.0))
                root_at(tlo, thi, fa, fb);
            }
          }
  };
  // Runs of collinear contiguous segments (a straight piece of the path
  // between reflections): a run with no image that may hold a root is
  // skipped whole (exact, the per-segment test would reject every segment)
  // Label mode (one image per axis) with the record's runs precomputed: the
  // same tests and pairs as the general loops below, without the image
  // tables
  static const bool flat_off = std::getenv("RMC_TC_GENERIC") != nullptr;
  if (tc_label && tc_runs && !flat_off && !lane) {
    if (imgp[0].size() != 1 || imgp[1].size() != 1 || imgp[2].size() != 1)
      return 0.0;
    const Position yi {imgp[0][0].first, imgp[1][0].first, imgp[2][0].first};
    const int px = imgp[0][0].second, py = imgp[1][0].second, pz = imgp[2][0].second;
    const double dm2 = d_max * d_max;
    // Whole-pair test: every departure direction (y_image - x) for x on the
    // path lies within beta = asin(rho/L) of the direction w to the path's
    // bounding-sphere centre, so the first and second cosines are bounded
    // by cos(max(0, angle - beta)) and F by E g1 g2 - E2 at those bounds
    // (gamma increases with the cosine): no root when that is negative
    static const bool no_pair_test = std::getenv("RMC_TC_NOPAIR") != nullptr;
    if (tc_pinfo && tc_pinfo->nd > 0 && !no_pair_test) {
      const PathInfo& PI = *tc_pinfo;
      const double wx = yi.x - PI.c.x, wy = yi.y - PI.c.y, wz = yi.z - PI.c.z;
      const double L = std::sqrt(wx * wx + wy * wy + wz * wz);
      if (L > PI.rho) {
        const double iL = 1.0 / L;
        const double sb = PI.rho * iL, cb = std::sqrt(std::max(0.0, 1.0 - sb * sb));
        auto cmax = [&](double cphi) {
          // cos(max(0, phi - beta)) for cos(phi) = cphi
          cphi = std::clamp(cphi, -1.0, 1.0);
          if (cphi >= cb)
            return 1.0;
          const double sphi = std::sqrt(std::max(0.0, 1.0 - cphi * cphi));
          return std::min(1.0, cphi * cb + sphi * sb);
        };
        const double vx = px ? -u2.x : u2.x, vy = py ? -u2.y : u2.y, vz = pz ? -u2.z : u2.z;
        const double c2 = cmax((wx * vx + wy * vy + wz * vz) * iL);
        double c1 = -1.0;
        for (int k = 0; k < PI.nd; ++k)
          c1 = std::max(c1, cmax((wx * PI.ud[k].x + wy * PI.ud[k].y + wz * PI.ud[k].z) * iL));
        if (rec.E * gamma_in(A1, c1) * gamma_in(A2, c2) - E2 < -1e-9 * E2) {
          ++tc_cnt[3];
          return 0.0;
        }
      }
    }
    static const bool no_vec = std::getenv("RMC_TC_NOVEC") != nullptr;
    int8_t vpass[64];
    const bool use_vec = tc_rsoa && !no_vec && static_cast<int>(tc_rsoa->x.size()) <= 64;
    if (use_vec) {
      RunTestPar P;
      P.yx = yi.x;
      P.yy = yi.y;
      P.yz = yi.z;
      P.vx = px ? -u2.x : u2.x;
      P.vy = py ? -u2.y : u2.y;
      P.vz = pz ? -u2.z : u2.z;
      P.E = rec.E;
      P.E2 = E2;
      P.A1 = A1;
      P.A2 = A2;
      P.al2 = al2_;
      P.d_max = d_max;
      run_tests(*tc_rsoa, P, vpass);
    }
    const double yv[3] = {yi.x, yi.y, yi.z};
    auto run_pass = [&](const PathRun& R) {
      ++tc_cnt[0];
      const double qe[3] = {R.p0.x + R.len * R.u.x, R.p0.y + R.len * R.u.y, R.p0.z + R.len * R.u.z};
      const double q0[3] = {R.p0.x, R.p0.y, R.p0.z};
      bool in = true;
      for (int ax = 0; ax < 3 && in; ++ax) {
        const double bl = std::min(q0[ax], qe[ax]) - d_max, bh = std::max(q0[ax], qe[ax]) + d_max;
        in = yv[ax] >= bl && yv[ax] <= bh;
      }
      if (!in)
        return false;
      {
        const double dx = yi.x - R.p0.x, dy = yi.y - R.p0.y, dz = yi.z - R.p0.z;
        const double tt = std::max(0.0, std::min(R.len, dx * R.u.x + dy * R.u.y + dz * R.u.z));
        const double cx = dx - tt * R.u.x, cy = dy - tt * R.u.y, cz = dz - tt * R.u.z;
        if (std::sqrt(cx * cx + cy * cy + cz * cz) >= d_max)
          return false;
      }
      ++tc_cnt[1];
      return may_root(yi, px, py, pz, R.p0, R.u, R.len);
    };
    static const bool chk_vec = std::getenv("RMC_TC_CHKVEC") != nullptr;
    int run_k = -1;
    for (const PathRun& R : *tc_runs) {
      ++run_k;
      const bool pass = use_vec ? (vpass[run_k] != 0) : run_pass(R);
      if (chk_vec && use_vec && pass != run_pass(R))
        ++tc_cnt[3];
      if (!pass)
        continue;
      for (size_t si = R.a; si < R.b; ++si) {
        const auto& sg = segs[si];
        if (sg.mat < 0 || !(sg.len > 0.0))
          continue;
        const double pe[3] = {sg.p.x + sg.len * sg.u.x, sg.p.y + sg.len * sg.u.y, sg.p.z + sg.len * sg.u.z};
        const double p0[3] = {sg.p.x, sg.p.y, sg.p.z};
        double sl[3], sh[3];
        bool ok = true;
        for (int ax = 0; ax < 3; ++ax) {
          sl[ax] = std::min(p0[ax], pe[ax]);
          sh[ax] = std::max(p0[ax], pe[ax]);
          if (!(yv[ax] >= sl[ax] - d_max && yv[ax] <= sh[ax] + d_max))
            ok = false;
        }
        if (!ok)
          continue;
        const double ddx = std::max({0.0, sl[0] - yi.x, yi.x - sh[0]});
        if (ddx * ddx >= dm2)
          continue;
        const double ddy = std::max({0.0, sl[1] - yi.y, yi.y - sh[1]});
        const double rem = dm2 - ddx * ddx - ddy * ddy;
        if (rem <= 0.0)
          continue;
        const double rz = std::sqrt(rem);
        if (!(yi.z >= sl[2] - rz && yi.z <= sh[2] + rz))
          continue;
        {
          const double dx = yi.x - sg.p.x, dy = yi.y - sg.p.y, dz = yi.z - sg.p.z;
          const double tt = std::max(0.0, std::min(sg.len, dx * sg.u.x + dy * sg.u.y + dz * sg.u.z));
          const double cx = dx - tt * sg.u.x, cy = dy - tt * sg.u.y, cz = dz - tt * sg.u.z;
          if (std::sqrt(cx * cx + cy * cy + cz * cz) >= d_max)
            continue;
        }
        double sel1s = -1.0;
        for (int q = 0; q < n_sel_memo; ++q)
          if (sel_memo_m[q] == sg.mat) {
            sel1s = sel_memo_v[q];
            break;
          }
        if (sel1s < 0.0) {
          if (tc_sel_memo) {
            SelMemo& M = *tc_sel_memo;
            for (int q = 0; q < M.n; ++q)
              if (M.m[q] == sg.mat && M.nuc[q] == nuc1) {
                sel1s = M.v[q];
                break;
              }
            if (sel1s < 0.0) {
              sel1s = elastic_of(sg.mat, nuc1, rec.E, probe);
              if (M.n < 6) {
                M.m[M.n] = sg.mat;
                M.nuc[M.n] = nuc1;
                M.v[M.n++] = sel1s;
              }
            }
          } else {
            sel1s = elastic_of(sg.mat, nuc1, rec.E, probe);
          }
          if (n_sel_memo < 4) {
            sel_memo_m[n_sel_memo] = sg.mat;
            sel_memo_v[n_sel_memo++] = sel1s;
          }
        }
        if (!(sel1s > 0.0))
          continue;
        ++tc_cnt[2];
        tc_stats[7]++;
        if (!may_root(yi, px, py, pz, sg.p, sg.u, sg.len))
          continue;
        pair_seg(si, sg, yi, px, py, pz, sel1s);
      }
    }
    return total;
  }
  size_t run_hi = 0;
  size_t run_idx = 0;
  bool run_live = true;
  static const bool no_runs = std::getenv("RMC_TC_NORUNS") != nullptr;
  for (size_t si = 0; si < segs.size(); ++si) {
    if (!no_runs && si >= run_hi) {
      size_t re = si + 1;
      double rlen = segs[si].len;
      if (tc_runs && run_idx < tc_runs->size() && (*tc_runs)[run_idx].a == si) {
        const PathRun& R = (*tc_runs)[run_idx++];
        re = R.b;
        rlen = R.len;
      } else {
        while (re < segs.size()) {
          const auto& a0 = segs[re - 1];
          const auto& a1 = segs[re];
          Position pe = a0.p + a0.len * a0.u;
          if (std::abs(a1.u.x - a0.u.x) + std::abs(a1.u.y - a0.u.y) + std::abs(a1.u.z - a0.u.z) > 1e-12 ||
              std::abs(a1.p.x - pe.x) + std::abs(a1.p.y - pe.y) + std::abs(a1.p.z - pe.z) > 1e-9)
            break;
          rlen += a1.len;
          ++re;
        }
      }
      run_hi = re;
      ++tc_cnt[0];
      const Position rp0 = segs[si].p;
      const Direction ru = segs[si].u;
      const Position rp1 = rp0 + rlen * ru;
      run_live = false;
      const double q0[3] = {rp0.x, rp0.y, rp0.z}, q1[3] = {rp1.x, rp1.y, rp1.z};
      size_t r0i[3], r1i[3];
      bool any = true;
      for (int ax = 0; ax < 3; ++ax) {
        double bl = std::min(q0[ax], q1[ax]) - d_max, bh = std::max(q0[ax], q1[ax]) + d_max;
        auto& v = imgp[ax];
        if (v.size() == 1) {
          r0i[ax] = v[0].first >= bl ? 0 : 1;
          r1i[ax] = v[0].first <= bh ? 1 : 0;
        } else {
          r0i[ax] = std::lower_bound(v.begin(), v.end(), std::make_pair(bl, -1)) - v.begin();
          r1i[ax] = std::upper_bound(v.begin(), v.end(), std::make_pair(bh, 2)) - v.begin();
        }
        if (r1i[ax] <= r0i[ax])
          any = false;
      }
      for (size_t ix = r0i[0]; any && !run_live && ix < r1i[0]; ++ix)
        for (size_t iy = r0i[1]; !run_live && iy < r1i[1]; ++iy)
          for (size_t iz = r0i[2]; !run_live && iz < r1i[2]; ++iz) {
            Position yi {imgp[0][ix].first, imgp[1][iy].first, imgp[2][iz].first};
            Position dv = yi - rp0;
            double tt = std::max(0.0, std::min(rlen, dv.dot(ru)));
            if ((yi - (rp0 + tt * ru)).norm() >= d_max)
              continue;
            ++tc_cnt[1];
            if (may_root(yi, imgp[0][ix].second, imgp[1][iy].second, imgp[2][iz].second, rp0, ru, rlen))
              run_live = true;
          }
    }
    if (!no_runs && !run_live) {
      si = run_hi - 1;
      continue;
    }
    const auto& sg = segs[si];
    if (sg.mat < 0 || !(sg.len > 0.0))
      continue;
    // only the images inside the segment's box grown by d_max (checked
    // before any cross-section lookup: most segments have none)
    size_t rng0[3], rng1[3];
    bool any_img = true;
    {
      const double p0[3] = {sg.p.x, sg.p.y, sg.p.z};
      const double du[3] = {sg.u.x, sg.u.y, sg.u.z};
      for (int ax = 0; ax < 3; ++ax) {
        double e0 = p0[ax], e1 = p0[ax] + sg.len * du[ax];
        double bl = std::min(e0, e1) - d_max, bh = std::max(e0, e1) + d_max;
        auto& v = imgp[ax];
        if (v.size() == 1) {
          rng0[ax] = v[0].first >= bl ? 0 : 1;
          rng1[ax] = v[0].first <= bh ? 1 : 0;
        } else {
          rng0[ax] = std::lower_bound(v.begin(), v.end(), std::make_pair(bl, -1)) - v.begin();
          rng1[ax] = std::upper_bound(v.begin(), v.end(), std::make_pair(bh, 2)) - v.begin();
        }
        if (rng1[ax] <= rng0[ax])
          any_img = false;
      }
    }
    if (!any_img)
      continue;
    // Sigma_el of nuc1 at the record's energy in the segment's material,
    // memoized per material within this call (the record's energy is fixed)
    double sel1s = -1.0;
    for (int q = 0; q < n_sel_memo; ++q)
      if (sel_memo_m[q] == sg.mat) {
        sel1s = sel_memo_v[q];
        break;
      }
    if (sel1s < 0.0 && tc_sel_memo) {
      SelMemo& M = *tc_sel_memo;
      for (int q = 0; q < M.n; ++q)
        if (M.m[q] == sg.mat && M.nuc[q] == nuc1) {
          sel1s = M.v[q];
          break;
        }
      if (sel1s < 0.0) {
        sel1s = elastic_of(sg.mat, nuc1, rec.E, probe);
        if (M.n < 6) {
          M.m[M.n] = sg.mat;
          M.nuc[M.n] = nuc1;
          M.v[M.n++] = sel1s;
        }
      }
      if (n_sel_memo < 4) {
        sel_memo_m[n_sel_memo] = sg.mat;
        sel_memo_v[n_sel_memo++] = sel1s;
      }
    }
    if (sel1s < 0.0) {
      sel1s = elastic_of(sg.mat, nuc1, rec.E, probe);
      if (n_sel_memo < 4) {
        sel_memo_m[n_sel_memo] = sg.mat;
        sel_memo_v[n_sel_memo++] = sel1s;
      }
    }
    if (!(sel1s > 0.0))
      continue;
    const Position pend = sg.p + sg.len * sg.u;
    // segment's own extent per axis: the distance from an image to this
    // box bounds its distance to the segment from below (exact pruning)
    double sb_lo[3], sb_hi[3];
    {
      const double p0[3] = {sg.p.x, sg.p.y, sg.p.z};
      const double p1[3] = {pend.x, pend.y, pend.z};
      for (int ax = 0; ax < 3; ++ax) {
        sb_lo[ax] = std::min(p0[ax], p1[ax]);
        sb_hi[ax] = std::max(p0[ax], p1[ax]);
      }
    }
    const double dm2 = d_max * d_max;
    for (size_t ix = rng0[0]; ix < rng1[0]; ++ix) {
      double vx = imgp[0][ix].first;
      double ddx = std::max({0.0, sb_lo[0] - vx, vx - sb_hi[0]});
      if (ddx * ddx >= dm2)
        continue;
      for (size_t iy = rng0[1]; iy < rng1[1]; ++iy) {
        double vy = imgp[1][iy].first;
        double ddy = std::max({0.0, sb_lo[1] - vy, vy - sb_hi[1]});
        double rem = dm2 - ddx * ddx - ddy * ddy;
        if (rem <= 0.0)
          continue;
        double rz = std::sqrt(rem);
        auto& vz = imgp[2];
        size_t z0, z1;
        if (rng1[2] - rng0[2] == 1) {
          const double zv = vz[rng0[2]].first;
          z0 = rng0[2];
          z1 = (zv >= sb_lo[2] - rz && zv <= sb_hi[2] + rz) ? rng1[2] : rng0[2];
        } else {
          z0 = std::lower_bound(vz.begin() + rng0[2], vz.begin() + rng1[2],
                 std::make_pair(sb_lo[2] - rz, -1)) - vz.begin();
          z1 = std::upper_bound(vz.begin() + rng0[2], vz.begin() + rng1[2],
                 std::make_pair(sb_hi[2] + rz, 2)) - vz.begin();
        }
        for (size_t iz = z0; iz < z1; ++iz) {
          tc_stats[7]++;
          Position yi {vx, vy, imgp[2][iz].first};
          {
            // distance from the image to the segment
            Position dv = yi - sg.p;
            double tt = std::max(0.0, std::min(sg.len, dv.dot(sg.u)));
            Position cl = sg.p + tt * sg.u;
            if ((yi - cl).norm() >= d_max)
              continue;
          }
          const int px = imgp[0][ix].second, py = imgp[1][iy].second, pz = imgp[2][iz].second;
          ++tc_cnt[2];
          if (!may_root(yi, px, py, pz, sg.p, sg.u, sg.len))
            continue;
          pair_seg(si, sg, yi, px, py, pz, sel1s);
        }
      }
    }
  }
  return total;
}


void two_collision_group_sums(int64_t n_cand, const double* y, const double* E2,
  const double* u2, const int32_t* nuc1, const int32_t* nuc2, const int32_t* mat_c,
  const int64_t* offset, const int64_t* member, int64_t n_rec, const double* rec_r,
  const double* rec_u, const double* rec_E, const double* rec_w, double s_max,
  double d_max, double E_min, Position lo, Position hi, double* num, double* den,
  int64_t* n_eval)
{
  // Each record's reflected path is traced once (at its energy, up to s_max)
  // and reused for every candidate; infeasible pairs (energy window) cost
  // one comparison.
  KernelScratch tr;
  XsProbe probe;
  vector<vector<PathSeg>> cache(n_rec);
  vector<vector<PathRun>> rcache(n_rec);
  vector<PathInfo> pinfo(n_rec);
  vector<RunSoA> rsoa(n_rec);
  vector<char> done(n_rec, 0);
  static const bool no_memo = std::getenv("RMC_TC_V1") != nullptr;
  vector<SelMemo> smemo(no_memo ? 0 : n_rec);
  int64_t evals = 0;
  for (int64_t c = 0; c < n_cand; ++c) {
    double sn = 0.0, sd = 0.0;
    num[c] = den[c] = 0.0;
    if (mat_c[c] < 0)
      continue;
    Position yc {y[3 * c], y[3 * c + 1], y[3 * c + 2]};
    Direction uc {u2[3 * c], u2[3 * c + 1], u2[3 * c + 2]};
    for (int64_t q = offset[c]; q < offset[c + 1]; ++q) {
      int64_t j = member[q];
      if (!two_collision_feasible(rec_E[j], E2[c], nuc1[c], nuc2[c], E_min))
        continue;
      EmissionRecord r;
      r.r = {rec_r[3 * j], rec_r[3 * j + 1], rec_r[3 * j + 2]};
      r.u = {rec_u[3 * j], rec_u[3 * j + 1], rec_u[3 * j + 2]};
      r.E = rec_E[j];
      // cheap reach test: y must be within s_max + d_max of the record
      // (through some reflection image); checked inside, so only the trace
      // is skipped here
      if (!done[j]) {
        double tc_f0 = tc_now();
        if (pin_path_on())
          pin_trace(r.r, r.u, r.E, s_max, probe, &cache[j]);
        else
          trace_path(r.r, r.u, r.E, s_max, tr, probe, cache[j]);
        path_runs(cache[j], rcache[j]);
        path_info(cache[j], rcache[j], pinfo[j]);
        run_soa(rcache[j], rsoa[j]);
        tc_time[0] += tc_now() - tc_f0;
        done[j] = 1;
      }
      ++evals;
      tc_label = static_cast<int64_t>(tc_labels().size()) == 3 * n_cand ? &tc_labels()[3 * c] : nullptr;
      tc_sel_memo = no_memo ? nullptr : &smemo[j];
      tc_runs = no_memo ? nullptr : &rcache[j];
      tc_pinfo = no_memo ? nullptr : &pinfo[j];
      tc_rsoa = no_memo ? nullptr : &rsoa[j];
      double K = two_collision_on_path(r, cache[j], yc, E2[c], uc, nuc1[c], nuc2[c],
        mat_c[c], s_max, d_max, E_min, lo, hi, tr, probe);
      tc_sel_memo = nullptr;
      tc_runs = nullptr;
      tc_pinfo = nullptr;
      tc_rsoa = nullptr;
      sn += rec_w[j] * K;
      sd += std::abs(rec_w[j]) * K;
    }
    num[c] = sn;
    den[c] = sd;
  }
  tc_label = nullptr;
  if (n_eval)
    *n_eval = evals;
  if (std::getenv("RMC_TC_CNT")) {
    std::fprintf(stderr, "TCCNT runs %llu run_mayroot %llu seg_mayroot %llu pairs_pruned %llu\n", (unsigned long long)tc_cnt[0],
      (unsigned long long)tc_cnt[1], (unsigned long long)tc_cnt[2], (unsigned long long)tc_cnt[3]);
    for (auto& v : tc_cnt) v = 0;
  }
}

thread_local const LaneStore* tc_lane_store = nullptr;

LaneStore& lane_store(int slot)
{
  static LaneStore st[2];
  return st[slot ? 1 : 0];
}

void lane_group_sums(int64_t n_cand, const double* y, const double* E2,
  const double* u2, const int32_t* nuc1, const int32_t* nuc2, const int32_t* mat_c,
  const int64_t* offset, const int64_t* member, int slot, double d_max, double E_min,
  Position lo, Position hi, double* num, double* den)
{
  const LaneStore& st = lane_store(slot);
  tc_lane_store = &st;
  KernelScratch tr;
  XsProbe probe;
  // the group's chunk paths, rebuilt only when the member list changes
  // (candidates sorted by group reuse them; memory bounded by the group)
  static thread_local vector<vector<PathSeg>> pcache;
  static thread_local vector<int64_t> pid;
  int64_t cur_first = -2, cur_n = -1;
  for (int64_t c = 0; c < n_cand; ++c) {
    {
      const int64_t nm = offset[c + 1] - offset[c];
      const int64_t f0 = nm > 0 ? member[offset[c]] : -1;
      if (f0 != cur_first || nm != cur_n) {
        cur_first = f0;
        cur_n = nm;
        if (static_cast<int64_t>(pcache.size()) < nm)
          pcache.resize(nm);
        pid.assign(nm, -1);
      }
    }
    double sn = 0.0, sd = 0.0;
    num[c] = den[c] = 0.0;
    if (mat_c[c] < 0)
      continue;
    tc_label = static_cast<int64_t>(tc_labels().size()) == 3 * n_cand ? &tc_labels()[3 * c] : nullptr;
    Position yc {y[3 * c], y[3 * c + 1], y[3 * c + 2]};
    Direction uc {u2[3 * c], u2[3 * c + 1], u2[3 * c + 2]};
    for (int64_t q = offset[c]; q < offset[c + 1]; ++q) {
      const LaneChunk& ch = st.chunks[member[q]];
      if (!two_collision_feasible(ch.E, E2[c], nuc1[c], nuc2[c], E_min))
        continue;
      const int64_t kq = q - offset[c];
      vector<PathSeg>& path = pcache[kq];
      if (pid[kq] != member[q]) {
        path.clear();
        double s0 = 0.0;
        for (int64_t i = ch.a; i < ch.b; ++i) {
          const LaneSeg& L = st.segs[i];
          path.push_back({L.p, L.u, s0, L.len, L.mat, 0.0, 0.0});
          s0 += L.len;
        }
        pid[kq] = member[q];
      }
      EmissionRecord r;
      r.r = path.empty() ? Position {0, 0, 0} : path[0].p;
      r.u = path.empty() ? Direction {0, 0, 1} : path[0].u;
      r.E = ch.E;
      double fa = 0.0;
      double f = two_collision_on_path(r, path, yc, E2[c], uc, nuc1[c], nuc2[c], mat_c[c],
        ch.len, d_max, E_min, lo, hi, tr, probe, &st.segs[ch.a], &ch, &fa);
      sn += f;
      sd += fa;
    }
    num[c] = sn;
    den[c] = sd;
  }
  tc_label = nullptr;
}

double one_collision_density(const SmoothParent& par, Position y, double E2,
  Direction u2, int nuc, int32_t mat_y, double d_max, double E_min,
  const double* dens, const vector<double>& fine, Position lo, Position hi,
  KernelScratch& tr, XsProbe& probe, double* abs_total)
{
  // A table law may be signed (a placed particle whose sign follows its
  // energy bin): the signed density is returned and its absolute value is
  // accumulated in abs_total.
  //
  // Density with which a parent of known smooth law (fixed site x, energy
  // and direction drawn from par's law independently of x) produces the
  // outgoing state (y, E2, u2) by a flight shorter than d_max and an elastic
  // collision with nuclide `nuc` off a stationary target at y. Per unit
  // volume at y, unit E2 and unit solid angle of u2: the sum over the images
  // of y within d_max of
  //   p_dir(dep) p_E(E_in) e^{-tau(E_in)} Sigma_el,nuc(E_in, y) / d^2
  //   * p_lab(mu | E_in) / gamma(mu) / 2pi,
  // with E_in = E2 / gamma(mu) and mu the cosine between the arrival
  // direction and u2.
  static thread_local vector<PathSeg> tmp;
  const double kT0 = K_BOLTZMANN * 293.6;
  const double L[3] = {hi.x - lo.x, hi.y - lo.y, hi.z - lo.z};
  const double c[3] = {y.x, y.y, y.z};
  const double a[3] = {par.r.x, par.r.y, par.r.z};
  const double lw[3] = {lo.x, lo.y, lo.z};
  vector<double> img[3];
  vector<int> parity[3];
  for (int ax = 0; ax < 3; ++ax) {
    int n_max = static_cast<int>(std::ceil(d_max / (2.0 * L[ax]))) + 1;
    for (int n = -n_max; n <= n_max; ++n)
      for (int odd = 0; odd < 2; ++odd) {
        double v = (odd ? 2.0 * lw[ax] - c[ax] : c[ax]) + 2.0 * n * L[ax];
        if (std::abs(v - a[ax]) < d_max) {
          img[ax].push_back(v);
          parity[ax].push_back(odd);
        }
      }
  }
  if (tc_label) {
    // the candidate's own image label: only that image contributes
    for (int ax = 0; ax < 3; ++ax) {
      double v = tc_label[ax];
      int tile = static_cast<int>(std::floor((v - lw[ax]) / L[ax]));
      img[ax].clear();
      parity[ax].clear();
      if (std::abs(v - a[ax]) < d_max) {
        img[ax].push_back(v);
        parity[ax].push_back(tile & 1);
      }
    }
  }
  double total = 0.0, total_abs = 0.0;
  for (size_t ix = 0; ix < img[0].size(); ++ix)
    for (size_t iy = 0; iy < img[1].size(); ++iy)
      for (size_t iz = 0; iz < img[2].size(); ++iz) {
        Position yi {img[0][ix], img[1][iy], img[2][iz]};
        Position v = yi - par.r;
        double d = v.norm();
        if (!(d < d_max) || !(d > 0.0))
          continue;
        Direction dep = v / d;
        // the parent's direction law
        double pd;
        if (par.n_mu <= 0) {
          pd = 1.0 / (4.0 * PI);
        } else {
          int imu = std::min(par.n_mu - 1, std::max(0, static_cast<int>((dep.z + 1.0) * 0.5 * par.n_mu)));
          double phi = std::atan2(dep.y, dep.x);
          if (phi < 0.0)
            phi += 2.0 * PI;
          int iph = std::min(par.n_phi - 1, std::max(0, static_cast<int>(phi / (2.0 * PI) * par.n_phi)));
          if (imu != par.imu || iph != par.iph)
            continue;
          pd = par.n_mu * par.n_phi / (4.0 * PI);
        }
        Direction arr {parity[0][ix] ? -dep.x : dep.x, parity[1][iy] ? -dep.y : dep.y,
          parity[2][iz] ? -dep.z : dep.z};
        double mu = std::max(-1.0, std::min(1.0, arr.dot(u2)));
        auto im = elastic_stationary(nuc, kT0, E2, mu);
        if (!(im.density > 0.0) || !(im.E_in > E_min) || im.E_in < par.E_lo || im.E_in >= par.E_hi)
          continue;
        double pE;
        if (par.table == -2) {
          // fission birth: the exact emission density at the implied energy
          static thread_local XsProbe chi_probe;
          if (chi_probe.material() != par.mat_f || chi_probe.E() != par.E_f)
            chi_probe.total(par.mat_f, par.E_f, std::sqrt(294.0 * K_BOLTZMANN), 1.0);
          pE = fission_chi(par.nuc_f, chi_probe, im.E_in);
        } else if (par.table < 0) {
          pE = 1.0 / (par.E_hi - par.E_lo);
        } else {
          int64_t j = static_cast<int64_t>(std::upper_bound(fine.begin(), fine.end(), im.E_in) - fine.begin()) - 1;
          if (j < 0 || j + 1 >= static_cast<int64_t>(fine.size()))
            continue;
          pE = dens[(static_cast<int64_t>(par.table) * par.n_regions + par.region) * (fine.size() - 1) + j];
        }
        if (pE == 0.0 || !std::isfinite(pE))
          continue;
        double sel = elastic_of(mat_y, nuc, im.E_in, probe);
        if (!(sel > 0.0))
          continue;
        double tau = optical_depth(par.r, dep, im.E_in, d, tr, probe, tmp);
        double t = pd * pE * std::exp(-tau) * sel / (d * d) * im.density / (2.0 * PI);
        total += t;
        total_abs += std::abs(t);
      }
  if (abs_total)
    *abs_total = total_abs;
  return total;
}

} // namespace rmc
} // namespace openmc


