#include <array>
#include <chrono>
#include "openmc/math_functions.h"
#include "openmc/rmc/forward.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>
#include <memory>
#include <unordered_map>

#include "openmc/cell.h"
#include "openmc/geometry.h"
#include "openmc/material.h"
#include "openmc/nuclide.h"
#include "openmc/physics.h"
#include "openmc/random_lcg.h"
#include "openmc/rmc/channels.h"
#include "openmc/rmc/correction.h"
#include "openmc/rmc/production.h"
#include "openmc/rmc/prof.h"
#include "openmc/rmc/cone.h"
#ifdef _OPENMP
#include <omp.h>
#endif
#include "openmc/rmc/residual.h"
#include "openmc/rmc/tracer.h"
#include "openmc/rmc/path_table.h"

namespace openmc {
namespace rmc {
namespace {

Direction isotropic(uint64_t* seed)
{
  double mu = 2.0 * prn(seed) - 1.0;
  double phi = 2.0 * PI * prn(seed);
  double st = std::sqrt(std::max(0.0, 1.0 - mu * mu));
  return {st * std::cos(phi), st * std::sin(phi), mu};
}

int draw(const vector<double>& weights, uint64_t* seed)
{
  double sum = 0.0;
  for (double x : weights)
    sum += x;
  if (!(sum > 0.0))
    return -1;
  double x = prn(seed) * sum;
  for (int i = 0; i < static_cast<int>(weights.size()); ++i) {
    x -= weights[i];
    if (x < 0.0)
      return i;
  }
  return weights.size() - 1;
}

struct HomogeneousPath {
  const FrozenField& field;
  CharacteristicTracer tracer;
  SegmentList segments;
  int32_t material;
  double sqrtkT, dm;

  explicit HomogeneousPath(const FrozenField& f) : field(f), tracer(f)
  {
    Position x = 0.5 * (f.box_lower_left() + f.box_upper_right());
    GeometryState p;
    p.init_from_r_u(x, {0.0, 0.0, 1.0});
    if (!exhaustive_find_cell(p) || f.locate(p) != 0)
      throw std::runtime_error("Homogeneous forward source box is not in region 0.");
    const auto& c = *model::cells[p.lowest_coord().cell()];
    material = c.material(p.cell_instance());
    sqrtkT = c.sqrtkT(p.cell_instance());
    dm = c.density_mult(p.cell_instance());
  }

  Position birth(uint64_t* seed)
  {
    Position x;
    auto lo = field.box_lower_left(), hi = field.box_upper_right();
    for (int j = 0; j < 3; ++j)
      x[j] = lo[j] + (hi[j] - lo[j]) * prn(seed);
    return x;
  }

  Position collision(Position x, Direction& u, double distance)
  {
    tracer.begin(x, u);
    for (;;) {
      tracer.extend(32, segments);
      for (int j = 0; j < segments.size(); ++j) {
        if (segments.material[j] != material || segments.region[j] != 0 ||
            segments.sqrtkT[j] != sqrtkT || segments.density_mult[j] != dm)
          throw std::runtime_error("Forward homogeneous kernel encountered a different region or material.");
        if (distance < segments.length[j]) {
          u = segments.direction[j];
          return segments.start[j] + distance * u;
        }
        distance -= segments.length[j];
      }
      if (segments.ends_in_vacuum || segments.size() == 0)
        throw std::runtime_error("Forward homogeneous kernel requires a fully reflective domain.");
    }
  }
};

double elastic_total(XsProbe& probe, const Material& mat, double dm)
{
  double sum = 0.0;
  for (int j = 0; j < mat.nuclide_.size(); ++j)
    sum += mat.atom_density(j, dm) * probe.micro_elastic(mat.nuclide_[j]);
  return sum;
}

int choose_nuclide(XsProbe& probe, const Material& mat, double dm, Tag tag,
  uint64_t* seed)
{
  vector<double> w;
  for (int j = 0; j < mat.nuclide_.size(); ++j) {
    int nuclide = mat.nuclide_[j];
    double xs = tag == Tag::s ? probe.micro_elastic(nuclide)
                             : probe.particle().neutron_xs(nuclide).nu_fission;
    w.push_back(mat.atom_density(j, dm) * xs);
  }
  int j = draw(w, seed);
  return j < 0 ? -1 : mat.nuclide_[j];
}

double macro_chi(XsProbe& probe, const Material& mat, double dm, double E)
{
  double sum = 0.0;
  for (int j = 0; j < mat.nuclide_.size(); ++j) {
    int nuclide = mat.nuclide_[j];
    double nf = probe.particle().neutron_xs(nuclide).nu_fission;
    if (nf > 0.0)
      sum += mat.atom_density(j, dm) * nf * fission_chi(nuclide, probe, E);
  }
  return sum;
}

} // namespace

void forward_homogeneous(const FrozenField& field, const MGTables& mg,
  Tag tag, int64_t n, const double a[2], double b, double k, uint64_t seed,
  SignedBank& out, double diagnostics[5], int part)
{
  if (field.n_regions() != 1 || !field.has_volumes())
    throw std::runtime_error("Forward homogeneous kernel needs one region with an exact volume.");
  if (n <= 0 || !(k > 0.0) || part < 0 || part > 4)
    throw std::runtime_error("Invalid forward homogeneous sample count, eigenvalue, or part.");
  std::fill(diagnostics, diagnostics + 5, 0.0);
  auto lo = field.box_lower_left(), hi = field.box_upper_right();
  double V = (hi.x - lo.x) * (hi.y - lo.y) * (hi.z - lo.z);
  if (std::abs(field.volume(0) - V) > 1e-10 * V)
    throw std::runtime_error("Homogeneous field volume must equal the source box volume.");
  HomogeneousPath path(field);
  const Material& mat = *model::materials[path.material];
  ChannelRegistry registry;
  for (int nuclide : mat.nuclide_) {
    const auto& nuc = *data::nuclides[nuclide];
    if (nuc.awr_ <= 1.0 || nuc.resonant_ || !nuc.index_inelastic_scatter_.empty())
      throw std::runtime_error("Forward homogeneous kernel supports stationary elastic targets and fission only.");
  }
  const int G = field.n_groups();
  const auto shape = tag == Tag::s ? FrozenField::Shape::s : FrozenField::Shape::f;
  XsProbe probe;
  vector<double> source(2 * G), row(G), low(G, 0.0);
  double source_mass = 0.0;
  for (int y = 0; y < 2; ++y) {
    for (int g = 0; g < G; ++g) {
      double q = a[y] * field.emission(0, static_cast<Tag>(y), g) * V;
      source[y * G + g] = std::abs(q);
      source_mass += std::abs(q);
      double st = mg.sigma_t(path.material, path.sqrtkT, g);
      if (!(st > 0.0))
        throw std::runtime_error("Homogeneous MG total cross sections must be positive.");
      for (int h = 0; h < G; ++h) {
        double production = tag == Tag::s
                              ? mg.nu_sigma_s(path.material, path.sqrtkT, g, h)
                              : mg.nu_sigma_f(path.material, path.sqrtkT, g) *
                                  mg.chi(path.material, path.sqrtkT, h) / k;
        low[h] += q * production / st;
      }
    }
  }
  for (int h = 0; h < G; ++h)
    low[h] -= b * field.emission(0, tag, h) * V;

  if (source_mass > 0.0 && part != 4) {
    for (int64_t i = 0; i < n; ++i) {
      uint64_t s = future_seed(static_cast<uint64_t>(i) * 1000003ULL + 43, seed);
      int yg = draw(source, &s), y = yg / G, g = yg % G;
      auto source_shape = y == 0 ? FrozenField::Shape::s : FrozenField::Shape::f;
      double dummy;
      double Ei = field.sample_shape(source_shape, 0, g, &s, dummy);
      double st = probe.total(path.material, Ei, path.sqrtkT, path.dm);
      double stm = mg.sigma_t(path.material, path.sqrtkT, g);
      double mg_prod = 0.0;
      for (int h = 0; h < G; ++h) {
        row[h] = tag == Tag::s ? mg.nu_sigma_s(path.material, path.sqrtkT, g, h)
                              : mg.chi(path.material, path.sqrtkT, h);
        mg_prod += row[h];
      }
      if (tag == Tag::f)
        mg_prod = mg.nu_sigma_f(path.material, path.sqrtkT, g);
      bool ce_component = prn(&s) < 0.5;
      double distance = -std::log(prn(&s)) / (ce_component ? st : stm);
      Direction ui = isotropic(&s);
      Position x = path.collision(path.birth(&s), ui, distance);
      Direction uo;
      double Eo;
      if (ce_component) {
        int nuclide = choose_nuclide(probe, mat, path.dm, tag, &s);
        if (nuclide < 0) {
          diagnostics[4] += 1.0;
          continue;
        }
        Particle& p = probe.scratch();
        p.u() = ui;
        p.E() = Ei;
        p.wgt() = 1.0;
        p.stream() = STREAM_TRACKING;
        p.seeds(STREAM_TRACKING) = s;
        if (tag == Tag::s) {
          elastic_scatter(nuclide, *data::nuclides[nuclide]->reactions_[0],
            ChannelRegistry::elastic_kT(nuclide, probe), p);
          Eo = p.E();
          uo = p.u();
        } else {
          SourceSite site;
          const auto& rx = sample_fission(nuclide, p);
          sample_fission_neutron(nuclide, rx, &site, p);
          Eo = site.E;
          uo = site.u;
        }
        s = p.seeds(STREAM_TRACKING);
      } else {
        int h = mg_prod > 0.0 ? draw(row, &s) : -1;
        if (h < 0) {
          diagnostics[4] += 1.0;
          continue;
        }
        Eo = field.sample_shape(shape, 0, h, &s, dummy);
        uo = isotropic(&s);
      }

      // The elastic law is compared after integrating out incident energy.
      // Every nuclide contributes its own image, even if another one sampled Eo.
      double ce = 0.0, qce = 0.0;
      if (tag == Tag::s) {
        double mu = std::clamp(ui.dot(uo), -1.0, 1.0);
        for (int j = 0; j < mat.nuclide_.size(); ++j) {
          int nuclide = mat.nuclide_[j];
          auto image = elastic_stationary(nuclide,
            ChannelRegistry::elastic_kT(nuclide, probe), Eo, mu);
          if (!(image.density > 0.0) || field.group(image.E_in) != g)
            continue;
          double h = field.shape(source_shape, 0, image.E_in);
          if (!(h > 0.0))
            continue;
          double sigt = probe.total(path.material, image.E_in, path.sqrtkT, path.dm);
          double sigel = mat.atom_density(j, path.dm) * probe.micro_elastic(nuclide);
          double total_el = elastic_total(probe, mat, path.dm);
          double term = h * std::exp(-sigt * distance) * sigel * image.density / (2.0 * PI);
          ce += term;
          if (total_el > 0.0)
            qce += term * sigt / total_el;
        }
      } else {
        // Incident energy remains a latent variable for ordinary densities.
        probe.total(path.material, Ei, path.sqrtkT, path.dm);
        double nf = probe.particle().macro_xs().nu_fission;
        double kernel = macro_chi(probe, mat, path.dm, Eo) / (4.0 * PI);
        ce = std::exp(-st * distance) * kernel / k;
        if (nf > 0.0)
          qce = std::exp(-st * distance) * st * kernel / nf;
      }
      int go = field.group(Eo);
      double mlaw = go < 0 ? 0.0 : field.shape(shape, 0, Eo) *
        (tag == Tag::s ? mg.nu_sigma_s(path.material, path.sqrtkT, g, go)
                      : mg_prod * mg.chi(path.material, path.sqrtkT, go)) /
        (4.0 * PI);
      double low_value = std::exp(-stm * distance) * mlaw;
      double qlow = mg_prod > 0.0 ? low_value * stm / mg_prod : 0.0;
      if (tag == Tag::f)
        low_value /= k;
      double proposal = 0.5 * (qce + qlow);
      if (!(proposal > 0.0) || !std::isfinite(proposal))
        throw std::runtime_error("Continuous forward sample has invalid mixture density.");
      double factor = std::copysign(source_mass / n, a[y]);
      diagnostics[0] += factor * ce / proposal;
      diagnostics[1] += factor * low_value / proposal;
      diagnostics[2] += std::abs(factor * (ce - low_value) / proposal);
      double value = part == 1 ? ce : part == 2 ? low_value : ce - low_value;
      double w = factor * value / proposal;
      if (w != 0.0)
        out.push_back({x, uo, Eo, w, tag});
    }
  }
  // Exact homogeneous low-order remainder, including arbitrary a,b,k.
  // This avoids assuming that an exported numerical field is a fixed point.
  if (part == 0 || part == 4) {
    vector<double> weights(G);
    double mass = 0.0;
    for (int h = 0; h < G; ++h) {
      weights[h] = std::abs(low[h]);
      mass += weights[h];
    }
    diagnostics[3] = mass;
    if (mass > 0.0) {
      for (int64_t i = 0; i < n; ++i) {
        uint64_t s = future_seed(static_cast<uint64_t>(i) * 1000033ULL + 97, seed);
        int h = draw(weights, &s);
        double density;
        double E = field.sample_shape(shape, 0, h, &s, density);
        auto x = path.birth(&s);
        auto u = isotropic(&s);
        out.push_back({x, u, E, std::copysign(mass / n, low[h]), tag});
      }
    }
  }
}

//==============================================================================
// Continuous correlated forward residual on any field (heterogeneous)
//==============================================================================

namespace {

struct PathSeg {
  double length;
  int32_t material;
  int64_t region;
  double sqrtkT, dm;
  Position start;
  Direction dir;
};

//! A forward path read lazily from the tracer, with the optical depth of a
//! given energy on demand.
struct ForwardPath {
  CharacteristicTracer tracer;
  SegmentList chunk;
  vector<PathSeg> seg;
  bool ended {false};

  explicit ForwardPath(const FrozenField& f) : tracer(f) {}

  void begin(Position x, Direction u)
  {
    tracer.begin(x, u);
    seg.clear();
    ended = false;
  }

  //! Make segment j available; false if the path ends before it
  bool ensure(size_t j)
  {
    while (seg.size() <= j && !ended) {
      tracer.extend(32, chunk);
      for (int i = 0; i < chunk.size(); ++i)
        seg.push_back({chunk.length[i], chunk.material[i], chunk.region[i],
          chunk.sqrtkT[i], chunk.density_mult[i], chunk.start[i],
          chunk.direction[i]});
      if (chunk.ends_in_vacuum || chunk.size() == 0)
        ended = true;
    }
    return seg.size() > j;
  }
};

//! Sigma_t of a few materials at one energy
struct TotalCache {
  int32_t mat[4] {-2, -2, -2, -2};
  double sqrtkT[4], dm[4], value[4];
  double E {-1.0};
  void reset(double e)
  {
    E = e;
    for (auto& m : mat)
      m = -2;
  }
  double get(XsProbe& probe, int32_t m, double kT, double d)
  {
    if (m == MATERIAL_VOID)
      return 0.0;
    for (int i = 0; i < 4; ++i)
      if (mat[i] == m && sqrtkT[i] == kT && dm[i] == d)
        return value[i];
    int i = 0;
    while (i < 3 && mat[i] != -2)
      ++i;
    mat[i] = m;
    sqrtkT[i] = kT;
    dm[i] = d;
    value[i] = probe.total(m, E, kT, d);
    return value[i];
  }
};

//! Optical depth to distance d along the path at energy E (CE)
double ce_depth(ForwardPath& path, double d, double E, XsProbe& probe, TotalCache& cache)
{
  cache.reset(E);
  double tau = 0.0, done = 0.0;
  for (size_t j = 0; done < d && path.ensure(j); ++j) {
    const auto& q = path.seg[j];
    double l = std::min(q.length, d - done);
    tau += cache.get(probe, q.material, q.sqrtkT, q.dm) * l;
    done += l;
  }
  return tau;
}

double scatter_production(XsProbe& probe, const ChannelRegistry& registry, int32_t m,
  double dm)
{
  const auto& mx = probe.particle().macro_xs();
  if (probe.E() < 1.0e6)
    return mx.total - mx.absorption;
  double prod = 0.0;
  for (const auto& c : registry.channels(m))
    if (c.kind != ChannelKind::fission)
      prod += ChannelRegistry::production(c, dm, probe);
  return prod;
}

double elastic_macro(XsProbe& probe, const Material& mat, double dm)
{
  double sum = 0.0;
  for (size_t j = 0; j < mat.nuclide_.size(); ++j)
    sum += mat.atom_density(j, dm) * probe.micro_elastic(mat.nuclide_[j]);
  return sum;
}

} // namespace

bool& hyb_ce_mode()
{
  static bool v = false;
  return v;
}

bool& hyb_all_images()
{
  static bool v = false;
  return v;
}

int& lr_lhs()
{
  static int v = 0;
  return v;
}

bool& lr_qoi_fissile()
{
  static bool f = false;
  return f;
}

QoiLanes& qoi_lanes()
{
  static QoiLanes v;
  return v;
}

GeomControl& geom_control()
{
  static GeomControl v;
  return v;
}

double& lr_qoi_seconds()
{
  static double v = 0.0;
  return v;
}

int& lr_qoi_capture_nuclide()
{
  static int v = -1;
  return v;
}

double qoi_capture_macro(XsProbe& probe, int32_t m, double dm)
{
  const int inuc = lr_qoi_capture_nuclide();
  if (inuc < 0 || m == MATERIAL_VOID)
    return 0.0;
  const auto& mat = *model::materials[m];
  for (size_t i = 0; i < mat.nuclide_.size(); ++i)
    if (mat.nuclide_[i] == inuc) {
      const auto& x = probe.particle().neutron_xs(inuc);
      return dm * mat.atom_density(i) * (x.absorption - x.fission);
    }
  return 0.0;
}

int& lr_qoi_K()
{
  static int v = 0;
  return v;
}

vector<double>& lr_qoi_cdf()
{
  static vector<double> v;
  return v;
}

BandMg& band_mg()
{
  static BandMg v;
  return v;
}

namespace {
int resolve_slot = 0;
}
ResolveLibrary& resolve_library(int slot)
{
  static ResolveLibrary lib[4];
  return lib[slot < 0 ? resolve_slot : slot];
}
void resolve_select(int slot)
{
  resolve_slot = slot;
}

namespace {
//! Flux per eV at E decoded from lane coefficients z of block b
double resolve_decode(const ResolveBlock& b, double E, const vector<double>& z)
{
  int j = static_cast<int>(std::upper_bound(b.edges.begin(), b.edges.end(), E) - b.edges.begin()) - 1;
  if (j < 0 || j >= b.n)
    return 0.0;
  if (b.U.empty()) {
    // band (subgroup) library: indicator lanes 1/sqrt(mass) on their bins
    if (b.band.empty())
      return 0.0;
    int k = b.band[j];
    return z[k] / std::sqrt(b.band_mass[k]) / E;
  }
  const double* u = &b.U[static_cast<size_t>(j) * b.L];
  double v = 0.0;
  for (int k = 0; k < b.L; ++k)
    v += u[k] * z[k];
  return v / E;
}
} // namespace

vector<double>& forward_group_weights()
{
  static vector<double> u;
  return u;
}

struct PckContext {
  vector<double> f_el;
  double lambda = 0.45;
  bool ok = false;
};
PckContext& pck_context()
{
  static PckContext c;
  return c;
}

ForwardEnergyImportance& forward_energy_importance()
{
  static ForwardEnergyImportance e;
  return e;
}

void forward_points(const FrozenField& field, const MGTables& mg, Tag tag, int part,
  int64_t n, const double a[2], double k, double lambda, uint64_t seed,
  ForwardPoints& out, double diagnostics[24])
{
  // The field's first-collision emission of tag `tag`, CE minus a
  // multigroup reconstruction, sampled as signed points (no bins). A source
  // neutron is drawn from the field (region and position by the emission
  // mass, source tag and group, energy from the source region's lift,
  // isotropic direction); a collision site on its path and an outgoing
  // state z = (path distance, E', Omega') are drawn from a mixture of the CE
  // and multigroup first-collision emissions; both densities are evaluated
  // at z, the CE elastic one with the incident energy integrated out through
  // the elastic images of every nuclide of the collision material.
  //
  // part 0: the density part, CE stationary elastic (tag s) or CE fission
  //   (tag f) against the multigroup emission times f (tag s: the elastic
  //   share of the CE scattering production of the material and group, any
  //   value in [0, 1] keeps the split exact; tag f: 1). w_ce and w_mg are
  //   the two terms of the signed weight (w = w_ce - w_mg).
  // part 1: CE non-elastic scattering production (inelastic, (n,xn)), drawn
  //   by OpenMC's scatter(), unpaired (w_ce only).
  // part 2: the multigroup scattering emission times 1 - f, unpaired (w_mg).
  // The multigroup reconstruction: Sigma_t,g, nu Sigma_s(g -> g') or
  // chi_g' nu Sigma_f,g, the collision region's lift within g', isotropic.
  // Fission emission includes 1 / k on both sides.
  const int64_t R = field.n_regions();
  const int G = field.n_groups();
  const auto& fe = field.fine_edges();
  std::fill(diagnostics, diagnostics + 24, 0.0);
  if (!field.has_shape(FrozenField::Shape::phi))
    throw std::runtime_error("forward_points needs the flux shape h_phi in the lift file.");
  out.clear();
  if (n <= 0)
    return;
  XsProbe probe;
  ChannelRegistry registry;
  const double sqrtkT0 = std::sqrt(K_BOLTZMANN * 293.6);
  const auto out_shape = tag == Tag::s ? FrozenField::Shape::s : FrozenField::Shape::f;

  // Source groups of part 1 (CE non-elastic scattering), drawn in
  // proportion to the emission times a group weight u_g, and weighted by
  // 1 / u_g: u_g = max(r_g, 0.01 max_g r_g) with r_g the largest ratio of
  // non-elastic production (inelastic, (n,xn), thermal channels) to the total
  // cross section of any material just below the top of a fine lift bin of
  // the group (the collision may be in any material), and u_g = 0 where r_g
  // = 0 (exact: no source there can scatter non-elastically). Other parts:
  // u_g = 1.
  vector<double> src_group(G, 1.0);
  if (part == 1) {
    std::fill(src_group.begin(), src_group.end(), 0.0);
    for (int32_t m = 0; m < static_cast<int32_t>(model::materials.size()); ++m) {
      for (size_t i = 0; i + 1 < fe.size(); ++i) {
        double Et = fe[i + 1] * (1.0 - 1e-12);
        int g = field.group(Et);
        if (g < 0)
          continue;
        double st = probe.total(m, Et, sqrtkT0, 1.0);
        double ne = 0.0;
        for (const auto& c : registry.channels(m))
          if (c.kind == ChannelKind::inelastic || c.kind == ChannelKind::thermal_elastic)
            ne += ChannelRegistry::production(c, 1.0, probe);
        if (ne > 0.0 && st > 0.0)
          src_group[g] = std::max(src_group[g], ne / st);
      }
    }
    double top = *std::max_element(src_group.begin(), src_group.end());
    if (!(top > 0.0))
      return;
    for (double& u : src_group)
      if (u > 0.0)
        u = std::max(u, 0.01 * top);
  }
  // Source-group weights set by the caller (forward_group_weights()), for
  // the other parts: every weight must be positive, so that no group with
  // emission loses its share
  const auto& ug = forward_group_weights();
  if (part != 1 && !ug.empty()) {
    if (static_cast<int>(ug.size()) != G)
      throw std::runtime_error("forward_points: the group weights need one value per group.");
    for (int g = 0; g < G; ++g) {
      if (!(ug[g] > 0.0))
        throw std::runtime_error("forward_points: group weights must be positive.");
      src_group[g] = ug[g];
    }
  }
  auto qmask = [&](int64_t, int g) { return src_group[g]; };

  // Source: region by emission mass, then (source tag, group)
  vector<double> wr(R, 0.0), qsum(R, 0.0);
  for (int64_t r = 0; r < R; ++r) {
    if (field.region_material(r) == MATERIAL_VOID)
      continue;
    for (int y = 0; y < 2; ++y)
      for (int g = 0; g < G; ++g)
        qsum[r] += std::abs(a[y]) * field.emission(r, static_cast<Tag>(y), g) * qmask(r, g);
    wr[r] = qsum[r] * field.volume(r);
  }
  VoxelOptions vo;
  vo.mode = VoxelMode::tabulated;
  vo.weights = wr;
  VoxelProposal voxel(field, vo);

  // Elastic share f(g, m) of the CE scattering production, weighted with
  // the flux lift (or 1/E) of the first region of each material
  const int n_mat = model::materials.size();
  vector<double> f_el(static_cast<size_t>(n_mat) * G, 1.0);
  if (tag == Tag::s) {
    vector<int64_t> rep(n_mat, -1);
    for (int64_t r = 0; r < R; ++r) {
      int32_t m = field.region_material(r);
      if (m >= 0 && rep[m] < 0)
        rep[m] = r;
    }
    for (int32_t m = 0; m < n_mat; ++m) {
      if (rep[m] < 0)
        continue;
      const Material& mat = *model::materials[m];
      vector<double> num(G, 0.0), den(G, 0.0);
      for (size_t i = 0; i + 1 < fe.size(); ++i) {
        double Em = std::sqrt(std::max(fe[i], 1e-11) * fe[i + 1]);
        int g = field.group(Em);
        if (g < 0)
          continue;
        double wgt = field.has_shape(FrozenField::Shape::phi)
                       ? field.shape(FrozenField::Shape::phi, rep[m], Em)
                       : 1.0 / Em;
        wgt *= fe[i + 1] - fe[i];
        probe.total(m, Em, sqrtkT0, 1.0);
        num[g] += wgt * elastic_macro(probe, mat, 1.0);
        den[g] += wgt * scatter_production(probe, registry, m, 1.0);
      }
      for (int g = 0; g < G; ++g)
        f_el[static_cast<size_t>(m) * G + g] =
          den[g] > 0.0 ? std::clamp(num[g] / den[g], 0.0, 1.0) : 1.0;
    }
  }

  if (part == 8 && tag == Tag::s) {
    pck_context().f_el = f_el;
    pck_context().lambda = lambda;
    pck_context().ok = true;
  }
  // P1 elastic transfer mubar(m, g, g') for the P1 multigroup partner
  // (part 4): incident energies from the flux lift of the material's first
  // region, nuclide by elastic cross section, OpenMC's elastic_scatter();
  // samples weighted by Sigma_el(E)
  vector<double> mubar(static_cast<size_t>(n_mat) * G * G, 0.0);
  if (part == 4 && tag == Tag::s) {
    vector<int64_t> rep(n_mat, -1);
    for (int64_t r = 0; r < R; ++r) {
      int32_t m = field.region_material(r);
      if (m >= 0 && rep[m] < 0)
        rep[m] = r;
    }
    vector<double> num(mubar.size(), 0.0), den(mubar.size(), 0.0);
    uint64_t sm = future_seed(7, seed);
    for (int32_t m = 0; m < n_mat; ++m) {
      if (rep[m] < 0)
        continue;
      const Material& mat = *model::materials[m];
      for (int g = 0; g < G; ++g)
        for (int i = 0; i < 4000; ++i) {
          double dd;
          double Ein = field.sample_shape(FrozenField::Shape::phi, rep[m], g, &sm, dd);
          probe.total(m, Ein, sqrtkT0, 1.0);
          Particle& p = probe.scratch();
          vector<double> wn;
          double el = 0.0;
          for (size_t j = 0; j < mat.nuclide_.size(); ++j) {
            wn.push_back(mat.atom_density(j, 1.0) * probe.micro_elastic(mat.nuclide_[j]));
            el += wn.back();
          }
          int jn = draw(wn, &sm);
          if (jn < 0)
            continue;
          int nuc = mat.nuclide_[jn];
          p.u() = {0.0, 0.0, 1.0};
          p.E() = Ein;
          p.E_last() = Ein;
          p.wgt() = 1.0;
          p.stream() = STREAM_TRACKING;
          p.seeds(STREAM_TRACKING) = sm;
          elastic_scatter(nuc, *data::nuclides[nuc]->reactions_[0],
            ChannelRegistry::elastic_kT(nuc, probe), p);
          sm = p.seeds(STREAM_TRACKING);
          int go = field.group(p.E());
          if (go < 0)
            continue;
          size_t key = (static_cast<size_t>(m) * G + g) * G + go;
          num[key] += el * p.u().z;
          den[key] += el;
        }
    }
    for (size_t i = 0; i < mubar.size(); ++i)
      mubar[i] = den[i] > 0.0 ? num[i] / den[i] : 0.0;
  }

  // Source energies drawn partly by the fission yield of a first collision
  // (forward_energy_importance): within group g, with probability beta from
  // h(E) rho(E) instead of the lift h(E), rho the largest nu Sigma_f /
  // Sigma_t of any material in the fine bin (mean of 4 points). The point
  // is weighted by h / q = 1 / ((1 - beta) + beta rho_j M / S), M and S the
  // group's sums of m_j and m_j rho_j (m_j the lift's mass in fine bin j).
  const auto& eimp = forward_energy_importance();
  const int nF = static_cast<int>(fe.size()) - 1;
  const bool use_eimp = eimp.beta > 0.0 && (eimp.tags & (1 << static_cast<int>(tag)));
  vector<double> rho;
  if (use_eimp) {
    rho.assign(nF, 0.0);
    for (int j = 0; j < nF; ++j) {
      for (int q = 0; q < 4; ++q) {
        double E = fe[j] + (q + 0.5) / 4.0 * (fe[j + 1] - fe[j]);
        for (int32_t m = 0; m < static_cast<int32_t>(model::materials.size()); ++m) {
          double st = probe.total(m, E, sqrtkT0, 1.0);
          const auto& xs = probe.particle().macro_xs();
          if (st > 0.0)
            rho[j] = std::max(rho[j], 0.25 * xs.nu_fission / st);
        }
      }
    }
  }
  // Per (region, source tag, group): fine-bin CDF of m_j rho_j, M and S
  struct ImpCdf { int i0 = 0; vector<double> cdf; double M = 0.0, S = 0.0; };
  std::unordered_map<int64_t, ImpCdf> imp_cache;
  auto imp_of = [&](int64_t r, int y, int g) -> const ImpCdf& {
    int64_t key = (r * 2 + y) * G + g;
    auto it = imp_cache.find(key);
    if (it != imp_cache.end())
      return it->second;
    ImpCdf c;
    const auto sh = y == 0 ? FrozenField::Shape::s : FrozenField::Shape::f;
    for (int j = 0; j < nF; ++j) {
      double Em = 0.5 * (fe[j] + fe[j + 1]);
      if (field.group(Em) != g)
        continue;
      if (c.cdf.empty())
        c.i0 = j;
      double mj = field.shape(sh, r, Em) * (fe[j + 1] - fe[j]);
      c.M += mj;
      c.S += mj * rho[j];
      c.cdf.push_back(c.S);
    }
    return imp_cache.emplace(key, std::move(c)).first->second;
  };

  ForwardPath path(field);
  TotalCache cache;
  vector<double> mgrow(G);
  for (int64_t i = 0; i < n; ++i) {
    uint64_t s = future_seed(static_cast<uint64_t>(i) * 1000003ULL + 61, seed);
    int64_t r0;
    auto rd = voxel.sample(&s, r0);
    if (r0 < 0 || !(qsum[r0] > 0.0))
      continue;
    // (source tag, group) in the region
    double x = prn(&s) * qsum[r0];
    int y = 0, g = 0;
    for (int yy = 0, done = 0; yy < 2 && !done; ++yy)
      for (int gg = 0; gg < G; ++gg) {
        x -= std::abs(a[yy]) * field.emission(r0, static_cast<Tag>(yy), gg) * qmask(r0, gg);
        y = yy;
        g = gg;
        if (x < 0.0) {
          done = 1;
          break;
        }
      }
    const auto src_shape = y == 0 ? FrozenField::Shape::s : FrozenField::Shape::f;
    double factor = std::copysign(qsum[r0] / rd.density / n / qmask(r0, g), a[y]);
    double dummy;
    double Ei;
    if (use_eimp) {
      const ImpCdf& ic = imp_of(r0, y, g);
      if (ic.S > 0.0 && ic.M > 0.0) {
        if (prn(&s) < eimp.beta) {
          double x2 = prn(&s) * ic.S;
          int jj = static_cast<int>(std::upper_bound(ic.cdf.begin(), ic.cdf.end(), x2) - ic.cdf.begin());
          jj = std::min<int>(jj, static_cast<int>(ic.cdf.size()) - 1);
          int j = ic.i0 + jj;
          Ei = fe[j] + prn(&s) * (fe[j + 1] - fe[j]);
        } else {
          Ei = field.sample_shape(src_shape, r0, g, &s, dummy);
        }
        int j = static_cast<int>(std::upper_bound(fe.begin(), fe.end(), Ei) - fe.begin()) - 1;
        j = std::clamp(j, 0, nF - 1);
        factor /= (1.0 - eimp.beta) + eimp.beta * rho[j] * ic.M / ic.S;
      } else {
        Ei = field.sample_shape(src_shape, r0, g, &s, dummy);
      }
    } else {
      Ei = field.sample_shape(src_shape, r0, g, &s, dummy);
    }
    Direction u0 = isotropic(&s);
    path.begin(rd.value, u0);

    // Which component draws the collision and the outgoing state
    // part 3: the density part with the kinematic multigroup partner
    const bool kinematic = part == 3 || part == 4;
    const bool partner_diag = part == 4;
    const bool resolve = part >= 5 && part <= 8;
    // part 8, tag f: the band component flies the source energy's own band
    // (the partner's attenuation), so the partner's weight stays bounded
    const ResolveLibrary& plib = resolve_library(1);
    int k_f = -1;
    if (part == 8 && tag == Tag::f) {
      const ResolveBlock* bf = plib.get(field.region_material(r0), g);
      if (bf && !bf->band.empty()) {
        int jb = static_cast<int>(std::upper_bound(bf->edges.begin(), bf->edges.end(), Ei) - bf->edges.begin()) - 1;
        if (jb >= 0 && jb < bf->n)
          k_f = bf->band[jb];
      }
    }
    const bool banded = (part == 8 && tag == Tag::s) || k_f >= 0;
    constexpr double lambda_p = 0.45;
    const int dpart = (kinematic || resolve) ? 0 : part;
    double u_comp = prn(&s);
    bool use_ce = dpart == 1 || (dpart == 0 && u_comp < lambda);
    // Third component (part 8): a band k of the proposal library by the
    // source's band masses a_k, the collision with the band's Sigma_t
    bool use_p = banded && !use_ce && u_comp < lambda + lambda_p;
    // The source's band masses a_k = c_k sqrt(mass_k) (band library, slot 1)
    const vector<double>* src_p = nullptr;
    const vector<double>* cdf_p = nullptr;
    const ResolveBlock* b_p = nullptr;
    if (banded && tag == Tag::s) {
      const int64_t key = ResolveLibrary::source_key(r0, y, g);
      auto it = plib.source.find(key);
      b_p = plib.get(field.region_material(r0), g);
      if (it != plib.source.end() && b_p && !b_p->band_mass.empty()) {
        src_p = &it->second;
        auto& cdf = plib.source_cdf[key];
        if (cdf.empty()) {
          double acc = 0.0;
          for (int k2 = 0; k2 < b_p->L; ++k2) {
            acc += std::max(0.0, (*src_p)[k2] * std::sqrt(b_p->band_mass[k2]));
            cdf.push_back(acc);
          }
        }
        cdf_p = &cdf;
      }
    }
    auto a_band = [&](int kb) {
      return src_p ? std::max(0.0, (*src_p)[kb] * std::sqrt(b_p->band_mass[kb])) : 0.0;
    };
    int k_p = tag == Tag::f ? k_f : -1;
    if (use_p && tag == Tag::s) {
      if (!cdf_p || !(cdf_p->back() > 0.0)) {
        diagnostics[4] += 1.0;
        continue;
      }
      double x = prn(&s) * cdf_p->back();
      k_p = static_cast<int>(std::upper_bound(cdf_p->begin(), cdf_p->end(), x) - cdf_p->begin());
      k_p = std::min(k_p, b_p->L - 1);
    }
    auto band_sigma = [&](int32_t m, int kb) {
      const ResolveBlock* bb = plib.get(m, g);
      return bb ? bb->D[kb] : 0.0;
    };
    double tau_star = -std::log(prn(&s));
    // Walk to the collision with the chosen component's Sigma_t
    cache.reset(Ei);
    double tau = 0.0, dist = 0.0;
    size_t jc = 0;
    bool hit = false;
    for (size_t j = 0; path.ensure(j); ++j) {
      const auto& q = path.seg[j];
      double st = q.material == MATERIAL_VOID ? 0.0
                  : use_ce ? cache.get(probe, q.material, q.sqrtkT, q.dm)
                  : use_p  ? band_sigma(q.material, k_p)
                           : mg.sigma_t(q.material, q.sqrtkT, g);
      if (st * q.length >= tau_star - tau) {
        dist += (tau_star - tau) / st;
        jc = j;
        hit = true;
        break;
      }
      tau += st * q.length;
      dist += q.length;
    }
    if (!hit) {
      diagnostics[5] += 1.0;
      continue;
    }
    const PathSeg qc = path.seg[jc];
    double before = 0.0;
    for (size_t j = 0; j < jc; ++j)
      before += path.seg[j].length;
    Position xc = qc.start + (dist - before) * qc.dir;
    const int32_t mc = qc.material;
    const Material& mat = *model::materials[mc];
    // Multigroup optical depth to the collision (group g)
    double tau_mg = 0.0;
    for (size_t j = 0; j <= jc; ++j) {
      const auto& q = path.seg[j];
      double l = (j == jc) ? dist - before : q.length;
      if (q.material != MATERIAL_VOID)
        tau_mg += mg.sigma_t(q.material, q.sqrtkT, g) * l;
    }
    const double st_mg = mg.sigma_t(mc, qc.sqrtkT, g);

    double Eo = 0.0;
    Direction uo {0.0, 0.0, 1.0};
    double w_ce = 0.0, w_mg = 0.0;

    if (dpart == 1) {
      // CE non-elastic scattering, analog at Ei
      double st = probe.total(mc, Ei, qc.sqrtkT, qc.dm);
      double prod = scatter_production(probe, registry, mc, qc.dm);
      double el = elastic_macro(probe, mat, qc.dm);
      double nonel = prod - el;
      if (!(nonel > 0.0) || !(st > 0.0)) {
        diagnostics[4] += 1.0;
        continue;
      }
      // Nuclide and reaction among the non-elastic scatterings: draw by
      // scatter() until it is not elastic (rejection keeps the conditional
      // law exact)
      bool ok = false;
      for (int tries = 0; tries < 1000 && !ok; ++tries) {
        probe.total(mc, Ei, qc.sqrtkT, qc.dm);
        Particle& p = probe.scratch();
        double ts = 0.0;
        for (size_t j = 0; j < mat.nuclide_.size(); ++j) {
          const auto& nx = p.neutron_xs(mat.nuclide_[j]);
          ts += mat.atom_density(j, qc.dm) * (nx.total - nx.absorption);
        }
        double xx = prn(&s) * ts;
        int nuc = mat.nuclide_.back();
        for (size_t j = 0; j < mat.nuclide_.size(); ++j) {
          const auto& nx = p.neutron_xs(mat.nuclide_[j]);
          xx -= mat.atom_density(j, qc.dm) * (nx.total - nx.absorption);
          if (xx < 0.0) {
            nuc = mat.nuclide_[j];
            break;
          }
        }
        p.u() = qc.dir;
        p.E() = Ei;
        p.E_last() = Ei;
        p.wgt() = 1.0;
        p.stream() = STREAM_TRACKING;
        p.seeds(STREAM_TRACKING) = s;
        p.local_secondary_bank().clear();
        p.n_secondaries() = 0;
        scatter(p, nuc);
        s = p.seeds(STREAM_TRACKING);
        int mt = p.event_mt();
        double yld = p.wgt() * (1.0 + static_cast<double>(p.local_secondary_bank().size()));
        p.local_secondary_bank().clear();
        p.n_secondaries() = 0;
        if (mt == ELASTIC)
          continue;
        ok = true;
        Eo = p.E();
        uo = p.u();
        // Expected yield of the non-elastic channel: its production over
        // Sigma_t, with this sample's multiplicity relative to the mean
        // multiplicity folded into nonel (the draw is by cross section)
        double xs_nonel = 0.0;
        for (size_t j = 0; j < mat.nuclide_.size(); ++j) {
          const auto& nx = p.neutron_xs(mat.nuclide_[j]);
          xs_nonel += mat.atom_density(j, qc.dm) * (nx.total - nx.absorption);
        }
        xs_nonel -= el;
        w_ce = factor * xs_nonel / st * yld;
        out.add(nuc, mt, mc, field.group(Eo), w_ce);
      }
      if (!ok) {
        diagnostics[4] += 1.0;
        continue;
      }
    } else if (dpart == 2) {
      // Multigroup scattering times (1 - f), unpaired
      double out_sum = 0.0;
      for (int h = 0; h < G; ++h) {
        mgrow[h] = mg.nu_sigma_s(mc, qc.sqrtkT, g, h);
        out_sum += mgrow[h];
      }
      int h = draw(mgrow, &s);
      if (h < 0 || !(st_mg > 0.0)) {
        diagnostics[4] += 1.0;
        continue;
      }
      Eo = field.sample_shape(FrozenField::Shape::s, qc.region, h, &s, dummy);
      uo = isotropic(&s);
      w_mg = factor * out_sum / st_mg * (1.0 - f_el[static_cast<size_t>(mc) * G + g]);
      out.add(-1, 991, mc, field.group(Eo), w_mg);
    } else {
      // Density part: draw the outgoing state from the chosen component
      double mg_out = 0.0;
      for (int h = 0; h < G; ++h) {
        mgrow[h] = tag == Tag::s ? mg.nu_sigma_s(mc, qc.sqrtkT, g, h)
                                 : mg.chi(mc, qc.sqrtkT, h);
        mg_out += tag == Tag::s ? mgrow[h] : 0.0;
      }
      if (tag == Tag::f)
        mg_out = mg.nu_sigma_f(mc, qc.sqrtkT, g);
      double Ein_draw = Ei;
      if (use_p && tag == Tag::s) {
        // incident energy uniform in lethargy over the band's bins
        const ResolveBlock* bb = plib.get(mc, g);
        if (!bb || bb->band_bins[k_p].empty()) {
          diagnostics[4] += 1.0;
          continue;
        }
        const auto& cdf = bb->band_cdf[k_p];
        double x = prn(&s) * cdf.back();
        int ib = static_cast<int>(std::upper_bound(cdf.begin(), cdf.end(), x) - cdf.begin());
        ib = std::min(ib, static_cast<int>(cdf.size()) - 1);
        int jb = bb->band_bins[k_p][ib];
        Ein_draw = bb->edges[jb] * std::pow(bb->edges[jb + 1] / bb->edges[jb], prn(&s));
      }
      if (use_ce || use_p) {
        const double Ei = Ein_draw;
        probe.total(mc, Ei, qc.sqrtkT, qc.dm);
        Particle& p = probe.scratch();
        vector<double> wn;
        for (size_t j = 0; j < mat.nuclide_.size(); ++j) {
          int nuc = mat.nuclide_[j];
          double xs = tag == Tag::s ? probe.micro_elastic(nuc) : p.neutron_xs(nuc).nu_fission;
          wn.push_back(mat.atom_density(j, qc.dm) * xs);
        }
        int jn = draw(wn, &s);
        if (jn < 0) {
          diagnostics[4] += 1.0;
          continue;
        }
        int nuc = mat.nuclide_[jn];
        p.u() = qc.dir;
        p.E() = Ei;
        p.E_last() = Ei;
        p.wgt() = 1.0;
        p.stream() = STREAM_TRACKING;
        p.seeds(STREAM_TRACKING) = s;
        if (tag == Tag::s) {
          elastic_scatter(nuc, *data::nuclides[nuc]->reactions_[0],
            ChannelRegistry::elastic_kT(nuc, probe), p);
          Eo = p.E();
          uo = p.u();
        } else {
          SourceSite site;
          const auto& rx = sample_fission(nuc, p);
          sample_fission_neutron(nuc, rx, &site, p);
          Eo = site.E;
          uo = site.u;
        }
        s = p.seeds(STREAM_TRACKING);
      } else {
        int h = mg_out > 0.0 ? draw(mgrow, &s) : -1;
        if (h < 0) {
          diagnostics[4] += 1.0;
          continue;
        }
        Eo = field.sample_shape(out_shape, qc.region, h, &s, dummy);
        uo = isotropic(&s);
      }
      // Densities at z = (dist, Eo, uo) given the source (x0, u0, y, g)
      double ce = 0.0, qce = 0.0;
      // Partner diagnostics (see forward.h): m1s, m1 = the CE kernel on the
      // multigroup-attenuated group flux with the source lift / the
      // collision region's flux lift; p0, p1 = the Legendre P0 / P0+P1
      // truncation of m1 in the incident-outgoing cosine; c0 = the
      // incident-energy average of m1 (fission)
      const double tm_c = std::exp(-tau_mg);
      double m1s = 0.0, m1 = 0.0, p0 = 0.0, p1 = 0.0, c0 = 0.0;
      vector<std::pair<int, double>> by_nuc; // CE terms by nuclide
      // RESOLVE partner: carry the source's lane coefficients along the path
      double rs = 0.0, rs1 = 0.0, rs3 = 0.0, rs7 = 0.0, q_band = 0.0;
      bool band_mode = false;
      const ResolveBlock* rb = nullptr;
      vector<double> zeta;
      if (resolve) {
        const auto& lib = resolve_library(0);
        auto it = lib.source.find(ResolveLibrary::source_key(r0, y, g));
        int cur = field.region_material(r0);
        const ResolveBlock* bs = lib.get(cur, g);
        if (it != lib.source.end() && bs && bs->U.empty() && !bs->band.empty()) {
          // band library: no lane propagation; each image's band is attenuated
          // on its own (band_flux below)
          band_mode = true;
          zeta = it->second;
          rb = lib.get(mc, g);
        } else if (it != lib.source.end()) {
          zeta = it->second;
          for (size_t j = 0; j <= jc && !zeta.empty(); ++j) {
            const auto& q = path.seg[j];
            if (q.material == MATERIAL_VOID)
              continue;
            if (q.material != cur) {
              auto ic = lib.cross.find(ResolveLibrary::cross_key(cur, q.material, g));
              const ResolveBlock* bt = lib.get(q.material, g);
              if (ic == lib.cross.end() || !bt) {
                zeta.clear();
                break;
              }
              vector<double> zn(bt->L, 0.0);
              const int Lf = static_cast<int>(zeta.size());
              for (int a = 0; a < bt->L; ++a)
                for (int b = 0; b < Lf; ++b)
                  zn[a] += ic->second[static_cast<size_t>(a) * Lf + b] * zeta[b];
              zeta.swap(zn);
              cur = q.material;
            }
            const ResolveBlock* bc = lib.get(cur, g);
            double l = (j == jc) ? dist - before : q.length;
            for (int k2 = 0; k2 < bc->L; ++k2)
              zeta[k2] *= std::exp(-bc->D[k2] * l);
          }
          if (!zeta.empty() && cur == mc)
            rb = lib.get(mc, g);
        }
      }
      // The partner's uncollided flux per eV at E (lanes or bands)
      auto partner_flux = [&](double E) {
        if (!rb)
          return 0.0;
        if (!band_mode)
          return resolve_decode(*rb, E, zeta);
        int jb = static_cast<int>(std::upper_bound(rb->edges.begin(), rb->edges.end(), E) - rb->edges.begin()) - 1;
        if (jb < 0 || jb >= rb->n)
          return 0.0;
        int kb = rb->band[jb];
        double tk = 0.0;
        const auto& lib0 = resolve_library(0);
        for (size_t j2 = 0; j2 <= jc; ++j2) {
          const auto& q = path.seg[j2];
          if (q.material == MATERIAL_VOID)
            continue;
          const ResolveBlock* bq = lib0.get(q.material, g);
          double l = (j2 == jc) ? dist - before : q.length;
          tk += (bq ? bq->D[kb] : 0.0) * l;
        }
        return zeta[kb] / std::sqrt(rb->band_mass[kb]) * std::exp(-tk) / E;
      };
      if (tag == Tag::s) {
        double mu = std::clamp(qc.dir.dot(uo), -1.0, 1.0);
        for (size_t j = 0; j < mat.nuclide_.size(); ++j) {
          int nuc = mat.nuclide_[j];
          probe.total(mc, Eo, qc.sqrtkT, qc.dm); // for elastic_kT
          auto image = elastic_stationary(nuc, ChannelRegistry::elastic_kT(nuc, probe), Eo, mu);
          if (!(image.density > 0.0) || field.group(image.E_in) != g)
            continue;
          double hsrc = field.shape(src_shape, r0, image.E_in);
          if (!(hsrc > 0.0)) {
            // no CE term here; the band partner may still have flux
            if (rb) {
              probe.total(mc, image.E_in, qc.sqrtkT, qc.dm);
              rs += partner_flux(image.E_in) * mat.atom_density(j, qc.dm) *
                    probe.micro_elastic(nuc) * image.density / (2.0 * PI);
            }
            continue;
          }
          double tau_i = ce_depth(path, dist, image.E_in, probe, cache);
          double st_c = probe.total(mc, image.E_in, qc.sqrtkT, qc.dm);
          double sel = mat.atom_density(j, qc.dm) * probe.micro_elastic(nuc);
          double el_tot = elastic_macro(probe, mat, qc.dm);
          double term = hsrc * std::exp(-tau_i) * sel * image.density / (2.0 * PI);
          ce += term;
          by_nuc.push_back({nuc, term});
          if (el_tot > 0.0)
            qce += term * st_c / el_tot;
          double kin = sel * image.density / (2.0 * PI);
          if (rb)
            rs += partner_flux(image.E_in) * kin;
          m1s += tm_c * hsrc * kin;
          m1 += tm_c * field.shape(FrozenField::Shape::phi, qc.region, image.E_in) * kin;
        }
        if (banded && src_p) {
          // density of the band component at z, over every image in group g
          const ResolveBlock* bb = plib.get(mc, g);
          for (size_t j = 0; bb && j < mat.nuclide_.size(); ++j) {
            int nuc = mat.nuclide_[j];
            probe.total(mc, Eo, qc.sqrtkT, qc.dm);
            auto image = elastic_stationary(nuc, ChannelRegistry::elastic_kT(nuc, probe), Eo, mu);
            if (!(image.density > 0.0) || field.group(image.E_in) != g)
              continue;
            int jb = static_cast<int>(std::upper_bound(bb->edges.begin(), bb->edges.end(), image.E_in) - bb->edges.begin()) - 1;
            if (jb < 0 || jb >= bb->n)
              continue;
            int kb = bb->band[jb];
            if (!(a_band(kb) > 0.0))
              continue;
            double tk = 0.0;
            for (size_t j2 = 0; j2 <= jc; ++j2) {
              const auto& q = path.seg[j2];
              if (q.material == MATERIAL_VOID)
                continue;
              double l = (j2 == jc) ? dist - before : q.length;
              tk += band_sigma(q.material, kb) * l;
            }
            probe.total(mc, image.E_in, qc.sqrtkT, qc.dm);
            double sel = mat.atom_density(j, qc.dm) * probe.micro_elastic(nuc);
            double el_tot = elastic_macro(probe, mat, qc.dm);
            // draw density of the incident energy in band kb [1/eV]: the bin's
            // share of the band's cumulative weight, uniform in lethargy
            const auto& cdf = bb->band_cdf[kb];
            int pos = static_cast<int>(std::lower_bound(bb->band_bins[kb].begin(),
                        bb->band_bins[kb].end(), jb) - bb->band_bins[kb].begin());
            double wj = cdf[pos] - (pos > 0 ? cdf[pos - 1] : 0.0);
            double dj = std::log(bb->edges[jb + 1] / bb->edges[jb]);
            double pE = wj / (cdf.back() * dj * image.E_in);
            if (el_tot > 0.0)
              q_band += a_band(kb) * bb->D[kb] * std::exp(-tk) * pE *
                        sel / el_tot * image.density / (2.0 * PI);
          }
        }
        if (rb && part != 7 && part != 8) {
          // Legendre moments of the RESOLVE partner in the lab cosine, to P7
          constexpr int NR = 96, NL = 8;
          probe.total(mc, Eo, qc.sqrtkT, qc.dm);
          vector<double> kTr(mat.nuclide_.size());
          for (size_t j = 0; j < mat.nuclide_.size(); ++j)
            kTr[j] = ChannelRegistry::elastic_kT(mat.nuclide_[j], probe);
          auto legendre = [](double x, double* P) {
            P[0] = 1.0;
            P[1] = x;
            for (int l = 2; l < NL; ++l)
              P[l] = ((2 * l - 1) * x * P[l - 1] - (l - 1) * P[l - 2]) / l;
          };
          double S[NL] = {0.0};
          double P[NL];
          for (int iq = 0; iq < NR; ++iq) {
            double mq = -1.0 + (iq + 0.5) * 2.0 / NR;
            legendre(mq, P);
            for (size_t j = 0; j < mat.nuclide_.size(); ++j) {
              int nuc = mat.nuclide_[j];
              auto image = elastic_stationary(nuc, kTr[j], Eo, mq);
              if (!(image.density > 0.0) || field.group(image.E_in) != g)
                continue;
              double dv = partner_flux(image.E_in);
              if (dv == 0.0)
                continue;
              probe.total(mc, image.E_in, qc.sqrtkT, qc.dm);
              double v = dv * mat.atom_density(j, qc.dm) * probe.micro_elastic(nuc) *
                         image.density / (2.0 * PI);
              for (int l = 0; l < NL; ++l)
                S[l] += 2.0 * PI * v * P[l] * 2.0 / NR;
            }
          }
          legendre(mu, P);
          double acc = 0.0;
          for (int l = 0; l < NL; ++l) {
            acc += (2 * l + 1) * S[l] * P[l] / (4.0 * PI);
            if (l == 1)
              rs1 = acc;
            if (l == 3)
              rs3 = acc;
          }
          rs7 = acc;
        }
        // Legendre moments S_l(E') = 2 pi int P_l(mu) m1(E', mu) dmu / tm_c
        // by midpoint quadrature in the lab cosine
        constexpr int NQ = 32;
        if (kinematic) {
        vector<double> kTn(mat.nuclide_.size());
        probe.total(mc, Eo, qc.sqrtkT, qc.dm);
        for (size_t j = 0; j < mat.nuclide_.size(); ++j)
          kTn[j] = ChannelRegistry::elastic_kT(mat.nuclide_[j], probe);
        double S0 = 0.0, S1 = 0.0;
        for (int iq = 0; iq < NQ; ++iq) {
          double mq = -1.0 + (iq + 0.5) * 2.0 / NQ;
          for (size_t j = 0; j < mat.nuclide_.size(); ++j) {
            int nuc = mat.nuclide_[j];
            auto image = elastic_stationary(nuc, kTn[j], Eo, mq);
            if (!(image.density > 0.0) || field.group(image.E_in) != g)
              continue;
            double hp = field.shape(FrozenField::Shape::phi, qc.region, image.E_in);
            if (!(hp > 0.0))
              continue;
            probe.total(mc, image.E_in, qc.sqrtkT, qc.dm);
            double v = hp * mat.atom_density(j, qc.dm) * probe.micro_elastic(nuc) *
                       image.density / (2.0 * PI);
            S0 += 2.0 * PI * v * 2.0 / NQ;
            S1 += 2.0 * PI * v * mq * 2.0 / NQ;
          }
        }
        p0 = tm_c * S0 / (4.0 * PI);
        p1 = tm_c * (S0 + 3.0 * mu * S1) / (4.0 * PI);
        }
      } else {
        double tau_c = ce_depth(path, dist, Ei, probe, cache);
        double st_c = probe.total(mc, Ei, qc.sqrtkT, qc.dm);
        double nf = probe.particle().macro_xs().nu_fission;
        double kernel = macro_chi(probe, mat, qc.dm, Eo) / (4.0 * PI);
        ce = std::exp(-tau_c) * kernel / k;
        for (size_t j = 0; j < mat.nuclide_.size(); ++j) {
          int nuc = mat.nuclide_[j];
          double nfj = probe.particle().neutron_xs(nuc).nu_fission;
          if (nfj > 0.0)
            by_nuc.push_back({nuc, std::exp(-tau_c) * mat.atom_density(j, qc.dm) * nfj *
                                     fission_chi(nuc, probe, Eo) / (4.0 * PI) / k});
        }
        if (nf > 0.0)
          qce = std::exp(-tau_c) * st_c * kernel / nf;
        if (k_f >= 0 && nf > 0.0) {
          // the band component: distance with the band's Sigma_t in every
          // material, outgoing energy from the CE fission law at Ei
          double tk = 0.0;
          for (size_t j2 = 0; j2 <= jc; ++j2) {
            const auto& q = path.seg[j2];
            if (q.material == MATERIAL_VOID)
              continue;
            double l = (j2 == jc) ? dist - before : q.length;
            tk += band_sigma(q.material, k_f) * l;
          }
          q_band = band_sigma(mc, k_f) * std::exp(-tk) * kernel / nf;
        }
        double hs = field.shape(src_shape, r0, Ei);
        if (rb && hs > 0.0)
          rs = rs1 = rs3 = rs7 = partner_flux(Ei) / hs * kernel / k;
        m1s = tm_c * kernel / k;
        m1 = hs > 0.0 ? tm_c * field.shape(FrozenField::Shape::phi, qc.region, Ei) / hs * kernel / k : 0.0;
        p0 = p1 = m1;
        // Average of the kernel over E ~ h_phi in group g: the multigroup
        // nu Sigma_f,g times the nu Sigma_f-weighted spectrum of 16 draws
        constexpr int NE = 16;
        double dd, num = 0.0, den = 0.0;
        for (int ie = 0; ie < (partner_diag ? NE : 0); ++ie) {
          double Ej = field.sample_shape(FrozenField::Shape::phi, qc.region, g, &s, dd);
          probe.total(mc, Ej, qc.sqrtkT, qc.dm);
          num += macro_chi(probe, mat, qc.dm, Eo);
          den += probe.particle().macro_xs().nu_fission;
        }
        if (den > 0.0)
          c0 = tm_c * mg.nu_sigma_f(mc, qc.sqrtkT, g) * num / den / (4.0 * PI) / k;
      }
      int go = field.group(Eo);
      double low = 0.0, qlow = 0.0;
      if (go >= 0) {
        double hout = field.shape(out_shape, qc.region, Eo);
        double law = (tag == Tag::s ? mg.nu_sigma_s(mc, qc.sqrtkT, g, go)
                                    : mg_out * mg.chi(mc, qc.sqrtkT, go)) * hout / (4.0 * PI);
        double tm = std::exp(-tau_mg);
        low = tm * law;
        if (tag == Tag::s)
          low *= f_el[static_cast<size_t>(mc) * G + g];
        else
          low /= k;
        if (mg_out > 0.0)
          qlow = tm * st_mg * law / mg_out;
      }
      double proposal = banded ? lambda * qce + lambda_p * q_band + (1.0 - lambda - lambda_p) * qlow
                               : lambda * qce + (1.0 - lambda) * qlow;
      if (!(proposal > 0.0) || !std::isfinite(proposal)) {
        diagnostics[4] += 1.0;
        continue;
      }
      w_ce = factor * ce / proposal;
      w_mg = factor * (resolve ? (part == 6 ? rs3 : rs) : kinematic ? (tag == Tag::s ? p1 : m1) : low) / proposal;
      if (resolve) {
        const double fq = factor / proposal;
        diagnostics[17] += fq * std::abs(ce - rs);
        diagnostics[18] += fq * std::abs(ce - rs1);
        diagnostics[19] += fq * std::abs(ce - rs3);
        diagnostics[20] += fq * std::abs(ce - rs7);
      }
      const double fp = factor / proposal;
      if (tag == Tag::f)
        p0 = c0; // fission: the energy-shape closure uses the averaged kernel
      diagnostics[6] += fp * std::abs(ce - m1s);
      diagnostics[7] += fp * std::abs(ce - m1);
      diagnostics[8] += fp * std::abs(ce - p1);
      diagnostics[9] += fp * std::abs(ce - (tag == Tag::s ? p0 : m1));
      diagnostics[10] += fp * std::abs(p0 - low);
      diagnostics[11] += fp * std::abs(p1 - p0);
      diagnostics[12] += fp * std::abs(m1 - p1);
      diagnostics[13] += fp * m1;
      diagnostics[14] += fp * m1s;
      diagnostics[15] += fp * (p0 - low);
      if (part == 4 && tag == Tag::s && go >= 0) {
        double mu_io = std::clamp(qc.dir.dot(uo), -1.0, 1.0);
        double pn = low * (1.0 + 3.0 * mu_io *
                                   mubar[(static_cast<size_t>(mc) * G + g) * G + go]);
        diagnostics[16] += fp * std::abs(ce - pn);
      }
      for (const auto& t : by_nuc)
        out.add(t.first, tag == Tag::s ? 2 : 18, mc, go, fp * t.second);
      out.add(-1, tag == Tag::s ? 990 : 992, mc, go, w_mg);
    }
    diagnostics[0] += w_ce;
    diagnostics[1] += w_mg;
    diagnostics[2] += std::abs(w_ce - w_mg);
    diagnostics[3] += std::abs(w_ce) + std::abs(w_mg);
    out.r.push_back(xc);
    out.u.push_back(uo);
    out.E.push_back(Eo);
    out.region.push_back(qc.region);
    out.material.push_back(mc);
    out.w_ce.push_back(w_ce);
    out.w_mg.push_back(w_mg);
    out.group_in.push_back(g);
    out.src.push_back(rd.value);
    out.src_region.push_back(r0);
    out.src_tag.push_back(y);
    out.factor.push_back(factor);
    out.dist.push_back(dist);
  }
}

//==============================================================================
// Band first-flight sweep: the closure of a band partner
//==============================================================================

vector<double>& band_moment_centroids()
{
  static vector<double> c;
  return c;
}

std::pair<vector<double>, vector<double>>& band_moments()
{
  static std::pair<vector<double>, vector<double>> m;
  return m;
}

vector<double>& band_external_source()
{
  static vector<double> q;
  return q;
}

void band_sweep(const FrozenField& field, int slot, int64_t n_rays, double dead,
  double active, uint64_t seed, vector<double>& Phi, vector<int>& offset, int n_sample,
  int tags)
{
  // tags: bit 0 the field's tag-s emission, bit 1 its tag-f emission; 0: the
  // external source band_external_source() [regions][bands], per unit volume
  // (integrated over each band's energies and over angle).
  // With n_sample > 0, each ray carries only n_sample bands per group, drawn
  // stratified from the bands' source mass over cross section (sum of V q / s),
  // each tallied with weight 1/(n_sample p_k): unbiased, at the cost of G
  // n_sample bands per segment instead of all of them.
  // Long random rays (uniform start in the field's box, isotropic, reflected)
  // carry the uncollided flux of the field's emission (amplitudes 1) in every
  // band of the band library in slot, with the flat source of each region:
  // per segment psi_out = q/s + (psi_in - q/s) exp(-s l). After a dead
  // length, the segment integrals of psi are tallied per region, so that
  // Phi[r][i] = 4 pi V_box / (total active length) * sum int psi ds is the
  // region-integrated band flux. The local part of each segment integral,
  // (q/s) l, is replaced by its expectation (needs the exact region volumes):
  // a control variate that removes the track-length noise.
  const auto& lib = resolve_library(slot);
  const int G = lib.n_groups;
  const int64_t R = field.n_regions();
  offset.assign(G + 1, 0);
  for (int g = 0; g < G; ++g) {
    int L = 0;
    for (int m = 0; m < lib.n_mat; ++m)
      if (const ResolveBlock* b = lib.get(m, g))
        L = std::max(L, b->L);
    offset[g + 1] = offset[g] + L;
  }
  const int NL = offset[G];
  // band sources per region, and band cross sections per material
  vector<double> q(static_cast<size_t>(R) * NL, 0.0);
  for (int64_t r = 0; r < R; ++r) {
    int32_t m = field.region_material(r);
    if (m < 0)
      continue;
    for (int g = 0; g < G; ++g) {
      const ResolveBlock* b = lib.get(m, g);
      if (!b)
        continue;
      for (int y = 0; y < 2; ++y) {
        if (!(tags & (1 << y)))
          continue;
        auto it = lib.source.find(ResolveLibrary::source_key(r, y, g));
        if (it == lib.source.end())
          continue;
        double Q = field.emission(r, static_cast<Tag>(y), g);
        for (int k = 0; k < b->L; ++k)
          q[static_cast<size_t>(r) * NL + offset[g] + k] +=
            Q * std::max(0.0, it->second[k] * std::sqrt(b->band_mass[k])) / (4.0 * PI);
      }
    }
  }
  if (tags == 0) {
    const auto& ext = band_external_source();
    if (static_cast<int64_t>(ext.size()) != R * NL)
      throw std::runtime_error("band_sweep: the external source has the wrong size.");
    for (size_t i = 0; i < q.size(); ++i)
      q[i] = ext[i] / (4.0 * PI);
  }
  vector<double> sig(static_cast<size_t>(lib.n_mat) * NL, 0.0);
  for (int m = 0; m < lib.n_mat; ++m)
    for (int g = 0; g < G; ++g)
      if (const ResolveBlock* b = lib.get(m, g))
        for (int k = 0; k < b->L; ++k)
          sig[static_cast<size_t>(m) * NL + offset[g] + k] = b->D[k];

  Phi.assign(static_cast<size_t>(R) * NL, 0.0);
  // band draw probabilities by group
  vector<double> pk(NL, 0.0), cdfk(NL, 0.0);
  if (n_sample > 0) {
    // by source mass times mean free path: the transient part (the only one
    // sampled) is largest for the weakly attenuated bands
    for (int64_t r = 0; r < R; ++r) {
      int32_t m = field.region_material(r);
      if (m < 0)
        continue;
      for (int i = 0; i < NL; ++i) {
        double sgi = sig[static_cast<size_t>(m) * NL + i];
        if (sgi > 0.0)
          pk[i] += q[static_cast<size_t>(r) * NL + i] * field.volume(r) / sgi;
      }
    }
    for (int g = 0; g < G; ++g) {
      double tot = 0.0;
      for (int i = offset[g]; i < offset[g + 1]; ++i)
        tot += pk[i];
      double acc = 0.0;
      for (int i = offset[g]; i < offset[g + 1]; ++i) {
        pk[i] = tot > 0.0 ? pk[i] / tot : 0.0;
        acc += pk[i];
        cdfk[i] = acc;
      }
    }
  }
  vector<int> active_bands;
  vector<double> band_w(NL, 1.0);
  // paired multigroup lanes on the same rays (band_mg): the field's group
  // emission per unit volume, the long rays' MG totals, the same transient
  // tally and closed-form local part as the bands
  auto& bmg = band_mg();
  const int GM = (!bmg.st.empty() && bmg.G > 0) ? bmg.G : 0;
  vector<double> q_mg(static_cast<size_t>(R) * std::max(GM, 1), 0.0), psi_mg(std::max(GM, 1), 0.0);
  bmg.phi.assign(static_cast<size_t>(R) * std::max(GM, 1), 0.0);
  if (GM > 0) {
    for (int64_t r = 0; r < R; ++r) {
      if (field.region_material(r) < 0)
        continue;
      for (int g = 0; g < GM; ++g)
        for (int y = 0; y < 2; ++y)
          if (tags & (1 << y))
            q_mg[static_cast<size_t>(r) * GM + g] += field.emission(r, static_cast<Tag>(y), g) / (4.0 * PI);
    }
  }
  auto mg_sig = [&](int32_t m, int g) {
    return (m >= 0 && m < bmg.n_mat) ? bmg.st[static_cast<size_t>(m) * GM + g] : 0.0;
  };
  CharacteristicTracer tracer(field);
  SegmentList seg;
  vector<double> psi(NL);
  const Position lo = field.box_lower_left(), hi = field.box_upper_right();
  const auto& cen = band_moment_centroids();
  const bool moments = static_cast<int64_t>(cen.size()) == 3 * R;
  auto& mom = band_moments();
  if (moments) {
    mom.first.assign(static_cast<size_t>(R) * NL * 3, 0.0);
    mom.second.assign(static_cast<size_t>(R) * NL * 3, 0.0);
  }
  auto advance = [&](int64_t r, int32_t m, double l, bool tally, Position x0, Direction u0) {
    const double* sg = &sig[static_cast<size_t>(m) * NL];
    const double* qq = &q[static_cast<size_t>(r) * NL];
    double* ph = &Phi[static_cast<size_t>(r) * NL];
    double* mx = moments ? &mom.first[static_cast<size_t>(r) * NL * 3] : nullptr;
    double* mj = moments ? &mom.second[static_cast<size_t>(r) * NL * 3] : nullptr;
    const double dx[3] = {moments ? x0.x - cen[3 * r] : 0.0, moments ? x0.y - cen[3 * r + 1] : 0.0,
      moments ? x0.z - cen[3 * r + 2] : 0.0};
    const double uu[3] = {u0.x, u0.y, u0.z};
    for (int g = 0; g < GM; ++g) {
      const double sgm = mg_sig(m, g);
      const double qv = q_mg[static_cast<size_t>(r) * GM + g];
      if (!(sgm > 0.0)) {
        psi_mg[g] += qv * l;
        continue;
      }
      const double sl = sgm * l, e = std::exp(-sl), qs = qv / sgm;
      const double integral = (psi_mg[g] - qs) * (-std::expm1(-sl)) / sgm;
      psi_mg[g] = qs + (psi_mg[g] - qs) * e;
      if (tally)
        bmg.phi[static_cast<size_t>(r) * GM + g] += integral;
    }
    for (int i : active_bands) {
      // tally only the transient part (psi - q/s)(1 - e)/s: the local part
      // (q/s) l has the known expectation added in closed form below
      double sl = sg[i] * l, integral;
      double e = std::exp(-sl), qs = qq[i] / sg[i];
      double tr0 = psi[i] - qs;
      integral = tr0 * (-std::expm1(-sl)) / sg[i];
      psi[i] = qs + (psi[i] - qs) * e;
      if (tally) {
        ph[i] += band_w[i] * integral;
        if (moments) {
          // first moments of the transient part: int (x0 + t u - x_R) psi_tr dt
          // and int u psi_tr dt (the local part's expectations vanish: zero
          // spatial moment about the centroid, isotropic)
          double i1 = sl > 1e-6 ? tr0 * (1.0 - e * (1.0 + sl)) / (sg[i] * sg[i])
                                : tr0 * l * l * (0.5 - sl / 3.0);
          double w = band_w[i];
          for (int a = 0; a < 3; ++a) {
            mx[3 * i + a] += w * (dx[a] * integral + uu[a] * i1);
            mj[3 * i + a] += w * uu[a] * integral;
          }
        }
      }
    }
  };
  for (int64_t n = 0; n < n_rays; ++n) {
    uint64_t s = future_seed(static_cast<uint64_t>(n) * 7919ULL + 3, seed);
    Position x;
    for (int j = 0; j < 3; ++j)
      x[j] = lo[j] + (hi[j] - lo[j]) * prn(&s);
    tracer.begin(x, isotropic(&s));
    std::fill(psi.begin(), psi.end(), 0.0);
    std::fill(psi_mg.begin(), psi_mg.end(), 0.0);
    active_bands.clear();
    if (n_sample <= 0) {
      for (int i = 0; i < NL; ++i)
        active_bands.push_back(i);
    } else {
      std::fill(band_w.begin(), band_w.end(), 0.0);
      for (int g = 0; g < G; ++g) {
        if (offset[g + 1] == offset[g] || !(cdfk[offset[g + 1] - 1] > 0.0))
          continue;
        double shift = prn(&s);
        for (int t = 0; t < n_sample; ++t) {
          double xq = (t + shift) / n_sample * cdfk[offset[g + 1] - 1];
          int i = static_cast<int>(std::upper_bound(cdfk.begin() + offset[g], cdfk.begin() + offset[g + 1], xq) - cdfk.begin());
          i = std::min(i, offset[g + 1] - 1);
          if (band_w[i] == 0.0)
            active_bands.push_back(i);
          band_w[i] += 1.0 / (n_sample * pk[i]);
        }
      }
    }
    double done = 0.0;
    const double total = dead + active;
    while (done < total) {
      tracer.extend(64, seg);
      if (seg.size() == 0)
        break;
      for (int j = 0; j < seg.size() && done < total; ++j) {
        double l = std::min(seg.length[j], total - done);
        int32_t m = seg.material[j];
        int64_t r = seg.region[j];
        if (m == MATERIAL_VOID || r < 0) {
          done += l;
          continue;
        }
        Position x0 = seg.start[j];
        Direction u0 = seg.direction[j];
        if (done + l <= dead) {
          advance(r, m, l, false, x0, u0);
        } else if (done >= dead) {
          advance(r, m, l, true, x0, u0);
        } else {
          advance(r, m, dead - done, false, x0, u0);
          advance(r, m, done + l - dead, true, x0 + (dead - done) * u0, u0);
        }
        done += l;
      }
      if (seg.ends_in_vacuum)
        break;
    }
  }
  const double vbox = (hi.x - lo.x) * (hi.y - lo.y) * (hi.z - lo.z);
  const double scale = 4.0 * PI * vbox / (static_cast<double>(n_rays) * active);
  for (auto& v : Phi)
    v *= scale;

  for (auto& v : bmg.phi)
    v *= scale;
  for (int64_t r = 0; r < R && GM > 0; ++r) {
    int32_t m = field.region_material(r);
    if (m < 0)
      continue;
    for (int g = 0; g < GM; ++g) {
      const double sgm = mg_sig(m, g);
      if (sgm > 0.0)
        bmg.phi[static_cast<size_t>(r) * GM + g] +=
          4.0 * PI * field.volume(r) * q_mg[static_cast<size_t>(r) * GM + g] / sgm;
    }
  }
  if (moments) {
    for (auto& v : mom.first)
      v *= scale;
    for (auto& v : mom.second)
      v *= scale;
  }
  // the local part, exactly: E[sum (q/s) l over region r] = (q/s) L V_r / V_box,
  // so its contribution is 4 pi V_r q / s
  for (int64_t r = 0; r < R; ++r) {
    int32_t m = field.region_material(r);
    if (m < 0)
      continue;
    for (int i = 0; i < NL; ++i) {
      double sgi = sig[static_cast<size_t>(m) * NL + i];
      if (sgi > 0.0)
        Phi[static_cast<size_t>(r) * NL + i] +=
          (n_sample > 0 ? 1.0 : 1.0) * 4.0 * PI * field.volume(r) * q[static_cast<size_t>(r) * NL + i] / sgi;
    }
  }
}


extern double tc_time[6];
void lane_far_terms(const LaneStore& st, const LaneChunk& ch, const LaneSeg& L, double t,
  double& a1, double& a2)
{
  // psi_CE and the band flux at t from the segment's exponential forms
  const double pce = L.qce + (L.pce - L.qce) * std::exp(-L.sce * t);
  const double pbk = L.qb + (L.pb - L.qb) * std::exp(-L.sb * t);
  const double psi_b = ch.gk * pbk;
  const double E = ch.E;
  const bool hyb_on = st.hyb_d > 0.0 && L.mat >= 0 &&
                      !(L.mat == st.skip_m && E >= st.skip_lo && E < st.skip_hi);
  if (!hyb_on) {
    a1 = pce - psi_b;
    a2 = psi_b - L.ref;
    return;
  }
  if (!st.table)
    throw std::runtime_error("lane_far_terms: the hybrid lanes need the path table.");
  // the hybrid control at (x, u): as long_ray_residual's tabulated branch
  static thread_local vector<std::pair<double, const TabSeg*>> tab;
  static thread_local XsProbe probe;
  static thread_local int32_t cst_m[16];
  static thread_local int64_t cst_i[16];
  static thread_local double cst_E[16], cst_v[16];
  static thread_local int n_cst = 0;
  static thread_local unsigned cst_next = 0;
  const FrozenField& field = *loaded_field;
  const auto& lib = resolve_library(st.slot);
  const int g = ch.g, kb = ch.kb, fi = ch.fi, lane = ch.lane;
  const double gk = ch.gk;
  // band source per region for this lane's (g, kb) and amplitudes, memoized
  struct QV { double qb, qce; };
  static thread_local std::unordered_map<uint64_t, QV> qb_memo;
  static thread_local int64_t qb_epoch = -1;
  if (qb_epoch != st.epoch || qb_memo.size() > 4000000) {
    qb_memo.clear();
    qb_epoch = st.epoch;
  }
  auto qv_of = [&](int64_t r) -> QV {
    const uint64_t key = (static_cast<uint64_t>(r) << 40) ^ (static_cast<uint64_t>(g) << 32) ^
                         (static_cast<uint64_t>(kb) << 20) ^ static_cast<uint64_t>(fi);
    auto itm = qb_memo.find(key);
    if (itm != qb_memo.end())
      return itm->second;
    double q = 0.0;
    int32_t m = field.region_material(r);
    const ResolveBlock* b = m >= 0 ? lib.get(m, g) : nullptr;
    if (b) {
      for (int y = 0; y < 2; ++y) {
        auto it = lib.source.find(ResolveLibrary::source_key(r, y, g));
        if (it == lib.source.end())
          continue;
        double amp = y == 0 ? st.a_s : st.a_f;
        q += amp * field.emission(r, static_cast<Tag>(y), g) *
             std::max(0.0, it->second[kb] * std::sqrt(b->band_mass[kb])) / (4.0 * PI);
      }
    }
    QV out {q, st.hyb_t1 ? st.a_s * field.evaluate_bins(r, Tag::s, g, fi) +
                             st.a_f * field.evaluate_bins(r, Tag::f, g, fi) : 0.0};
    qb_memo.emplace(key, out);
    return out;
  };
  // band total of the window's materials for this lane, memoized
  int32_t sb_m[8];
  double sb_v[8];
  int n_sb = 0;
  auto sb_of = [&](int32_t m) {
    for (int q = 0; q < n_sb; ++q)
      if (sb_m[q] == m)
        return sb_v[q];
    double v = 0.0;
    if (const ResolveBlock* b = lib.get(m, g))
      v = b->D[kb];
    if (n_sb < 8) {
      sb_m[n_sb] = m;
      sb_v[n_sb++] = v;
    }
    return v;
  };
  auto lin = [](double sg, double qv, double pin, double tt, double ds, double dq, double dpin) {
    double e = std::exp(-sg * tt);
    if (!(sg > 0.0))
      return dpin + dq * tt - ds * (pin * tt + 0.5 * qv * tt * tt);
    double om = -std::expm1(-sg * tt);
    double dfs = -(qv / (sg * sg)) * om - tt * (pin - qv / sg) * e;
    return e * dpin + om / sg * dq + dfs * ds;
  };
  const Position x = L.p + t * L.u;
  double hyb_psi = 0.0, hyb_dp = 0.0;
  {
    auto g0 = std::chrono::steady_clock::now();
    path_table().gather(x, L.u, st.hyb_d, tab);
    tc_time[5] += std::chrono::duration<double>(std::chrono::steady_clock::now() - g0).count();
  }
  if (!tab.empty()) {
    const TabSeg& hf = *tab.back().second;
    double ph = (hf.m != MATERIAL_VOID && hf.r >= 0 && !st.phi.empty())
                  ? st.phi[static_cast<size_t>(hf.r) * st.NL + lane] / (4.0 * PI) : 0.0;
    double dph = 0.0, pcx = -1e300;
    for (size_t kk2 = tab.size(); kk2-- > 0;) {
      const double tt = tab[kk2].first;
      const TabSeg& qq = *tab[kk2].second;
      if (!(tt > 0.0) || qq.m == MATERIAL_VOID || qq.r < 0)
        continue;
      const double sb2 = sb_of(qq.m);
      const QV qv = qv_of(qq.r);
      const double qb2 = qv.qb;
      if (st.hyb_t1) {
        // the CE total at the lane's energy, memoized per (material,
        // instance) for this energy: the window crosses few of them
        double cst = -1.0;
        for (int q = 0; q < n_cst; ++q)
          if (cst_m[q] == qq.m && cst_i[q] == static_cast<int64_t>(qq.inst) && cst_E[q] == E) {
            cst = cst_v[q];
            break;
          }
        if (cst < 0.0) {
          const auto& pi_ = path_table().inst[qq.inst];
          cst = probe.total(qq.m, E, pi_.first, pi_.second);
          int q = n_cst < 16 ? n_cst++ : static_cast<int>(cst_next++ & 15u);
          cst_m[q] = qq.m;
          cst_i[q] = static_cast<int64_t>(qq.inst);
          cst_E[q] = E;
          cst_v[q] = cst;
        }
        const double qce2 = qv.qce;
        { if (hyb_ce_mode()) { if (pcx < -1e299) pcx = gk * ph; pcx = cst > 0.0 ? (qce2) / cst + (pcx - (qce2) / cst) * std::exp(-cst * tt) : pcx + (qce2) * tt; } else dph = lin(sb2, gk * qb2, gk * ph, tt, cst - sb2, qce2 - gk * qb2, dph); }
      }
      ph = sb2 > 0.0 ? qb2 / sb2 + (ph - qb2 / sb2) * std::exp(-sb2 * tt) : ph + qb2 * tt;
    }
    if (hyb_ce_mode()) dph = (pcx > -1e299 ? pcx : gk * ph) - gk * ph;
    hyb_psi = gk * ph;
    hyb_dp = st.hyb_t1 ? dph : 0.0;
  }
  a1 = pce - psi_b - hyb_dp;
  a2 = psi_b - hyb_psi;
}


vector<double>& resolve_current()
{
  static vector<double> v;
  return v;
}

bool& resolve_current_on()
{
  static bool on = false;
  return on;
}

bool& resolve_moment2_on()
{
  static bool on = false;
  return on;
}

// Tandem adjoint of resolve_sweep (patch 0098): n_adj adjoint sources
// [n_adj][R][NL] (per unit volume, angle-integrated) swept backwards along the
// same rays, in the same tally window, with the forward pass's attenuation
// factors reused; output [n_adj][R][NL] region-integrated. Each ray is
// dead + active + dead long so that the reversed traversal also enters the
// tally window after a dead length.
vector<double>& resolve_adjoint_source()
{
  static vector<double> v;
  return v;
}

vector<double>& resolve_adjoint_flux()
{
  static vector<double> v;
  return v;
}

int& resolve_adjoint_n()
{
  static int n = 0;
  return n;
}

void resolve_sweep(const FrozenField& field, int slot, int64_t n_rays, double dead,
  double active, uint64_t seed, vector<double>& Phi, vector<int>& offset)
{
  // Long random rays (uniform start in the field's box, isotropic, reflected)
  // carry the uncollided angular flux of the external source in the lanes of
  // a RESOLVE library. Within a region of material m the lanes of group g
  // are the eigenvectors of the projected total cross section of m, so each
  // attenuates on its own: psi_k <- q_k/D_k + (psi_k - q_k/D_k) exp(-D_k l).
  // Where the ray enters another material, each group's coefficients are
  // mapped by the crossing matrix (to the new material's eigenvectors of the
  // same basis). The local part of each segment integral, (q/D) l, is
  // replaced by its expectation 4 pi V_r q / D, as in band_sweep.
  const auto& lib = resolve_library(slot);
  const int G = lib.n_groups;
  const int64_t R = field.n_regions();
  offset.assign(G + 1, 0);
  for (int g = 0; g < G; ++g) {
    int L = 0;
    for (int m = 0; m < lib.n_mat; ++m)
      if (const ResolveBlock* b = lib.get(m, g))
        L = std::max(L, b->L);
    offset[g + 1] = offset[g] + L;
  }
  const int NL = offset[G];
  const auto& ext = band_external_source();
  if (static_cast<int64_t>(ext.size()) != R * NL)
    throw std::runtime_error("resolve_sweep: the external source has the wrong size.");
  vector<double> q(ext.size());
  for (size_t i = 0; i < q.size(); ++i)
    q[i] = ext[i] / (4.0 * PI);
  vector<double> sig(static_cast<size_t>(lib.n_mat) * NL, 0.0);
  for (int m = 0; m < lib.n_mat; ++m)
    for (int g = 0; g < G; ++g)
      if (const ResolveBlock* b = lib.get(m, g))
        for (int k = 0; k < b->L; ++k)
          sig[static_cast<size_t>(m) * NL + offset[g] + k] = b->D[k];
  // crossing matrices by (from, to, g), dense L_to x L_from
  std::map<int64_t, const vector<double>*> cross;
  for (const auto& kv : lib.cross)
    cross[kv.first] = &kv.second;
  Phi.assign(static_cast<size_t>(R) * NL, 0.0);
  CharacteristicTracer tracer(field);
  SegmentList seg;
  vector<double> psi(NL), tmp(NL);
  const Position lo = field.box_lower_left(), hi = field.box_upper_right();
  // optional current (resolve_current_on): the first angular moment of the
  // same track integrals, J = int psi Omega, by component [3][R][NL]; the
  // local part (q/D) l is isotropic and carries no current in expectation
  const bool want_J = resolve_current_on();
  const bool want_M = want_J && resolve_moment2_on();
  const int ncomp = want_M ? 8 : 3;
  vector<double>& Jc = resolve_current();
  if (want_J)
    Jc.assign(ncomp * static_cast<size_t>(R) * NL, 0.0);
  Direction udir {0.0, 0.0, 1.0};
  // tandem adjoint: recorded segments and their attenuation factors
  const int n_adj = resolve_adjoint_n();
  const auto& qadj_ext = resolve_adjoint_source();
  if (n_adj > 0 && static_cast<int64_t>(qadj_ext.size()) != n_adj * R * NL)
    throw std::runtime_error("resolve_sweep: the adjoint source has the wrong size.");
  vector<double> qadj(qadj_ext.size());
  for (size_t i = 0; i < qadj.size(); ++i)
    qadj[i] = qadj_ext[i] / (4.0 * PI);
  vector<double>& Padj = resolve_adjoint_flux();
  Padj.assign(static_cast<size_t>(n_adj) * R * NL, 0.0);
  struct RecSeg {
    int64_t r;
    int32_t m;
    bool tally;
  };
  vector<RecSeg> rec;
  vector<double> rec_e, rec_f;   // per recorded segment, per lane: exp(-s l), (1 - exp(-s l)) / s
  auto advance = [&](int64_t r, int32_t m, double l, bool tally) {
    const double* sg = &sig[static_cast<size_t>(m) * NL];
    const double* qq = &q[static_cast<size_t>(r) * NL];
    double* ph = &Phi[static_cast<size_t>(r) * NL];
    if (n_adj > 0) {
      rec.push_back({r, m, tally});
      rec_e.resize(rec_e.size() + NL);
      rec_f.resize(rec_f.size() + NL);
    }
    double* re = n_adj > 0 ? &rec_e[rec_e.size() - NL] : nullptr;
    double* rf = n_adj > 0 ? &rec_f[rec_f.size() - NL] : nullptr;
    for (int i = 0; i < NL; ++i) {
      if (!(sg[i] > 0.0)) {
        if (re) {
          re[i] = 1.0;
          rf[i] = 0.0;
        }
        continue;
      }
      double sl = sg[i] * l;
      double e = std::exp(-sl), qs = qq[i] / sg[i];
      double tr0 = psi[i] - qs;
      if (re) {
        re[i] = e;
        rf[i] = (-std::expm1(-sl)) / sg[i];
      }
      if (tally) {
        double t = tr0 * (-std::expm1(-sl)) / sg[i];
        ph[i] += t;
        if (want_J) {
          const size_t b = static_cast<size_t>(r) * NL + i;
          const size_t st = static_cast<size_t>(R) * NL;
          Jc[b] += t * udir.x;
          Jc[st + b] += t * udir.y;
          Jc[2 * st + b] += t * udir.z;
          if (want_M) {
            // traceless second moment (the local isotropic part has none)
            Jc[3 * st + b] += t * (udir.x * udir.x - 1.0 / 3.0);
            Jc[4 * st + b] += t * (udir.y * udir.y - 1.0 / 3.0);
            Jc[5 * st + b] += t * udir.x * udir.y;
            Jc[6 * st + b] += t * udir.x * udir.z;
            Jc[7 * st + b] += t * udir.y * udir.z;
          }
        }
      }
      psi[i] = qs + tr0 * e;
    }
  };
  auto change = [&](int32_t from, int32_t to) {
    for (int g = 0; g < G; ++g) {
      const int L = offset[g + 1] - offset[g];
      if (L == 0)
        continue;
      auto it = cross.find(ResolveLibrary::cross_key(from, to, g));
      if (it == cross.end())
        throw std::runtime_error("resolve_sweep: a crossing matrix is missing.");
      const double* C = it->second->data();
      const double* p = &psi[offset[g]];
      double* t = &tmp[offset[g]];
      for (int a = 0; a < L; ++a) {
        double s = 0.0;
        for (int b = 0; b < L; ++b)
          s += C[a * L + b] * p[b];
        t[a] = s;
      }
      std::copy(t, t + L, &psi[offset[g]]);
    }
  };
  // the reverse traversal: psi_adj along the recorded segments backwards,
  // crossing matrices of the reversed material change (the transposes)
  vector<double> pa(NL), ta(NL);
  auto change_adj = [&](int32_t from, int32_t to) {
    for (int g = 0; g < G; ++g) {
      const int L = offset[g + 1] - offset[g];
      if (L == 0)
        continue;
      auto it = cross.find(ResolveLibrary::cross_key(from, to, g));
      if (it == cross.end())
        throw std::runtime_error("resolve_sweep: a crossing matrix is missing.");
      const double* C = it->second->data();
      const double* p = &pa[offset[g]];
      double* t = &ta[offset[g]];
      for (int a = 0; a < L; ++a) {
        double s = 0.0;
        for (int b = 0; b < L; ++b)
          s += C[a * L + b] * p[b];
        t[a] = s;
      }
      std::copy(t, t + L, &pa[offset[g]]);
    }
  };
  const double end_window = dead + active;
  for (int64_t n = 0; n < n_rays; ++n) {
    uint64_t s = future_seed(static_cast<uint64_t>(n) * 7919ULL + 3, seed);
    Position x;
    for (int j = 0; j < 3; ++j)
      x[j] = lo[j] + (hi[j] - lo[j]) * prn(&s);
    tracer.begin(x, isotropic(&s));
    std::fill(psi.begin(), psi.end(), 0.0);
    rec.clear();
    rec_e.clear();
    rec_f.clear();
    int32_t cur = -1;
    double done = 0.0;
    const double total = n_adj > 0 ? 2.0 * dead + active : dead + active;
    while (done < total) {
      tracer.extend(64, seg);
      if (seg.size() == 0)
        break;
      for (int j = 0; j < seg.size() && done < total; ++j) {
        double l = std::min(seg.length[j], total - done);
        int32_t m = seg.material[j];
        int64_t r = seg.region[j];
        if (m == MATERIAL_VOID || r < 0) {
          done += l;
          continue;
        }
        if (cur >= 0 && m != cur)
          change(cur, m);
        cur = m;
        udir = seg.direction[j];
        // pieces of the segment before, inside and after the tally window
        double a0 = done, a1 = done + l;
        double c1 = std::min(a1, dead), c2 = std::min(a1, end_window);
        if (c1 > a0)
          advance(r, m, c1 - a0, false);
        if (c2 > std::max(a0, dead))
          advance(r, m, c2 - std::max(a0, dead), true);
        if (a1 > std::max(a0, end_window))
          advance(r, m, a1 - std::max(a0, end_window), false);
        done += l;
      }
      if (seg.ends_in_vacuum)
        break;
    }
    // tandem adjoint along the same segments, reversed
    for (int a = 0; a < n_adj; ++a) {
      std::fill(pa.begin(), pa.end(), 0.0);
      const double* qa0 = &qadj[static_cast<size_t>(a) * R * NL];
      double* Pa0 = &Padj[static_cast<size_t>(a) * R * NL];
      int32_t cur_a = -1;
      for (int64_t si = static_cast<int64_t>(rec.size()) - 1; si >= 0; --si) {
        const RecSeg& rs = rec[si];
        if (cur_a >= 0 && rs.m != cur_a)
          change_adj(cur_a, rs.m);
        cur_a = rs.m;
        const double* re = &rec_e[static_cast<size_t>(si) * NL];
        const double* rf = &rec_f[static_cast<size_t>(si) * NL];
        const double* sg = &sig[static_cast<size_t>(rs.m) * NL];
        const double* qq = qa0 + static_cast<size_t>(rs.r) * NL;
        double* ph = Pa0 + static_cast<size_t>(rs.r) * NL;
        for (int i = 0; i < NL; ++i) {
          if (!(sg[i] > 0.0))
            continue;
          double qs = qq[i] / sg[i];
          double tr0 = pa[i] - qs;
          if (rs.tally)
            ph[i] += tr0 * rf[i];
          pa[i] = qs + tr0 * re[i];
        }
      }
    }
  }
  const double vbox = (hi.x - lo.x) * (hi.y - lo.y) * (hi.z - lo.z);
  const double scale = 4.0 * PI * vbox / (static_cast<double>(n_rays) * active);
  for (auto& v : Phi)
    v *= scale;
  for (auto& v : Padj)
    v *= scale;
  for (int a = 0; a < n_adj; ++a)
    for (int64_t r = 0; r < R; ++r) {
      int32_t m = field.region_material(r);
      if (m < 0)
        continue;
      for (int i = 0; i < NL; ++i) {
        double sgi = sig[static_cast<size_t>(m) * NL + i];
        if (sgi > 0.0)
          Padj[(static_cast<size_t>(a) * R + r) * NL + i] +=
            4.0 * PI * field.volume(r) * qadj[(static_cast<size_t>(a) * R + r) * NL + i] / sgi;
      }
    }
  if (want_J)
    for (auto& v : Jc)
      v *= scale;
  for (int64_t r = 0; r < R; ++r) {
    int32_t m = field.region_material(r);
    if (m < 0)
      continue;
    for (int i = 0; i < NL; ++i) {
      double sgi = sig[static_cast<size_t>(m) * NL + i];
      if (sgi > 0.0)
        Phi[static_cast<size_t>(r) * NL + i] +=
          4.0 * PI * field.volume(r) * q[static_cast<size_t>(r) * NL + i] / sgi;
    }
  }
}


namespace {
//! The reflected straight path from p along u up to length L, by OpenMC
//! cell (material, temperature, density: all the point kernel's depths
//! need), written into path.seg; regions are not resolved (-1).
void cell_path(ForwardPath& path, Particle& g, Position p, Direction u, double L)
{
  path.seg.clear();
  path.ended = true;
  g.r() = p;
  g.u() = u;
  g.r_last() = p;
  g.u_last() = u;
  g.wgt() = 1.0;
  g.surface() = SURFACE_NONE;
  g.n_coord() = 1;
  if (!exhaustive_find_cell(g))
    return;
  double s = 0.0;
  for (int c = 0; c < 100000 && s < L; ++c) {
    const Cell& cell = *model::cells[g.lowest_coord().cell()];
    int32_t inst = g.cell_instance();
    int32_t m = cell.material(inst);
    g.boundary() = distance_to_boundary(g);
    double len = std::min(g.boundary().distance(), L - s);
    path.seg.push_back({len, m, -1, cell.sqrtkT(inst), cell.density_mult(inst), g.r(), g.u()});
    s += len;
    if (s >= L)
      break;
    for (int lev = 0; lev < g.n_coord(); ++lev)
      g.coord(lev).r() += len * g.coord(lev).u();
    g.event_cross_surface();
    if (!g.alive())
      break;
  }
}
} // namespace

double pck_prof[6] = {0, 0, 0, 0, 0, 0};

void point_ray_density(const FrozenField& field, const MGTables& mg, const PointRay& pr,
  Position x, double Eo, Direction uo, double d_max, double& T, double& Q)
{
  T = Q = 0.0;
  const auto& ctx = pck_context();
  if (!ctx.ok)
    throw std::runtime_error("point_ray_density needs a forward_points(tag s, part 8) call first.");
  static thread_local XsProbe probe;
  static thread_local TotalCache cache;
  static thread_local std::unique_ptr<ForwardPath> pathp;
  if (!pathp)
    pathp = std::make_unique<ForwardPath>(field);
  ForwardPath& path = *pathp;
  const int G = field.n_groups();
  const int g = pr.g;
  const int y = pr.y;
  const int64_t r0 = pr.r0;
  const auto src_shape = y == 0 ? FrozenField::Shape::s : FrozenField::Shape::f;
  const auto out_shape = FrozenField::Shape::s;
  constexpr double lambda_p = 0.45;
  const double lambda = ctx.lambda;
  const ResolveLibrary& plib = resolve_library(1);
  // the source's band masses (proposal band component)
  const vector<double>* src_p = nullptr;
  const ResolveBlock* b_p = nullptr;
  {
    const int64_t key = ResolveLibrary::source_key(r0, y, g);
    auto it = plib.source.find(key);
    b_p = plib.get(field.region_material(r0), g);
    if (it != plib.source.end() && b_p && !b_p->band_mass.empty())
      src_p = &it->second;
  }
  auto a_band = [&](int kb) {
    return src_p ? std::max(0.0, (*src_p)[kb] * std::sqrt(b_p->band_mass[kb])) : 0.0;
  };
  auto band_sigma = [&](int32_t m, int kb) {
    const ResolveBlock* bb = plib.get(m, g);
    return bb ? bb->D[kb] : 0.0;
  };
  const Position lo = field.box_lower_left(), hi = field.box_upper_right();
  const double L[3] = {hi.x - lo.x, hi.y - lo.y, hi.z - lo.z};
  const double c[3] = {x.x, x.y, x.z};
  const double a0[3] = {pr.x0.x, pr.x0.y, pr.x0.z};
  const double lw[3] = {lo.x, lo.y, lo.z};
  vector<double> img[3];
  for (int ax = 0; ax < 3; ++ax) {
    int n_max = static_cast<int>(std::ceil(d_max / (2.0 * L[ax]))) + 1;
    for (int n = -n_max; n <= n_max; ++n)
      for (int odd = 0; odd < 2; ++odd) {
        double v = (odd ? 2.0 * lw[ax] - c[ax] : c[ax]) + 2.0 * n * L[ax];
        if (std::abs(v - a0[ax]) < d_max)
          img[ax].push_back(v);
      }
  }
  vector<double> mgrow(G);
  // the band partner's source (library slot 0): per ray record, not per image
  const auto& lib0 = resolve_library(0);
  const vector<double>* zeta = nullptr;
  {
    auto it = lib0.source.find(ResolveLibrary::source_key(r0, y, g));
    const ResolveBlock* bs = lib0.get(field.region_material(r0), g);
    if (it != lib0.source.end() && bs && bs->U.empty() && !bs->band.empty())
      zeta = &it->second;
  }
  // the collision's region: that of x itself (every image folds onto x)
  static thread_local std::unique_ptr<Particle> gp;
  if (!gp)
    gp = std::make_unique<Particle>();
  int64_t region_x = -1;
  {
    GeometryState q;
    q.init_from_r_u(x, {0.0, 0.0, 1.0});
    if (exhaustive_find_cell(q))
      region_x = field.locate(q);
  }
  const double L_EPS = 1e-9;
  for (double ix : img[0])
    for (double iy : img[1])
      for (double iz : img[2]) {
        Position xi {ix, iy, iz};
        Position v = xi - pr.x0;
        double dist = v.norm();
        if (!(dist < d_max) || !(dist > 0.0))
          continue;
        Direction u0 = v / dist;
        auto tp0 = std::chrono::steady_clock::now();
        pck_prof[0] += 1;
        cell_path(path, *gp, pr.x0, u0, dist * (1.0 + L_EPS) + L_EPS);
        // the segment holding the site at distance dist
        double before = 0.0;
        size_t jc = 0;
        bool hit = false;
        for (size_t j = 0; path.ensure(j); ++j) {
          if (before + path.seg[j].length >= dist) {
            jc = j;
            hit = true;
            break;
          }
          before += path.seg[j].length;
        }
        if (!hit)
          continue;
        auto tp1 = std::chrono::steady_clock::now();
        pck_prof[1] += std::chrono::duration<double>(tp1 - tp0).count();
        pck_prof[2] += jc + 1;
        pck_prof[3] += path.seg.size();
        PathSeg qc = path.seg[jc];
        qc.region = region_x;
        const int32_t mc = qc.material;
        if (mc == MATERIAL_VOID)
          continue;
        const Material& mat = *model::materials[mc];
        double tau_mg = 0.0;
        for (size_t j = 0; j <= jc; ++j) {
          const auto& q = path.seg[j];
          double l = (j == jc) ? dist - before : q.length;
          if (q.material != MATERIAL_VOID)
            tau_mg += mg.sigma_t(q.material, q.sqrtkT, g) * l;
        }
        const double st_mg = mg.sigma_t(mc, qc.sqrtkT, g);
        double mg_out = 0.0;
        for (int h = 0; h < G; ++h) {
          mgrow[h] = mg.nu_sigma_s(mc, qc.sqrtkT, g, h);
          mg_out += mgrow[h];
        }
        // the band partner (library slot 0)
        const ResolveBlock* rb = zeta ? lib0.get(mc, g) : nullptr;
        auto partner_flux = [&](double E) {
          if (!rb)
            return 0.0;
          int jb = static_cast<int>(std::upper_bound(rb->edges.begin(), rb->edges.end(), E) - rb->edges.begin()) - 1;
          if (jb < 0 || jb >= rb->n)
            return 0.0;
          int kb = rb->band[jb];
          double tk = 0.0;
          for (size_t j2 = 0; j2 <= jc; ++j2) {
            const auto& q = path.seg[j2];
            if (q.material == MATERIAL_VOID)
              continue;
            const ResolveBlock* bq = lib0.get(q.material, g);
            double l = (j2 == jc) ? dist - before : q.length;
            tk += (bq ? bq->D[kb] : 0.0) * l;
          }
          return (*zeta)[kb] / std::sqrt(rb->band_mass[kb]) * std::exp(-tk) / E;
        };
        double ce = 0.0, qce = 0.0, rs = 0.0, q_band = 0.0;
        double mu = std::clamp(qc.dir.dot(uo), -1.0, 1.0);
        // the elastic image of every nuclide (kT depends only on the
        // material's temperature index, set by one lookup at Eo), and the
        // cross sections at each image energy, evaluated once and shared by
        // the CE and the band parts
        const size_t NN = mat.nuclide_.size();
        static thread_local vector<ElasticImage> imgs;
        static thread_local vector<double> st_v, sel_v, el_v;
        static thread_local vector<char> have;
        imgs.resize(NN);
        st_v.resize(NN);
        sel_v.resize(NN);
        el_v.resize(NN);
        have.assign(NN, 0);
        probe.total(mc, Eo, qc.sqrtkT, qc.dm);
        for (size_t j = 0; j < NN; ++j) {
          int nuc = mat.nuclide_[j];
          imgs[j] = elastic_stationary(nuc, ChannelRegistry::elastic_kT(nuc, probe), Eo, mu);
        }
        auto xs_at = [&](size_t j) {
          if (!have[j]) {
            st_v[j] = probe.total(mc, imgs[j].E_in, qc.sqrtkT, qc.dm);
            sel_v[j] = mat.atom_density(j, qc.dm) * probe.micro_elastic(mat.nuclide_[j]);
            el_v[j] = elastic_macro(probe, mat, qc.dm);
            have[j] = 1;
          }
        };
        for (size_t j = 0; j < NN; ++j) {
          const auto& image = imgs[j];
          if (!(image.density > 0.0) || field.group(image.E_in) != g)
            continue;
          double hsrc = field.shape(src_shape, r0, image.E_in);
          if (!(hsrc > 0.0)) {
            if (rb) {
              xs_at(j);
              rs += partner_flux(image.E_in) * sel_v[j] * image.density / (2.0 * PI);
            }
            continue;
          }
          double tau_i = ce_depth(path, dist, image.E_in, probe, cache);
          xs_at(j);
          double st_c = st_v[j];
          double sel = sel_v[j];
          double el_tot = el_v[j];
          double term = hsrc * std::exp(-tau_i) * sel * image.density / (2.0 * PI);
          ce += term;
          if (el_tot > 0.0)
            qce += term * st_c / el_tot;
          double kin = sel * image.density / (2.0 * PI);
          if (rb)
            rs += partner_flux(image.E_in) * kin;
        }
        if (src_p) {
          const ResolveBlock* bb = plib.get(mc, g);
          for (size_t j = 0; bb && j < mat.nuclide_.size(); ++j) {
            const auto& image = imgs[j];
            if (!(image.density > 0.0) || field.group(image.E_in) != g)
              continue;
            int jb = static_cast<int>(std::upper_bound(bb->edges.begin(), bb->edges.end(), image.E_in) - bb->edges.begin()) - 1;
            if (jb < 0 || jb >= bb->n)
              continue;
            int kb = bb->band[jb];
            if (!(a_band(kb) > 0.0))
              continue;
            double tk = 0.0;
            for (size_t j2 = 0; j2 <= jc; ++j2) {
              const auto& q = path.seg[j2];
              if (q.material == MATERIAL_VOID)
                continue;
              double l = (j2 == jc) ? dist - before : q.length;
              tk += band_sigma(q.material, kb) * l;
            }
            xs_at(j);
            double sel = sel_v[j];
            double el_tot = el_v[j];
            const auto& cdf = bb->band_cdf[kb];
            int pos = static_cast<int>(std::lower_bound(bb->band_bins[kb].begin(),
                        bb->band_bins[kb].end(), jb) - bb->band_bins[kb].begin());
            double wj = cdf[pos] - (pos > 0 ? cdf[pos - 1] : 0.0);
            double dj = std::log(bb->edges[jb + 1] / bb->edges[jb]);
            double pE = wj / (cdf.back() * dj * image.E_in);
            if (el_tot > 0.0)
              q_band += a_band(kb) * bb->D[kb] * std::exp(-tk) * pE *
                        sel / el_tot * image.density / (2.0 * PI);
          }
        }
        int go = field.group(Eo);
        double qlow = 0.0;
        if (go >= 0) {
          double hout = field.shape(out_shape, qc.region, Eo);
          double law = mg.nu_sigma_s(mc, qc.sqrtkT, g, go) * hout / (4.0 * PI);
          double tm = std::exp(-tau_mg);
          if (mg_out > 0.0)
            qlow = tm * st_mg * law / mg_out;
        }
        pck_prof[4] += std::chrono::duration<double>(std::chrono::steady_clock::now() - tp1).count();
        double proposal = lambda * qce + lambda_p * q_band + (1.0 - lambda - lambda_p) * qlow;
        const double jac = 1.0 / (4.0 * PI * dist * dist);
        T += (ce - rs) * jac;
        Q += proposal * jac;
      }
}


//==============================================================================
// Long-ray forward residual: terms T1 and T2
//==============================================================================

void collide_states(int64_t n, const double* x, const double* E, const double* u,
  const int* tag, double k, uint64_t seed, double* production, double* E_out,
  double* u_out)
{
  static ChannelRegistry reg_all(true);
  static thread_local XsProbe probe;
  KernelScratch tr;
  for (int64_t i = 0; i < n; ++i) {
    production[i] = 0.0;
    E_out[i] = 0.0;
    u_out[3 * i] = u_out[3 * i + 1] = u_out[3 * i + 2] = 0.0;
    Particle& g = tr.scratch();
    g.r() = {x[3 * i], x[3 * i + 1], x[3 * i + 2]};
    g.u() = {u[3 * i], u[3 * i + 1], u[3 * i + 2]};
    g.r_last() = g.r();
    g.u_last() = g.u();
    g.n_coord() = 1;
    if (!exhaustive_find_cell(g))
      continue;
    const Cell& cell = *model::cells[g.lowest_coord().cell()];
    int32_t inst = g.cell_instance();
    int32_t m = cell.material(inst);
    if (m == MATERIAL_VOID)
      continue;
    probe.total(m, E[i], cell.sqrtkT(inst), cell.density_mult(inst));
    Tag t = static_cast<Tag>(tag[i]);
    double S = reg_all.production(t, Route::sampler, probe);
    if (tag[i] == 1)
      S /= k;
    if (!(S > 0.0))
      continue;
    uint64_t s = future_seed(static_cast<uint64_t>(i) * 7919ULL + 5, seed);
    auto smp = sample_sampler_route(reg_all, t, g.u(), probe, &s);
    if (!(smp.production > 0.0))
      continue;
    production[i] = S;
    E_out[i] = smp.E;
    u_out[3 * i] = smp.u.x;
    u_out[3 * i + 1] = smp.u.y;
    u_out[3 * i + 2] = smp.u.z;
  }
}

// Paired-orientation diagnostic: per material, the integrals over the scored
// chord of S |psi(+u) - ref| + S |psi(-u) - ref| (separate) and
// S |psi(+u) + psi(-u) - 2 ref| (paired, equal-kernel limit), for the
// scattering and fission productions S of a representative band energy.
static bool pair_diag_on = false;
static vector<double> pair_diag_acc;
void band_pair_diag(bool on) { pair_diag_on = on; pair_diag_acc.clear(); }
const vector<double>& band_pair_result() { return pair_diag_acc; }

void band_ray_t2(const FrozenField& field, const BandT2Options& o, LongRayPoints& out,
  vector<double>& Phi, double& dead_out)
{
  out.clear();
  static ChannelRegistry reg_all(true);
  static thread_local XsProbe probe;
  const auto& lib = resolve_library(o.slot);
  const int G = lib.n_groups;
  const int64_t R = field.n_regions();
  vector<int> offset(G + 1, 0);
  for (int g = 0; g < G; ++g) {
    int L = 0;
    for (int m = 0; m < lib.n_mat; ++m)
      if (const ResolveBlock* b = lib.get(m, g))
        L = std::max(L, b->L);
    offset[g + 1] = offset[g] + L;
  }
  const int NL = offset[G];
  // band sources (amplitudes a) and cross sections, as band_sweep
  vector<double> q(static_cast<size_t>(R) * NL, 0.0);
  for (int64_t r = 0; r < R; ++r) {
    int32_t m = field.region_material(r);
    if (m < 0)
      continue;
    for (int g = 0; g < G; ++g) {
      const ResolveBlock* b = lib.get(m, g);
      if (!b)
        continue;
      for (int y = 0; y < 2; ++y) {
        auto it = lib.source.find(ResolveLibrary::source_key(r, y, g));
        if (it == lib.source.end())
          continue;
        double amp = y == 0 ? o.a_s : o.a_f;
        double Q = amp * field.emission(r, static_cast<Tag>(y), g);
        for (int k = 0; k < b->L; ++k)
          q[static_cast<size_t>(r) * NL + offset[g] + k] +=
            Q * std::max(0.0, it->second[k] * std::sqrt(b->band_mass[k])) / (4.0 * PI);
      }
    }
  }
  vector<double> sig(static_cast<size_t>(lib.n_mat) * NL, 0.0);
  double smin = INFTY;
  for (int m = 0; m < lib.n_mat; ++m)
    for (int g = 0; g < G; ++g)
      if (const ResolveBlock* b = lib.get(m, g))
        for (int k = 0; k < b->L; ++k) {
          sig[static_cast<size_t>(m) * NL + offset[g] + k] = b->D[k];
          if (b->D[k] > 0.0)
            smin = std::min(smin, b->D[k]);
        }
  const double dead = std::min(o.dead_max, o.tau_dead / smin);
  dead_out = dead;
  // lane -> group, band; the band's union-grid bins with lethargy widths
  vector<int> lane_g(NL, 0), lane_k(NL, 0);
  for (int g = 0; g < G; ++g)
    for (int i = offset[g]; i < offset[g + 1]; ++i) {
      lane_g[i] = g;
      lane_k[i] = i - offset[g];
    }
  vector<vector<double>> b_lo(NL), b_du(NL), b_cdf(NL);
  for (int g = 0; g < G; ++g) {
    const ResolveBlock* bb = nullptr;
    for (int m = 0; m < lib.n_mat && !bb; ++m)
      bb = lib.get(m, g);
    if (!bb || bb->band.empty())
      continue;
    for (int j = 0; j < bb->n; ++j) {
      int i = offset[g] + bb->band[j];
      double u0 = std::log(bb->edges[j]), du = std::log(bb->edges[j + 1]) - u0;
      b_lo[i].push_back(u0);
      b_du[i].push_back(du);
      b_cdf[i].push_back((b_cdf[i].empty() ? 0.0 : b_cdf[i].back()) + du);
    }
  }
  // band draw probabilities per group (n_sample > 0): source mass / sigma
  vector<double> pk(NL, 0.0), cdfk(NL, 0.0), band_w(NL, 1.0);
  if (o.n_sample > 0) {
    for (int64_t r = 0; r < R; ++r) {
      int32_t m = field.region_material(r);
      if (m < 0)
        continue;
      for (int i = 0; i < NL; ++i) {
        double sgi = sig[static_cast<size_t>(m) * NL + i];
        if (sgi > 0.0)
          pk[i] += q[static_cast<size_t>(r) * NL + i] * field.volume(r) / sgi;
      }
    }
    for (int g = 0; g < G; ++g) {
      double tot = 0.0;
      for (int i = offset[g]; i < offset[g + 1]; ++i)
        tot += pk[i];
      double acc = 0.0;
      for (int i = offset[g]; i < offset[g + 1]; ++i) {
        pk[i] = tot > 0.0 ? pk[i] / tot : 0.0;
        acc += pk[i];
        cdfk[i] = acc;
      }
    }
  }
  Phi.assign(static_cast<size_t>(R) * NL, 0.0);
  const Position lo = field.box_lower_left(), hi = field.box_upper_right();
  const double vbox = (hi.x - lo.x) * (hi.y - lo.y) * (hi.z - lo.z);
  const double Cray = 4.0 * PI * vbox / (o.active * static_cast<double>(o.n_rays));
  CharacteristicTracer tracer(field);
  SegmentList chunk;
  struct Seg {
    double l;
    int32_t m;
    int64_t r;
    double sqrtkT, dm;
    Position start;
    Direction dir;
    bool scored;
  };
  vector<Seg> segs;
  vector<double> psi(NL), Mseg;
  vector<int> active_bands;
  vector<double> mk;
  for (int64_t n = 0; n < o.n_rays; ++n) {
    uint64_t s = future_seed(static_cast<uint64_t>(n) * 7919ULL + 29, o.seed);
    Position x;
    for (int j = 0; j < 3; ++j)
      x[j] = lo[j] + (hi[j] - lo[j]) * prn(&s);
    Direction u = isotropic(&s);
    // bands of this ray
    active_bands.clear();
    if (o.n_sample <= 0) {
      for (int i = 0; i < NL; ++i)
        active_bands.push_back(i);
    } else {
      std::fill(band_w.begin(), band_w.end(), 0.0);
      for (int g = 0; g < G; ++g) {
        if (offset[g + 1] == offset[g] || !(cdfk[offset[g + 1] - 1] > 0.0))
          continue;
        double shift = prn(&s);
        for (int t = 0; t < o.n_sample; ++t) {
          double xq = (t + shift) / o.n_sample * cdfk[offset[g + 1] - 1];
          int i = static_cast<int>(std::upper_bound(cdfk.begin() + offset[g], cdfk.begin() + offset[g + 1], xq) - cdfk.begin());
          i = std::min(i, offset[g + 1] - 1);
          if (band_w[i] == 0.0)
            active_bands.push_back(i);
          band_w[i] += 1.0 / (o.n_sample * pk[i]);
        }
      }
    }
    // trace, split at the dead length
    segs.clear();
    tracer.begin(x, u);
    double done = 0.0;
    const double b1 = dead, b2 = dead + o.active;
    const double total = pair_diag_on ? 2.0 * dead + o.active : dead + o.active;
    while (done < total) {
      tracer.extend(64, chunk);
      if (chunk.size() == 0)
        break;
      for (int j = 0; j < chunk.size() && done < total; ++j) {
        double l = std::min(chunk.length[j], total - done);
        Seg sg {l, chunk.material[j], chunk.region[j], chunk.sqrtkT[j], chunk.density_mult[j],
          chunk.start[j], chunk.direction[j], false};
        // split at the boundaries of the scored part [b1, b2)
        double c0 = done, c1 = done + l;
        double cuts[4] = {c0, std::clamp(b1, c0, c1), std::clamp(b2, c0, c1), c1};
        for (int q2 = 0; q2 < 3; ++q2) {
          double pl = cuts[q2 + 1] - cuts[q2];
          if (!(pl > 0.0))
            continue;
          Seg a = sg;
          a.start = sg.start + (cuts[q2] - c0) * sg.dir;
          a.l = pl;
          double mid = 0.5 * (cuts[q2] + cuts[q2 + 1]);
          a.scored = mid >= b1 && mid < b2;
          segs.push_back(a);
        }
        done += l;
      }
      if (chunk.ends_in_vacuum)
        break;
    }
    const size_t NS = segs.size();
    // pass 1: transport, tallies, segment masses
    std::fill(psi.begin(), psi.end(), 0.0);
    Mseg.assign(NS, 0.0);
    auto bound = [&](double sg_, double qs, double pin, double ref, double l) {
      double e = sg_ > 0.0 ? -std::expm1(-sg_ * l) / sg_ : l;
      return std::abs(qs - ref) * l + std::abs(pin - qs) * e;
    };
    for (size_t j = 0; j < NS; ++j) {
      const Seg& g_ = segs[j];
      if (g_.m == MATERIAL_VOID || g_.r < 0)
        continue;
      const double* sgv = &sig[static_cast<size_t>(g_.m) * NL];
      const double* qq = &q[static_cast<size_t>(g_.r) * NL];
      double* ph = &Phi[static_cast<size_t>(g_.r) * NL];
      double M = 0.0;
      for (int i : active_bands) {
        double sgi = sgv[i];
        if (!(sgi > 0.0))
          continue;
        double qs = qq[i] / sgi;
        double e1 = -std::expm1(-sgi * g_.l);
        if (g_.scored) {
          ph[i] += band_w[i] * (psi[i] - qs) * e1 / sgi;
          double ref = o.phi_cv ? o.phi_cv[static_cast<size_t>(g_.r) * NL + i] / (4.0 * PI) : 0.0;
          M += band_w[i] * sgi * bound(sgi, qs, psi[i], ref, g_.l);
        }
        psi[i] = qs + (psi[i] - qs) * (1.0 - e1);
      }
      Mseg[j] = M;
    }
    if (pair_diag_on) {
      if (pair_diag_acc.empty())
        pair_diag_acc.assign(4 * static_cast<size_t>(lib.n_mat), 0.0);
      // forward fluxes at segment starts, then a reverse sweep
      vector<double> pf0(NS * active_bands.size(), 0.0);
      vector<double> pw(NL, 0.0);
      for (size_t j = 0; j < NS; ++j) {
        const Seg& g_ = segs[j];
        if (g_.m == MATERIAL_VOID || g_.r < 0)
          continue;
        const double* sgv = &sig[static_cast<size_t>(g_.m) * NL];
        const double* qq = &q[static_cast<size_t>(g_.r) * NL];
        for (size_t a = 0; a < active_bands.size(); ++a) {
          int i = active_bands[a];
          pf0[j * active_bands.size() + a] = pw[i];
          if (sgv[i] > 0.0)
            pw[i] = qq[i] / sgv[i] + (pw[i] - qq[i] / sgv[i]) * std::exp(-sgv[i] * g_.l);
        }
      }
      std::fill(pw.begin(), pw.end(), 0.0);
      static std::unordered_map<int64_t, std::pair<double, double>> Smap;
      const int NQ = 32;
      for (size_t jj = NS; jj-- > 0;) {
        const Seg& g_ = segs[jj];
        if (g_.m == MATERIAL_VOID || g_.r < 0)
          continue;
        const double* sgv = &sig[static_cast<size_t>(g_.m) * NL];
        const double* qq = &q[static_cast<size_t>(g_.r) * NL];
        for (size_t a = 0; a < active_bands.size(); ++a) {
          int i = active_bands[a];
          double sgi = sgv[i];
          if (!(sgi > 0.0))
            continue;
          double qs = qq[i] / sgi;
          if (g_.scored && !b_cdf[i].empty()) {
            int64_t key = static_cast<int64_t>(g_.m) * NL + i;
            auto it = Smap.find(key);
            if (it == Smap.end()) {
              const auto& cd = b_cdf[i];
              size_t bi = std::min(static_cast<size_t>(std::upper_bound(cd.begin(), cd.end(), 0.5 * cd.back()) - cd.begin()), cd.size() - 1);
              double E = std::exp(b_lo[i][bi] + 0.5 * b_du[i][bi]);
              probe.total(g_.m, E, g_.sqrtkT, g_.dm);
              double ss = reg_all.production(Tag::s, Route::sampler, probe);
              double sf = reg_all.production(Tag::f, Route::sampler, probe) / o.k;
              it = Smap.emplace(key, std::make_pair(ss, sf)).first;
            }
            double ref = o.phi_cv ? o.phi_cv[static_cast<size_t>(g_.r) * NL + i] / (4.0 * PI) : 0.0;
            double P = pf0[jj * active_bands.size() + a], Mv = pw[i];
            double sep = 0.0, par = 0.0, h = g_.l / NQ;
            for (int t2 = 0; t2 < NQ; ++t2) {
              double t = (t2 + 0.5) * h;
              double fp = qs + (P - qs) * std::exp(-sgi * t) - ref;
              double fm = qs + (Mv - qs) * std::exp(-sgi * (g_.l - t)) - ref;
              sep += (std::abs(fp) + std::abs(fm)) * h;
              par += std::abs(fp + fm) * h;
            }
            double* acc = &pair_diag_acc[4 * static_cast<size_t>(g_.m)];
            acc[0] += band_w[i] * it->second.first * sep;
            acc[1] += band_w[i] * it->second.first * par;
            acc[2] += band_w[i] * it->second.second * sep;
            acc[3] += band_w[i] * it->second.second * par;
          }
          pw[i] = qs + (pw[i] - qs) * std::exp(-sgi * g_.l);
        }
      }
      continue;
    }
    double Mtot = 0.0;
    for (double v : Mseg)
      Mtot += v;
    if (!(Mtot > 0.0) || o.n_sites <= 0)
      continue;
    // sites: stratified over the segments' masses
    vector<std::pair<size_t, double>> picks;
    {
      double shift = prn(&s);
      double acc = 0.0;
      size_t j = 0;
      for (int t = 0; t < o.n_sites; ++t) {
        double xq = (t + shift) / o.n_sites * Mtot;
        while (j < NS && acc + Mseg[j] <= xq) {
          acc += Mseg[j];
          ++j;
        }
        if (j >= NS)
          break;
        picks.push_back({j, 0.0});
      }
    }
    // pass 2: transport again; at the picked segments choose band, position, energy
    std::fill(psi.begin(), psi.end(), 0.0);
    size_t ip = 0;
    for (size_t j = 0; j < NS && ip < picks.size(); ++j) {
      const Seg& g_ = segs[j];
      if (g_.m == MATERIAL_VOID || g_.r < 0)
        continue;
      const double* sgv = &sig[static_cast<size_t>(g_.m) * NL];
      const double* qq = &q[static_cast<size_t>(g_.r) * NL];
      if (picks[ip].first == j) {
        // per-band masses in this segment
        mk.assign(active_bands.size(), 0.0);
        double acc = 0.0;
        for (size_t a = 0; a < active_bands.size(); ++a) {
          int i = active_bands[a];
          double sgi = sgv[i];
          if (sgi > 0.0) {
            double ref = o.phi_cv ? o.phi_cv[static_cast<size_t>(g_.r) * NL + i] / (4.0 * PI) : 0.0;
            acc += band_w[i] * sgi * bound(sgi, qq[i] / sgi, psi[i], ref, g_.l);
          }
          mk[a] = acc;
        }
        while (ip < picks.size() && picks[ip].first == j) {
          ++ip;
          if (!(acc > 0.0))
            continue;
          double xq = prn(&s) * acc;
          size_t a = std::upper_bound(mk.begin(), mk.end(), xq) - mk.begin();
          a = std::min(a, active_bands.size() - 1);
          int i = active_bands[a];
          double sgi = sgv[i];
          double qs = qq[i] / sgi;
          double ref = o.phi_cv ? o.phi_cv[static_cast<size_t>(g_.r) * NL + i] / (4.0 * PI) : 0.0;
          double A1 = std::abs(qs - ref) * g_.l;
          double e1 = -std::expm1(-sgi * g_.l);
          double A2 = std::abs(psi[i] - qs) * e1 / sgi;
          if (!(A1 + A2 > 0.0))
            continue;
          // position: uniform part and exponential part of the bound
          double t;
          if (prn(&s) * (A1 + A2) < A1) {
            t = prn(&s) * g_.l;
          } else {
            t = -std::log1p(-prn(&s) * e1) / sgi;
            t = std::min(t, g_.l);
          }
          double pt_num = std::abs(qs - ref) + std::abs(psi[i] - qs) * std::exp(-sgi * t);
          // density per unit length of (band i, position t), over all sites
          double dens = o.n_sites * band_w[i] * sgi * pt_num / Mtot;
          double psi_t = qs + (psi[i] - qs) * std::exp(-sgi * t);
          double diff = band_w[i] * (psi_t - ref);
          if (diff == 0.0 || !(dens > 0.0))
            continue;
          // incident energy in the band, flat in lethargy
          const auto& cd = b_cdf[i];
          if (cd.empty())
            continue;
          double xu = prn(&s) * cd.back();
          size_t bi = std::upper_bound(cd.begin(), cd.end(), xu) - cd.begin();
          bi = std::min(bi, cd.size() - 1);
          double E = std::exp(b_lo[i][bi] + prn(&s) * b_du[i][bi]);
          Position xs = g_.start + t * g_.dir;
          probe.total(g_.m, E, g_.sqrtkT, g_.dm);
          double ps = reg_all.production(Tag::s, Route::sampler, probe);
          double pf = reg_all.production(Tag::f, Route::sampler, probe) / o.k;
          for (int tg = 0; tg < 2; ++tg) {
            double S = tg == 0 ? ps : pf;
            if (!(S > 0.0))
              continue;
            double w = Cray * S * diff / dens;
            probe.total(g_.m, E, g_.sqrtkT, g_.dm);
            auto smp = sample_sampler_route(reg_all, static_cast<Tag>(tg), g_.dir, probe, &s);
            if (!(smp.production > 0.0))
              continue;
            out.r.push_back(xs);
            out.u.push_back(smp.u);
            out.E.push_back(smp.E);
            out.w.push_back(w);
            out.w1.push_back(0.0);
            out.w2.push_back(w);
            out.tag.push_back(tg);
            out.term.push_back(2);
            out.ray.push_back(n);
            out.region.push_back(g_.r);
            out.nuc.push_back(smp.i_nuclide);
            out.kind.push_back(static_cast<int>(smp.kind));
            out.chunk.push_back(-1);
            out.stats[tg * 8 + 2] += w;
            out.stats[tg * 8 + 3] += std::abs(w);
          }
        }
      }
      for (int i : active_bands) {
        double sgi = sgv[i];
        if (!(sgi > 0.0))
          continue;
        double qs = qq[i] / sgi;
        psi[i] = qs + (psi[i] - qs) * std::exp(-sgi * g_.l);
      }
    }
  }
  const double scale = 4.0 * PI * vbox / (static_cast<double>(o.n_rays) * o.active);
  for (auto& v : Phi)
    v *= scale;
  for (int64_t r = 0; r < R; ++r) {
    int32_t m = field.region_material(r);
    if (m < 0)
      continue;
    for (int i = 0; i < NL; ++i) {
      double sgi = sig[static_cast<size_t>(m) * NL + i];
      if (sgi > 0.0)
        Phi[static_cast<size_t>(r) * NL + i] += 4.0 * PI * field.volume(r) * q[static_cast<size_t>(r) * NL + i] / sgi;
    }
  }
}

void long_ray_residual(const FrozenField& field, const LongRayOptions& o, LongRayPoints& out)
{
  ProfScope prof_lr(6);
  // B Q^F - Q^F = K(psi_CE - psi_b) + K(psi_b - phi/4pi) + (K - K_low) phi/4pi
  //             + K_low (phi - phi^F)/4pi,
  // with K the exact CE emission kernel, psi_CE and psi_b the CE and band
  // uncollided angular fluxes of the field's emission a_s Q_s + a_f Q_f along
  // a ray, phi a control band flux per region (phi_cv) and phi^F the field's.
  // This function samples T1 and T2. A ray starts uniformly in the field's box
  // with an isotropic direction (reflected), carries K incident energies E_k
  // drawn stratified from the proposal p_E, and integrates for each E_k the
  // CE flux and the flux of E_k's band exactly along its flat-source regions
  // (psi_out = q/s + (psi_in - q/s) e^{-s l}) from psi = 0 at its start; after
  // a dead length with optical depth >= tau_dead in both lanes, n_sites sites
  // are drawn stratified with probability per unit length proportional to
  // (Sigma_s + nu Sigma_f / k)(psi_CE + psi_b + phi/4pi). At a site, with
  // C = 4 pi V_box / (L N K p_E(E_k) n_sites p(s)), the weights of tag t are
  //   w1 = C Sigma_t (psi_CE - psi_b),   w2 = C Sigma_t (psi_b - phi g_k/4pi),
  // psi_b = psi_k g_k(E_k), g_k = 1 / (E Delta u_k) the band's flat-lethargy
  // shape, Sigma_t the tag's production (all channels; fission / k). The
  // outgoing state is drawn from OpenMC's own collision routines at E_k with
  // the ray's direction as the incident one, so both terms share the law:
  // one draw of weight w1 + w2 when their signs differ (merge = 1), two
  // independent draws otherwise.
  out.clear();
  static ChannelRegistry reg_all(true);
  const bool keep = o.chunk_len > 0.0;
  if (keep) {
    if (o.phi_grad)
      throw std::runtime_error("long_ray_residual: lanes are kept with the flat control only.");
    if (o.hyb_d > 0.0 && !path_table().on)
      throw std::runtime_error("long_ray_residual: lanes with the hybrid need the path table.");
    std::swap(lane_store(0), lane_store(1));
    lane_store(0).clear();
  }
  LaneStore& lanes = lane_store(0);
  vector<int64_t> chunk_of_seg;
  const auto& lib = resolve_library(o.slot);
  const int G = lib.n_groups;
  const int64_t R = field.n_regions();
  vector<int> offset(G + 1, 0);
  for (int g = 0; g < G; ++g) {
    int L = 0;
    for (int m = 0; m < lib.n_mat; ++m)
      if (const ResolveBlock* b = lib.get(m, g))
        L = std::max(L, b->L);
    offset[g + 1] = offset[g] + L;
  }
  const int NL = offset[G];
  if (keep) {
    { static int64_t lane_epoch = 0; lanes.epoch = ++lane_epoch; }
    lanes.a_s = o.a_s;
    lanes.a_f = o.a_f;
    lanes.slot = o.slot;
    lanes.NL = NL;
    if (o.phi_cv)
      lanes.phi.assign(o.phi_cv, o.phi_cv + static_cast<size_t>(R) * NL);
    else
      lanes.phi.clear();
    lanes.hyb_d = o.hyb_d;
    lanes.hyb_t1 = o.hyb_t1;
    lanes.table = path_table().on;
    lanes.skip_m = o.hyb_skip_m;
    lanes.skip_lo = o.hyb_skip_lo;
    lanes.skip_hi = o.hyb_skip_hi;
  }
  const Position lo = field.box_lower_left(), hi = field.box_upper_right();
  const double vbox = (hi.x - lo.x) * (hi.y - lo.y) * (hi.z - lo.z);
  const double sqrtkT0 = std::sqrt(K_BOLTZMANN * 293.6);
  static thread_local XsProbe probe;
  CharacteristicTracer tracer(field);
  SegmentList chunk;
  struct Seg {
    double l;
    int32_t m;
    int64_t r;
    double sqrtkT, dm;
    Position start;
    Direction dir;
  };
  vector<Seg> segs;
  // per-energy work
  struct XS {
    int32_t m;
    double sqrtkT, dm, st, ps, pf;
    double pk {0.0};   //!< cutoff kill (part of the loss, not of ps's draws)
    double pq {0.0};   //!< QOI response xs / k (nu-fission, or capture of one nuclide)
  };
  vector<XS> xs_cache;
  auto xs_of = [&](int32_t m, double sqrtkT, double dm, double E) -> const XS& {
    for (const auto& c : xs_cache)
      if (c.m == m && c.sqrtkT == sqrtkT && c.dm == dm)
        return c;
    XS c {m, sqrtkT, dm, 0.0, 0.0, 0.0};
    c.st = probe.total(m, E, sqrtkT, dm);
    const double pq_cap = lr_qoi_capture_nuclide() >= 0 ? qoi_capture_macro(probe, m, dm) : 0.0;
    c.ps = reg_all.production(Tag::s, Route::sampler, probe);
    c.pf = reg_all.production(Tag::f, Route::sampler, probe) / o.k;
    c.pk = cutoff_kill_xs(probe, m, dm);
    c.pq = lr_qoi_capture_nuclide() >= 0 ? pq_cap / o.k : c.pf;
    xs_cache.push_back(c);
    return xs_cache.back();
  };
  vector<double> qb_cache(R), psi_ce_in, psi_b_in, cum;
  vector<std::pair<double, const TabSeg*>> tab_h;
  vector<int> seg_of;
  const double tot_len_active = o.active;
  const double C0_all = 4.0 * PI * vbox / (tot_len_active * static_cast<double>(o.n_rays) * o.K);
  double dead_sum = 0.0;
  vector<double> seg_mg;   // per scored segment: MG track integrals [seg][tag][group]
  vector<double> seg_ql;   // per scored segment: QOI lane track integrals [seg][tag][lane]
  vector<double> ql_psi, ql_tmp;
  vector<double> gc_psi;   // geometric control lanes: one angular flux per proxy channel
  const bool gco = geom_control().on && geom_control().only;   // proxy-only sweep (geometry file)
  // Latin hypercube over the rays (lr_lhs): energy strata (kk, n) of the
  // proposal's CDF, polar and azimuthal strata of the direction, each with an
  // independent random permutation of the rays, so that every ray's
  // (direction, energies) is marginally the iid law (unbiased) while the
  // n_rays K energies and n_rays directions cover their strata once
  vector<int64_t> perm_e, perm_mu, perm_ph, perm_q;
  const bool lhs = lr_lhs() != 0 && o.n_rays > 1;
  if (lhs) {
    uint64_t sp = future_seed(0x5eed1e55ULL, o.seed);
    auto shuffle = [&](vector<int64_t>& v) {
      v.resize(o.n_rays);
      for (int64_t i = 0; i < o.n_rays; ++i)
        v[i] = i;
      for (int64_t i = o.n_rays - 1; i > 0; --i) {
        int64_t j = std::min<int64_t>(i, static_cast<int64_t>(prn(&sp) * (i + 1)));
        std::swap(v[i], v[j]);
      }
    };
    shuffle(perm_e);
    shuffle(perm_mu);
    shuffle(perm_ph);
    if (lr_lhs() & 16)
      shuffle(perm_q);
  }
  for (int64_t n = 0; n < o.n_rays; ++n) {
    uint64_t s = future_seed(static_cast<uint64_t>(n) * 7919ULL + 11, o.seed);
    Position x;
    for (int j = 0; j < 3; ++j)
      x[j] = lo[j] + (hi[j] - lo[j]) * prn(&s);
    Direction u = isotropic(&s);
    if (lr_lhs() & 4) {
      // randomized Halton (bases 2, 3, 5, 7, 11) over (x, y, z, mu, phi) with
      // one Cranley-Patterson shift per call: every ray is marginally uniform
      // in the box and isotropic, so the estimators stay exact, while the
      // n_rays starts and directions fill the five-dimensional cube evenly
      static const int base[5] = {2, 3, 5, 7, 11};
      double q[5];
      uint64_t sh = future_seed(0x4a17011ULL, o.seed);
      for (int d = 0; d < 5; ++d) {
        double f = 1.0, v = 0.0;
        for (int64_t i = n + 1; i > 0; i /= base[d]) {
          f /= base[d];
          v += f * static_cast<double>(i % base[d]);
        }
        v += prn(&sh);
        q[d] = v - std::floor(v);
      }
      for (int j = 0; j < 3; ++j)
        x[j] = lo[j] + (hi[j] - lo[j]) * q[j];
      double mu = -1.0 + 2.0 * q[3];
      double ph = 2.0 * PI * q[4];
      double st = std::sqrt(std::max(0.0, 1.0 - mu * mu));
      u = {st * std::cos(ph), st * std::sin(ph), mu};
    }
    if (lr_lhs() & 8) {
      // spherical Fibonacci directions under one uniformly random rotation per
      // call: each direction is marginally isotropic (exact estimators), and
      // the n_rays directions cover the sphere with near-uniform spacing
      static thread_local uint64_t rot_seed = 0;
      static thread_local double Rm[3][3];
      if (n == 0 || rot_seed != o.seed) {
        rot_seed = o.seed;
        uint64_t sr = future_seed(0x0f1b0ULL, o.seed);
        // uniform quaternion (Shoemake)
        double u1 = prn(&sr), u2 = prn(&sr), u3 = prn(&sr);
        double a = std::sqrt(1.0 - u1), b = std::sqrt(u1);
        double qw = a * std::sin(2.0 * PI * u2), qx = a * std::cos(2.0 * PI * u2);
        double qy = b * std::sin(2.0 * PI * u3), qz = b * std::cos(2.0 * PI * u3);
        Rm[0][0] = 1 - 2 * (qy * qy + qz * qz); Rm[0][1] = 2 * (qx * qy - qz * qw); Rm[0][2] = 2 * (qx * qz + qy * qw);
        Rm[1][0] = 2 * (qx * qy + qz * qw); Rm[1][1] = 1 - 2 * (qx * qx + qz * qz); Rm[1][2] = 2 * (qy * qz - qx * qw);
        Rm[2][0] = 2 * (qx * qz - qy * qw); Rm[2][1] = 2 * (qy * qz + qx * qw); Rm[2][2] = 1 - 2 * (qx * qx + qy * qy);
      }
      const double golden = 0.5 * (1.0 + std::sqrt(5.0));
      double mu = 1.0 - (2.0 * n + 1.0) / static_cast<double>(o.n_rays);
      double ph = 2.0 * PI * std::fmod(static_cast<double>(n) / golden, 1.0);
      double st = std::sqrt(std::max(0.0, 1.0 - mu * mu));
      double v[3] = {st * std::cos(ph), st * std::sin(ph), mu};
      u = {Rm[0][0] * v[0] + Rm[0][1] * v[1] + Rm[0][2] * v[2], Rm[1][0] * v[0] + Rm[1][1] * v[1] + Rm[1][2] * v[2],
           Rm[2][0] * v[0] + Rm[2][1] * v[1] + Rm[2][2] * v[2]};
    }
    if (lhs && (lr_lhs() & 2) && !(lr_lhs() & 12)) {
      double mu = -1.0 + 2.0 * (perm_mu[n] + prn(&s)) / o.n_rays;
      double ph = 2.0 * PI * (perm_ph[n] + prn(&s)) / o.n_rays;
      double st = std::sqrt(std::max(0.0, 1.0 - mu * mu));
      u = {st * std::cos(ph), st * std::sin(ph), mu};
    }
    // energies, stratified from the proposal
    vector<double> Ek(o.K), pE(o.K);
    {
      double shift = prn(&s);
      for (int kk = 0; kk < o.K; ++kk) {
        double xq = (lhs && (lr_lhs() & 1))
                      ? (kk * static_cast<double>(o.n_rays) + perm_e[n] + prn(&s)) /
                          (static_cast<double>(o.n_rays) * o.K) * o.e_cdf[o.n_e - 1]
                      : (kk + shift) / o.K * o.e_cdf[o.n_e - 1];
        int j = static_cast<int>(std::upper_bound(o.e_cdf, o.e_cdf + o.n_e, xq) - o.e_cdf);
        j = std::min(j, o.n_e - 1);
        double pj = o.e_cdf[j] - (j > 0 ? o.e_cdf[j - 1] : 0.0);
        double w = o.e_edges[j + 1] - o.e_edges[j];
        Ek[kk] = o.e_edges[j] + prn(&s) * w;
        pE[kk] = pj / o.e_cdf[o.n_e - 1] / w;
      }
    }
    // tally-only energies (lr_qoi_K): stratified from the same proposal on
    // their own stream; they carry the CE first-flight fission and the MG
    // track integrals of the ray for the pins' difference term, nothing else
    const int Kq = lr_qoi_K();
    vector<double> Eq(Kq), pEq(Kq);
    if (Kq > 0) {
      uint64_t sq = future_seed(static_cast<uint64_t>(n) * 7919ULL + 13, o.seed ^ 0x51515151ULL);
      double shift = prn(&sq);
      // bit 16: the rays' shifts are a random permutation of n_rays strata, so the
      // n_rays * Kq tally energies are one stratified sample of the proposal
      // (each ray's energies keep their law)
      if (lhs && (lr_lhs() & 16))
        shift = (perm_q[n] + shift) / o.n_rays;
      // their own proposal over the same fine bins when one is set
      // (long_ray_set_qoi_cdf; fixed before the draws, so exact), else the
      // rays' energy proposal
      const vector<double>& qc = lr_qoi_cdf();
      const double* cdf = (static_cast<int>(qc.size()) == o.n_e) ? qc.data() : o.e_cdf;
      for (int kk = 0; kk < Kq; ++kk) {
        double xq = (kk + shift) / Kq * cdf[o.n_e - 1];
        int j = static_cast<int>(std::upper_bound(cdf, cdf + o.n_e, xq) - cdf);
        j = std::min(j, o.n_e - 1);
        double pj = cdf[j] - (j > 0 ? cdf[j - 1] : 0.0);
        double w = o.e_edges[j + 1] - o.e_edges[j];
        Eq[kk] = o.e_edges[j] + prn(&sq) * w;
        pEq[kk] = pj / cdf[o.n_e - 1] / w;
      }
    }
    // dead length: optical depth >= tau_dead at every E_k in every material,
    // CE and band
    double dead = 0.0;
    for (int kk = 0; kk < o.K; ++kk) {
      double smin = INFTY;
      int g = field.group(Ek[kk]);
      for (int m = 0; m < lib.n_mat; ++m) {
        double st = probe.total(m, Ek[kk], sqrtkT0, 1.0);
        if (st > 0.0)
          smin = std::min(smin, st);
        if (g >= 0)
          if (const ResolveBlock* b = lib.get(m, g)) {
            int j = static_cast<int>(std::upper_bound(b->edges.begin(), b->edges.end(), Ek[kk]) - b->edges.begin()) - 1;
            if (j >= 0 && j < b->n && b->D[b->band[j]] > 0.0)
              smin = std::min(smin, b->D[b->band[j]]);
          }
      }
      dead = std::max(dead, std::min(o.dead_max, o.tau_dead / smin));
    }
    for (int kk = 0; kk < Kq; ++kk) {
      double smin = INFTY;
      for (int m = 0; m < lib.n_mat; ++m) {
        double st = probe.total(m, Eq[kk], sqrtkT0, 1.0);
        if (st > 0.0)
          smin = std::min(smin, st);
      }
      dead = std::max(dead, std::min(o.dead_max, o.tau_dead / smin));
    }
    const bool mg_ray = o.mg_st && (o.mg_stride <= 1 || n % o.mg_stride == 0);
    if (mg_ray) {
      double smin = INFTY;
      for (int i = 0; i < o.mg_n_mat * o.mg_G; ++i)
        if (o.mg_st[i] > 0.0)
          smin = std::min(smin, o.mg_st[i]);
      if (smin < INFTY)
        dead = std::max(dead, std::min(o.dead_max, o.tau_dead / smin));
    }
    if (o.hyb_d > 0.0)
      dead = std::max(dead, o.hyb_d * (1.0 + 1e-9) + 1e-9);
    dead_sum += dead;
    // trace dead + active (paired rays: dead + active + dead, swept both ways)
    segs.clear();
    tracer.begin(x, u);
    double done = 0.0;
    const double total = o.pair ? 2.0 * dead + o.active : dead + o.active;
    while (done < total) {
      tracer.extend(64, chunk);
      if (chunk.size() == 0)
        break;
      for (int j = 0; j < chunk.size() && done < total; ++j) {
        double l = std::min(chunk.length[j], total - done);
        segs.push_back({l, chunk.material[j], chunk.region[j], chunk.sqrtkT[j], chunk.density_mult[j],
          chunk.start[j], chunk.direction[j]});
        done += l;
      }
      if (chunk.ends_in_vacuum)
        break;
    }
    const vector<Seg> segs_all = segs;
    const int n_ori = o.pair ? 2 : 1;
    for (int ori = 0; ori < n_ori; ++ori) {
    if (o.pair) {
      // forward: [0, dead + active]; reverse: [dead, 2 dead + active] swept
      // from its far end, so both score the same active section
      const double c_lo = ori == 0 ? 0.0 : dead, c_hi = ori == 0 ? dead + o.active : 2.0 * dead + o.active;
      segs.clear();
      double cpos = 0.0;
      for (const Seg& sg : segs_all) {
        double a0 = std::max(cpos, c_lo), a1 = std::min(cpos + sg.l, c_hi);
        if (a1 > a0) {
          Seg t = sg;
          t.start = sg.start + (a0 - cpos) * sg.dir;
          t.l = a1 - a0;
          segs.push_back(t);
        }
        cpos += sg.l;
      }
      if (ori == 1) {
        std::reverse(segs.begin(), segs.end());
        for (Seg& t : segs) {
          t.start = t.start + t.l * t.dir;
          t.dir = -t.dir;
        }
      }
    }
    const double C0 = o.pair ? 0.5 * C0_all : C0_all;
    const size_t NS = segs.size();
    vector<double> seg_start(NS + 1, 0.0);
    for (size_t j = 0; j < NS; ++j)
      seg_start[j + 1] = seg_start[j] + segs[j].l;
    seg_mg.clear();
    if (mg_ray && !gco) {
      // multigroup lanes of the frozen field (unit amplitude per tag) on the
      // same segments: scored track integrals per (tag, region, group) and
      // the realized scored length per region
      const int MG = o.mg_G;
      if (out.mg_I.empty()) {
        out.mg_I.assign(static_cast<size_t>(2 * R * MG), 0.0);
        out.mg_len.assign(static_cast<size_t>(R), 0.0);
      }
      for (size_t j = 0; j < NS; ++j) {
        const Seg& q = segs[j];
        double lo_t = std::max(0.0, dead - seg_start[j]);
        if (lo_t < q.l && q.r >= 0)
          out.mg_len[q.r] += q.l - lo_t;
      }
      seg_mg.assign(NS * 2 * MG, 0.0);
      for (int y = 0; y < 2; ++y)
        for (int g = 0; g < MG; ++g) {
          double p = 0.0;
          for (size_t j = 0; j < NS; ++j) {
            const Seg& q = segs[j];
            if (q.m == MATERIAL_VOID || q.r < 0 || q.m >= o.mg_n_mat)
              continue;
            const double sg = o.mg_st[q.m * MG + g];
            const double qv = field.emission(q.r, static_cast<Tag>(y), g) / (4.0 * PI);
            const double qs = sg > 0.0 ? qv / sg : 0.0;
            auto I0 = [&](double t) {
              return sg > 0.0 ? qs * t + (p - qs) * (-std::expm1(-sg * t)) / sg : p * t + 0.5 * qv * t * t;
            };
            double lo_t = std::max(0.0, dead - seg_start[j]);
            if (lo_t < q.l) {
              const double Iv = I0(q.l) - (lo_t > 0.0 ? I0(lo_t) : 0.0);
              out.mg_I[(static_cast<size_t>(y) * R + q.r) * MG + g] += Iv;
              seg_mg[(j * 2 + y) * MG + g] = Iv;
            }
            p = sg > 0.0 ? qs + (p - qs) * std::exp(-sg * q.l) : p + qv * q.l;
          }
        }
    }
    // the frozen field's RESOLVE lanes on the same segments (patch 0099): the QOI's
    // low part and, at each tally-only record, its lane flux at the record's energy
    const auto& qln = qoi_lanes();
    const bool ql_on = qln.on && Kq > 0 && mg_ray;
    seg_ql.clear();
    if (ql_on && !gco) {
      const auto& qlib = resolve_library(qln.slot);
      const int NL = qln.NL, G = static_cast<int>(qln.off.size()) - 1;
      if (out.ql_I.empty())
        out.ql_I.assign(static_cast<size_t>(2) * R * NL, 0.0);
      seg_ql.assign(NS * 2 * NL, 0.0);
      ql_psi.assign(2 * NL, 0.0);
      ql_tmp.assign(NL, 0.0);
      int32_t cur = -1;
      for (size_t j = 0; j < NS; ++j) {
        const Seg& q = segs[j];
        if (q.m == MATERIAL_VOID || q.r < 0 || q.m >= qlib.n_mat)
          continue;
        if (cur >= 0 && q.m != cur) {
          for (int g = 0; g < G; ++g) {
            const int L = qln.off[g + 1] - qln.off[g];
            if (L == 0)
              continue;
            auto it = qlib.cross.find(ResolveLibrary::cross_key(cur, q.m, g));
            if (it == qlib.cross.end())
              continue;
            const double* Cm = it->second.data();
            for (int y = 0; y < 2; ++y) {
              double* pp = &ql_psi[y * NL + qln.off[g]];
              for (int a_ = 0; a_ < L; ++a_) {
                double t_ = 0.0;
                for (int c_ = 0; c_ < L; ++c_)
                  t_ += Cm[a_ * L + c_] * pp[c_];
                ql_tmp[a_] = t_;
              }
              std::copy(ql_tmp.begin(), ql_tmp.begin() + L, pp);
            }
          }
        }
        cur = q.m;
        const double lo_t = std::max(0.0, dead - seg_start[j]);
        for (int g = 0; g < G; ++g) {
          const ResolveBlock* b = qlib.get(q.m, g);
          if (!b)
            continue;
          for (int k_ = 0; k_ < b->L; ++k_) {
            const int l_ = qln.off[g] + k_;
            const double sg = b->D[k_];
            const double e_ = std::exp(-sg * q.l);
            for (int y = 0; y < 2; ++y) {
              const double qv = qln.q[(static_cast<size_t>(y) * R + q.r) * NL + l_];
              double& p_ = ql_psi[y * NL + l_];
              const double qs = sg > 0.0 ? qv / sg : 0.0;
              auto I0 = [&](double t) {
                return sg > 0.0 ? qs * t + (p_ - qs) * (-std::expm1(-sg * t)) / sg : p_ * t + 0.5 * qv * t * t;
              };
              if (lo_t < q.l) {
                const double Iv = I0(q.l) - (lo_t > 0.0 ? I0(lo_t) : 0.0);
                out.ql_I[(static_cast<size_t>(y) * R + q.r) * NL + l_] += Iv;
                seg_ql[(j * 2 + y) * NL + l_] = Iv;
              }
              p_ = sg > 0.0 ? qs + (p_ - qs) * e_ : p_ + qv * q.l;
            }
          }
        }
      }
    }
    // geometric control lanes (round 15): fixed one-group proxies on the same segments, scored
    // past the dead zone exactly as the QOI lanes; flat source and Sigma_t per region
    {
      const auto& gcc = geom_control();
      if (gcc.on && mg_ray && gcc.R == R) {
        const int NC = gcc.NC;
        if (out.gc_I.empty())
          out.gc_I.assign(static_cast<size_t>(NC) * R, 0.0);
        if (gcc.only && out.gc_len.empty())
          out.gc_len.assign(R, 0.0);
        gc_psi.assign(NC, 0.0);
        for (size_t j = 0; j < NS; ++j) {
          const Seg& q = segs[j];
          if (q.r < 0)
            continue;
          const double lo_t = std::max(0.0, dead - seg_start[j]);
          if (gcc.only && lo_t < q.l)
            out.gc_len[q.r] += q.l - lo_t;
          for (int c = 0; c < NC; ++c) {
            const size_t ix = static_cast<size_t>(c) * R + q.r;
            const double sg = gcc.sig[ix], qv = gcc.q[ix];
            double& p_ = gc_psi[c];
            const double qs = sg > 0.0 ? qv / sg : 0.0;
            auto I0 = [&](double t) {
              return sg > 0.0 ? qs * t + (p_ - qs) * (-std::expm1(-sg * t)) / sg : p_ * t + 0.5 * qv * t * t;
            };
            if (lo_t < q.l)
              out.gc_I[ix] += I0(q.l) - (lo_t > 0.0 ? I0(lo_t) : 0.0);
            p_ = sg > 0.0 ? qs + (p_ - qs) * std::exp(-sg * q.l) : p_ + qv * q.l;
          }
        }
      }
    }
    if (Kq > 0 && mg_ray && !seg_mg.empty()) {
      const auto t_q0 = std::chrono::steady_clock::now();
      const double C0q = C0 * static_cast<double>(o.K) / Kq;
      const int MGq = o.mg_G;
      std::unordered_map<int64_t, std::array<double, 8>> accq;
      const auto& qlib_r = resolve_library(qln.slot);
      for (int kk = 0; kk < Kq; ++kk) {
        const double E = Eq[kk];
        int g, fi;
        field.energy_bins(E, g, fi);
        if (g < 0 || fi < 0)
          continue;
        xs_cache.clear();
        accq.clear();
        double pcq = 0.0;
        for (size_t j = 0; j < NS; ++j) {
          const Seg& q = segs[j];
          if (q.m == MATERIAL_VOID || q.r < 0)
            continue;
          const XS& c = xs_of(q.m, q.sqrtkT, q.dm, E);
          const double qce = o.a_s * field.evaluate_bins(q.r, Tag::s, g, fi) +
                             o.a_f * field.evaluate_bins(q.r, Tag::f, g, fi);
          const double qs = c.st > 0.0 ? qce / c.st : 0.0;
          auto I0 = [&](double t) {
            return c.st > 0.0 ? qs * t + (pcq - qs) * (-std::expm1(-c.st * t)) / c.st
                              : pcq * t + 0.5 * qce * t * t;
          };
          const double lo_t = std::max(0.0, dead - seg_start[j]);
          if (lo_t < q.l) {
            const double Ice = I0(q.l) - (lo_t > 0.0 ? I0(lo_t) : 0.0);
            auto& a4 = accq[q.r];
            a4[0] += c.pq * o.k * Ice;
            a4[1] += seg_mg[(j * 2 + 0) * MGq + g];
            a4[2] += seg_mg[(j * 2 + 1) * MGq + g];
            a4[3] = c.pq;
            if (ql_on) {
              // the lanes' flux per unit energy at E: sum_l U_l(E) int psi_l / E
              const ResolveBlock* b = qlib_r.get(q.m, g);
              if (b && !b->U.empty()) {
                int ib = static_cast<int>(std::upper_bound(b->edges.begin(), b->edges.end(), E) - b->edges.begin()) - 1;
                if (ib >= 0 && ib < b->n) {
                  const double* Ur = &b->U[static_cast<size_t>(ib) * b->L];
                  for (int y = 0; y < 2; ++y) {
                    const double* sq = &seg_ql[(j * 2 + y) * qln.NL + qln.off[g]];
                    double v_ = 0.0;
                    for (int k_ = 0; k_ < b->L; ++k_)
                      v_ += Ur[k_] * sq[k_];
                    a4[6 + y] += v_ / E;
                  }
                }
              }
            }
            // local parts (flux q / Sigma over the scored length): CE, and
            // the MG lanes of E's group at the amplitudes
            const double ls = q.l - lo_t;
            a4[4] += c.pq * o.k * qs * ls;
            if (q.m < o.mg_n_mat) {
              const double sgm = o.mg_st[q.m * MGq + g];
              if (sgm > 0.0)
                a4[5] += ls * (o.a_s * field.emission(q.r, Tag::s, g) + o.a_f * field.emission(q.r, Tag::f, g)) /
                         (4.0 * PI) / sgm;
            }
          }
          pcq = c.st > 0.0 ? qs + (pcq - qs) * std::exp(-c.st * q.l) : pcq + qce * q.l;
        }
        for (const auto& kv : accq) {
          // with fissile_only, regions without nu-fission carry no record
          // (their difference-term contribution fce - ck pf (...) is zero)
          if (lr_qoi_fissile() && kv.second[3] == 0.0)
            continue;
          out.tl_lane.push_back(-2);
          out.tl_region.push_back(kv.first);
          out.tl_value.push_back(0.0);
          out.tl_pE.push_back(pEq[kk]);
          out.tl_fce.push_back(kv.second[0] * C0q / pEq[kk]);
          out.tl_fb.push_back(kv.second[5]);
          out.tl_fr.push_back(kv.second[4] * C0q / pEq[kk]);
          out.tl_ck.push_back(C0q * o.k / pEq[kk]);
          out.tl_E.push_back(E);
          out.tl_m0.push_back(kv.second[1]);
          out.tl_m1.push_back(kv.second[2]);
          out.tl_pf.push_back(kv.second[3]);
          if (ql_on) {
            out.tl_ml0.push_back(kv.second[6]);
            out.tl_ml1.push_back(kv.second[7]);
          }
        }
      }
      xs_cache.clear();
      const double dt_q = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_q0).count();
#pragma omp atomic
      lr_qoi_seconds() += dt_q;
    }
    for (int kk = 0; kk < o.K; ++kk) {
      const double E = Ek[kk];
      int g, fi;
      field.energy_bins(E, g, fi);
      if (g < 0 || fi < 0)
        continue;
      // E's band (bands are shared by the materials of a group)
      const ResolveBlock* bb = nullptr;
      for (int m = 0; m < lib.n_mat && !bb; ++m)
        bb = lib.get(m, g);
      if (!bb || bb->band.empty())
        continue;
      int jb = static_cast<int>(std::upper_bound(bb->edges.begin(), bb->edges.end(), E) - bb->edges.begin()) - 1;
      if (jb < 0 || jb >= bb->n)
        continue;
      const int kb = bb->band[jb];
      const double gk = 1.0 / (E * bb->band_mass[kb]);
      const int lane = offset[g] + kb;
      xs_cache.clear();
      std::fill(qb_cache.begin(), qb_cache.end(), -1.0);
      auto qb_of = [&](int64_t r) {
        if (qb_cache[r] >= 0.0)
          return qb_cache[r];
        double q = 0.0;
        int32_t m = field.region_material(r);
        const ResolveBlock* b = m >= 0 ? lib.get(m, g) : nullptr;
        if (b) {
          for (int y = 0; y < 2; ++y) {
            auto it = lib.source.find(ResolveLibrary::source_key(r, y, g));
            if (it == lib.source.end())
              continue;
            double amp = y == 0 ? o.a_s : o.a_f;
            q += amp * field.emission(r, static_cast<Tag>(y), g) *
                 std::max(0.0, it->second[kb] * std::sqrt(b->band_mass[kb])) / (4.0 * PI);
          }
        }
        qb_cache[r] = q;
        return q;
      };
      psi_ce_in.assign(NS, 0.0);
      psi_b_in.assign(NS, 0.0);
      vector<double> dpsi_in(NS, 0.0);
      double dp = 0.0;   // tangent-linear deviation of g_k psi_b toward psi_CE
      // first-order change of the flat-source segment solution f(s, q, p_in, t)
      // = q/s + (p_in - q/s) e^{-s t} for changes ds, dq, dp_in
      auto lin = [](double sg, double qv, double pin, double t, double ds, double dq, double dpin) {
        double e = std::exp(-sg * t);
        if (!(sg > 0.0))
          return dpin + dq * t - ds * (pin * t + 0.5 * qv * t * t);
        double om = -std::expm1(-sg * t);
        double dfs = -(qv / (sg * sg)) * om - t * (pin - qv / sg) * e;
        return e * dpin + om / sg * dq + dfs * ds;
      };
      // residual-bound site mixture on the scored part [lo, l] of segment j:
      // weights of its uniform part and of its e^{-S t}, e^{-S_b t} parts
      struct Mix {
        double lo, len, s1, s2, e1, e2, I0, I1, I2;
      };
      auto site_mix = [&](size_t j, double ref0) -> Mix {
        const Seg& q = segs[j];
        Mix x {};
        x.lo = std::max(0.0, dead - seg_start[j]);
        x.len = q.l - x.lo;
        const XS& c0 = xs_of(q.m, q.sqrtkT, q.dm, E);
        x.s1 = c0.st;
        if (const ResolveBlock* b = lib.get(q.m, g))
          x.s2 = b->D[kb];
        double qce0 = o.a_s * field.evaluate_bins(q.r, Tag::s, g, fi) +
                      o.a_f * field.evaluate_bins(q.r, Tag::f, g, fi);
        double qb0 = qb_of(q.r);
        double c1 = x.s1 > 0.0 ? qce0 / x.s1 : 0.0, c2 = x.s2 > 0.0 ? gk * qb0 / x.s2 : 0.0;
        double B1 = psi_ce_in[j] - c1, B2 = x.s2 > 0.0 ? gk * psi_b_in[j] - c2 : 0.0;
        if (!(x.s1 > 0.0))
          B1 = 0.0;
        auto ex = [&](double sg) { return sg > 0.0 ? -std::expm1(-sg * x.len) : 0.0; };
        x.e1 = ex(x.s1);
        x.e2 = ex(x.s2);
        double J1 = (x.s1 > 0.0 && x.e1 > 0.0) ? std::abs(B1) * std::exp(-x.s1 * x.lo) * x.e1 / x.s1 : 0.0;
        double J2 = (x.s2 > 0.0 && x.e2 > 0.0) ? std::abs(B2) * std::exp(-x.s2 * x.lo) * x.e2 / x.s2 : 0.0;
        double Ares = std::abs(c1 - c2) + std::abs(c2 - ref0);
        double Aflux = std::max(0.0, c1) + std::max(0.0, c2) + std::abs(ref0);
        x.I0 = (Ares + o.site_eps * Aflux) * x.len;
        x.I1 = (1.0 + o.site_eps) * J1;
        x.I2 = (2.0 + o.site_eps) * J2;
        return x;
      };
      vector<int64_t> tl_reg;
      vector<double> tl_val, tl_f1, tl_f2, tl_f3, tl_m0, tl_m1, tl_pfv;
      const int MGg = o.mg_G;
      auto segmg = [&](size_t j, int y) {
        return seg_mg.empty() ? std::numeric_limits<double>::quiet_NaN() : seg_mg[(j * 2 + y) * MGg + g];
      };
      cum.assign(NS + 1, 0.0);
      double pc = 0.0, pb = 0.0, at = 0.0;
      double pct[2] = {0.0, 0.0};   // per-tag CE fluxes at unit amplitude
      for (size_t j = 0; j < NS; ++j) {
        const Seg& q = segs[j];
        psi_ce_in[j] = pc;
        psi_b_in[j] = pb;
        dpsi_in[j] = dp;
        double mass = 0.0;
        if (q.m != MATERIAL_VOID && q.r >= 0) {
          const XS& c = xs_of(q.m, q.sqrtkT, q.dm, E);
          double qce = o.a_s * field.evaluate_bins(q.r, Tag::s, g, fi) +
                       o.a_f * field.evaluate_bins(q.r, Tag::f, g, fi);
          double sb = 0.0;
          if (const ResolveBlock* b = lib.get(q.m, g))
            sb = b->D[kb];
          double qbv = qb_of(q.r);
          double ece = std::exp(-c.st * q.l), eb = std::exp(-sb * q.l);
          double qs_ce = c.st > 0.0 ? qce / c.st : 0.0;
          double qs_b = sb > 0.0 ? qbv / sb : 0.0;
          double I_ce = c.st > 0.0 ? qs_ce * q.l + (pc - qs_ce) * (-std::expm1(-c.st * q.l)) / c.st
                                   : pc * q.l + 0.5 * qce * q.l * q.l;
          double I_b = sb > 0.0 ? qs_b * q.l + (pb - qs_b) * (-std::expm1(-sb * q.l)) / sb
                                : pb * q.l + 0.5 * qbv * q.l * q.l;
          // the lanes' own tallies over the scored part of the segment
          if (at + q.l > dead) {
            double t0s = std::max(0.0, dead - at);
            auto I0 = [](double qs, double pin, double sg, double qv, double t) {
              return sg > 0.0 ? qs * t + (pin - qs) * (-std::expm1(-sg * t)) / sg
                              : pin * t + 0.5 * qv * t * t;
            };
            double Ice = I_ce - (t0s > 0.0 ? I0(qs_ce, pc, c.st, qce, t0s) : 0.0);
            double Ib = I_b - (t0s > 0.0 ? I0(qs_b, pb, sb, qbv, t0s) : 0.0);
            double cl = C0 / pE[kk];
            out.X += cl * c.pf * o.k * Ice;
            out.L += cl * (c.st - c.ps + c.pk) * Ice;
            for (int y = 0; y < 2; ++y) {
              double qy = field.evaluate_bins(q.r, static_cast<Tag>(y), g, fi);
              double qsy = c.st > 0.0 ? qy / c.st : 0.0;
              double Iy = I0(qsy, pct[y], c.st, qy, q.l) - (t0s > 0.0 ? I0(qsy, pct[y], c.st, qy, t0s) : 0.0);
              out.Xt[y] += cl * c.pf * o.k * Iy;
              out.Lt[y] += cl * (c.st - c.ps + c.pk) * Iy;
            }
            const double refv = o.phi_cv ? o.phi_cv[static_cast<size_t>(q.r) * NL + lane] * gk / (4.0 * PI) : 0.0;
            const double Fr = c.pf * o.k * refv * (q.l - t0s);
            if (!tl_reg.empty() && tl_reg.back() == q.r) {
              tl_val.back() += Ib;
              tl_f1.back() += c.pf * o.k * Ice;
              tl_f2.back() += c.pf * o.k * gk * Ib;
              tl_f3.back() += Fr;
              tl_m0.back() += segmg(j, 0);
              tl_m1.back() += segmg(j, 1);
              tl_pfv.back() = c.pf;
            } else {
              tl_reg.push_back(q.r);
              tl_val.push_back(Ib);
              tl_f1.push_back(c.pf * o.k * Ice);
              tl_f2.push_back(c.pf * o.k * gk * Ib);
              tl_f3.push_back(Fr);
              tl_m0.push_back(segmg(j, 0));
              tl_m1.push_back(segmg(j, 1));
              tl_pfv.push_back(c.pf);
            }
          }
          for (int y = 0; y < 2; ++y) {
            double qy = field.evaluate_bins(q.r, static_cast<Tag>(y), g, fi);
            pct[y] = c.st > 0.0 ? qy / c.st + (pct[y] - qy / c.st) * ece : pct[y] + qy * q.l;
          }
          dp = lin(sb, gk * qbv, gk * pb, q.l, c.st - sb, qce - gk * qbv, dp);
          pc = c.st > 0.0 ? qs_ce + (pc - qs_ce) * ece : pc + qce * q.l;
          pb = sb > 0.0 ? qs_b + (pb - qs_b) * eb : pb + qbv * q.l;
          // scored part only: the whole segment lies past the dead length
          // (the segment straddling it is split below by weighting its part)
          double a0 = at, a1 = at + q.l;
          if (a1 > dead) {
            double frac = a0 >= dead ? 1.0 : (a1 - dead) / q.l;
            double ref = o.phi_cv ? o.phi_cv[static_cast<size_t>(q.r) * NL + lane] * gk / (4.0 * PI) : 0.0;
            if (o.phi_grad) {
              // the shaped control's size over the segment: its value at the
              // middle plus half its spatial change (a proposal only)
              size_t b3 = (static_cast<size_t>(q.r) * NL + lane) * 3;
              const double* gr = o.phi_grad + b3;
              const double* jc = o.phi_cur + b3;
              const double* xr = o.centroid + 3 * q.r;
              Position mid = q.start + 0.5 * q.l * q.dir;
              double v = gr[0] * (mid.x - xr[0]) + gr[1] * (mid.y - xr[1]) + gr[2] * (mid.z - xr[2]) +
                         3.0 * (jc[0] * q.dir.x + jc[1] * q.dir.y + jc[2] * q.dir.z);
              double dv = 0.5 * q.l * std::abs(gr[0] * q.dir.x + gr[1] * q.dir.y + gr[2] * q.dir.z);
              ref = std::abs(ref) + (std::abs(v) + dv) * gk / (4.0 * PI);
            }
            mass = (c.ps + c.pf) * frac * (std::abs(I_ce) + gk * std::abs(I_b) + std::abs(ref) * q.l);
            if (o.site_res && !o.phi_grad) {
              Mix x = site_mix(j, ref);
              mass = (c.ps + c.pf) * (x.I0 + x.I1 + x.I2);
            }
          }
        } else {
          // void: fluxes stream unchanged
        }
        at += q.l;
        cum[j + 1] = cum[j] + mass;
      }
      {
        // band-flux track integrals of this lane per region (merged)
        std::unordered_map<int64_t, std::array<double, 7>> acc;
        for (size_t t = 0; t < tl_reg.size(); ++t)
          if (tl_reg[t] >= 0) {
            auto& a3 = acc[tl_reg[t]];
            a3[0] += tl_val[t];
            a3[1] += tl_f1[t];
            a3[2] += tl_f2[t];
            a3[3] += tl_f3[t];
            a3[4] += tl_m0[t];
            a3[5] += tl_m1[t];
            a3[6] = tl_pfv[t];
          }
        for (const auto& kv : acc) {
          out.tl_lane.push_back(lane);
          out.tl_region.push_back(kv.first);
          out.tl_value.push_back(kv.second[0] * gk);
          out.tl_pE.push_back(pE[kk]);
          out.tl_fce.push_back(kv.second[1] * C0 / pE[kk]);
          out.tl_fb.push_back(kv.second[2] * C0 / pE[kk]);
          out.tl_fr.push_back(kv.second[3] * C0 / pE[kk]);
          out.tl_ck.push_back(C0 * o.k / pE[kk]);
          out.tl_E.push_back(E);
          out.tl_m0.push_back(kv.second[4]);
          out.tl_m1.push_back(kv.second[5]);
          out.tl_pf.push_back(kv.second[6]);
        }
      }
      // lanes as records: the scored part of every segment, in chunks
      chunk_of_seg.assign(NS, -1);
      if (keep) {
        const double cl = C0 / pE[kk];
        int64_t ch0 = static_cast<int64_t>(lanes.chunks.size());
        LaneChunk cur {static_cast<int64_t>(lanes.segs.size()), 0, E, cl, gk, 0.0, o.merge, -1, n, kk};
        cur.lane = lane;
        cur.kb = kb;
        cur.g = g;
        cur.fi = fi;
        bool bad = false;
        vector<size_t> members;
        auto close = [&]() {
          cur.b = static_cast<int64_t>(lanes.segs.size());
          if (cur.b > cur.a) {
            int64_t id = static_cast<int64_t>(lanes.chunks.size());
            if (bad) {
              // unusable chunk: not a record, its points not candidates
              lanes.segs.resize(cur.a);
            } else {
              lanes.chunks.push_back(cur);
              for (size_t jj : members)
                chunk_of_seg[jj] = id;
            }
          }
          members.clear();
          bad = false;
          cur.a = static_cast<int64_t>(lanes.segs.size());
          cur.len = 0.0;
          cur.region = -1;
        };
        for (size_t j = 0; j < NS; ++j) {
          const Seg& q = segs[j];
          double lo_t = std::max(0.0, dead - seg_start[j]);
          if (lo_t >= q.l)
            continue;
          LaneSeg L;
          L.p = q.start + lo_t * q.dir;
          L.u = q.dir;
          L.len = q.l - lo_t;
          L.mat = (q.m != MATERIAL_VOID && q.r >= 0) ? q.m : -1;
          L.sce = L.qce = L.pce = L.sb = L.qb = L.pb = L.ref = 0.0;
          if (L.mat >= 0) {
            const XS& c = xs_of(q.m, q.sqrtkT, q.dm, E);
            double qce = o.a_s * field.evaluate_bins(q.r, Tag::s, g, fi) +
                         o.a_f * field.evaluate_bins(q.r, Tag::f, g, fi);
            double sb = 0.0;
            if (const ResolveBlock* b = lib.get(q.m, g))
              sb = b->D[kb];
            double qbv = qb_of(q.r);
            if (!(c.st > 0.0) || !(sb > 0.0)) {
              bad = true;
            } else {
              L.sce = c.st;
              L.qce = qce / c.st;
              L.pce = L.qce + (psi_ce_in[j] - L.qce) * std::exp(-c.st * lo_t);
              L.sb = sb;
              L.qb = qbv / sb;
              L.pb = L.qb + (psi_b_in[j] - L.qb) * std::exp(-sb * lo_t);
              L.ref = o.phi_cv ? o.phi_cv[static_cast<size_t>(q.r) * NL + lane] * gk / (4.0 * PI) : 0.0;
            }
          }
          if (cur.region < 0 && q.r >= 0)
            cur.region = q.r;
          lanes.segs.push_back(L);
          members.push_back(j);
          cur.len += L.len;
          if (cur.len >= o.chunk_len)
            close();
        }
        close();
        (void)ch0;
      }
      const double M = cum[NS];
      out.lane_E.push_back(E);
      out.lane_M.push_back(M);
      if (!(M > 0.0))
        continue;
      uint64_t s_site = future_seed(static_cast<uint64_t>(n) * 7919ULL + 31ULL * kk + 17 + 1000003ULL * ori, o.site_seed);
      uint64_t* sp = o.site_seed ? &s_site : &s;
      double shift = prn(sp);
      // mass-proportional site count: a lane whose site-weight bound
      // C0 M / (p_E n_sites) exceeds site_wref gets proportionally more sites
      // (a deterministic function of the lane, so exact)
      int nk = o.n_sites;
      if (o.site_wref > 0.0) {
        const double wl = C0 * M / (pE[kk] * o.n_sites);
        const double f = std::ceil(wl / o.site_wref);
        nk = static_cast<int>(std::min<double>(o.n_sites * std::max(1.0, f), o.n_sites * o.site_nmax));
      }
      out.sites_drawn += nk;
      for (int t = 0; t < nk; ++t) {
        double xq = (t + shift) / nk * M;
        size_t j = std::upper_bound(cum.begin() + 1, cum.end(), xq) - cum.begin() - 1;
        j = std::min(j, NS - 1);
        while (j < NS && !(cum[j + 1] > cum[j]))
          ++j;
        if (j >= NS)
          continue;
        const Seg& q = segs[j];
        // position within the scored part of the segment: uniform, or (site
        // exponential) from the mixture of the site-density integrand's three
        // parts, constant + (psi_CE,in - q/S) e^{-S t} + g_k (psi_b,in - q_b/S_b)
        // e^{-S_b t}, each normalized on [lo, l] and weighted by its |integral|
        double seg_a = seg_start[j];
        double lo_t = std::max(0.0, dead - seg_a), len = q.l - lo_t;
        double tpos, p_s;
        if (o.site_res && !o.phi_grad) {
          double ref0 = o.phi_cv ? o.phi_cv[static_cast<size_t>(q.r) * NL + lane] * gk / (4.0 * PI) : 0.0;
          Mix x = site_mix(j, ref0);
          double It = x.I0 + x.I1 + x.I2;
          double xc = prn(sp) * It, uu = prn(sp);
          if (xc < x.I0 || !(It > 0.0))
            tpos = x.lo + uu * x.len;
          else if (xc < x.I0 + x.I1)
            tpos = x.lo - std::log1p(-uu * x.e1) / x.s1;
          else
            tpos = x.lo - std::log1p(-uu * x.e2) / x.s2;
          tpos = std::min(std::max(tpos, x.lo), q.l);
          double qd = x.I0 / x.len;
          if (x.I1 > 0.0)
            qd += x.I1 * x.s1 * std::exp(-x.s1 * (tpos - x.lo)) / x.e1;
          if (x.I2 > 0.0)
            qd += x.I2 * x.s2 * std::exp(-x.s2 * (tpos - x.lo)) / x.e2;
          p_s = (cum[j + 1] - cum[j]) / M * qd / It;
        } else if (!o.site_expo) {
          tpos = lo_t + prn(sp) * len;
          p_s = (cum[j + 1] - cum[j]) / (M * len);
        } else {
          const XS& c0 = xs_of(q.m, q.sqrtkT, q.dm, E);
          double s1 = c0.st, s2 = 0.0;
          if (const ResolveBlock* b = lib.get(q.m, g))
            s2 = b->D[kb];
          double qce0 = o.a_s * field.evaluate_bins(q.r, Tag::s, g, fi) +
                        o.a_f * field.evaluate_bins(q.r, Tag::f, g, fi);
          double qb0 = qb_of(q.r);
          double ref0 = o.phi_cv ? o.phi_cv[static_cast<size_t>(q.r) * NL + lane] * gk / (4.0 * PI) : 0.0;
          double qs1 = s1 > 0.0 ? qce0 / s1 : 0.0, qs2 = s2 > 0.0 ? qb0 / s2 : 0.0;
          double A = std::max(0.0, qs1) + gk * std::max(0.0, qs2) + std::abs(ref0);
          double B1 = psi_ce_in[j] - qs1, B2 = gk * (psi_b_in[j] - qs2);
          auto ex = [&](double sg) { return sg > 0.0 ? -std::expm1(-sg * len) : 0.0; };
          double e1 = ex(s1), e2 = ex(s2);
          double I0 = A * len;
          double I1 = (s1 > 0.0 && e1 > 0.0) ? std::abs(B1) * std::exp(-s1 * lo_t) * e1 / s1 : 0.0;
          double I2 = (s2 > 0.0 && e2 > 0.0) ? std::abs(B2) * std::exp(-s2 * lo_t) * e2 / s2 : 0.0;
          double It = I0 + I1 + I2;
          if (!(It > 0.0)) {
            I0 = 1.0; I1 = I2 = 0.0; It = 1.0;
          }
          double xc = prn(sp) * It, uu = prn(sp);
          if (xc < I0)
            tpos = lo_t + uu * len;
          else if (xc < I0 + I1)
            tpos = lo_t - std::log1p(-uu * e1) / s1;
          else
            tpos = lo_t - std::log1p(-uu * e2) / s2;
          tpos = std::min(std::max(tpos, lo_t), q.l);
          double qd = I0 / len;
          if (I1 > 0.0)
            qd += I1 * s1 * std::exp(-s1 * (tpos - lo_t)) / e1;
          if (I2 > 0.0)
            qd += I2 * s2 * std::exp(-s2 * (tpos - lo_t)) / e2;
          p_s = (cum[j + 1] - cum[j]) / M * qd / It;
        }
        // hybrid control: the band lane swept over the last hyb_d cm from the
        // flat control of the region there, and its tangent-linear CE
        // correction over the same depth (the add-back evaluates the same
        // functional on backward lines of length hyb_d)
        double hyb_psi = 0.0, hyb_dp = 0.0;
        const Position xs_pos_h = q.start + tpos * q.dir;
        const bool hyb_on = o.hyb_d > 0.0 &&
                            !(q.m == o.hyb_skip_m && E >= o.hyb_skip_lo && E < o.hyb_skip_hi);
        if (hyb_on && path_table().on) {
          // the same control from the tabulated ordered path of the site's
          // (position, direction) bin, swept as in the add-back
          path_table().gather(xs_pos_h, q.dir, o.hyb_d, tab_h);
          if (!tab_h.empty()) {
            const TabSeg& hf = *tab_h.back().second;
            double ph = (hf.m != MATERIAL_VOID && hf.r >= 0 && o.phi_cv)
                          ? o.phi_cv[static_cast<size_t>(hf.r) * NL + lane] / (4.0 * PI) : 0.0;
            double dph = 0.0, pcx = -1e300;
            for (size_t kk2 = tab_h.size(); kk2-- > 0;) {
              const double tt = tab_h[kk2].first;
              const TabSeg& qq = *tab_h[kk2].second;
              if (!(tt > 0.0) || qq.m == MATERIAL_VOID || qq.r < 0)
                continue;
              double sb2 = 0.0;
              if (const ResolveBlock* b = lib.get(qq.m, g))
                sb2 = b->D[kb];
              const double qb2 = qb_of(qq.r);
              if (o.hyb_t1) {
                const auto& pi_ = path_table().inst[qq.inst];
                const double cst = xs_of(qq.m, pi_.first, pi_.second, E).st;
                const double qce2 = o.a_s * field.evaluate_bins(qq.r, Tag::s, g, fi) +
                                    o.a_f * field.evaluate_bins(qq.r, Tag::f, g, fi);
                { if (hyb_ce_mode()) { if (pcx < -1e299) pcx = gk * ph; pcx = cst > 0.0 ? (qce2) / cst + (pcx - (qce2) / cst) * std::exp(-cst * tt) : pcx + (qce2) * tt; } else dph = lin(sb2, gk * qb2, gk * ph, tt, cst - sb2, qce2 - gk * qb2, dph); }
              }
              ph = sb2 > 0.0 ? qb2 / sb2 + (ph - qb2 / sb2) * std::exp(-sb2 * tt) : ph + qb2 * tt;
            }
            if (hyb_ce_mode()) dph = (pcx > -1e299 ? pcx : gk * ph) - gk * ph;
            hyb_psi = gk * ph;
            hyb_dp = o.hyb_t1 ? dph : 0.0;
          }
        } else if (hyb_on) {
          const double s_site = seg_start[j] + tpos;
          const double s0 = std::max(0.0, s_site - o.hyb_d);
          size_t j0 = static_cast<size_t>(std::upper_bound(seg_start.begin(), seg_start.begin() + NS, s0) -
                                          seg_start.begin()) - 1;
          j0 = std::min(j0, j);
          const Seg& q0 = segs[j0];
          double ph = (q0.m != MATERIAL_VOID && q0.r >= 0 && o.phi_cv)
                        ? o.phi_cv[static_cast<size_t>(q0.r) * NL + lane] / (4.0 * PI) : 0.0;
          double dph = 0.0, pcx = -1e300;
          for (size_t jj = j0; jj <= j; ++jj) {
            const Seg& qq = segs[jj];
            const double lo = jj == j0 ? s0 - seg_start[j0] : 0.0;
            const double hi = jj == j ? tpos : qq.l;
            const double tt = hi - lo;
            if (!(tt > 0.0) || qq.m == MATERIAL_VOID || qq.r < 0)
              continue;
            const double cst = xs_of(qq.m, qq.sqrtkT, qq.dm, E).st;
            const double qce2 = o.a_s * field.evaluate_bins(qq.r, Tag::s, g, fi) +
                                o.a_f * field.evaluate_bins(qq.r, Tag::f, g, fi);
            double sb2 = 0.0;
            if (const ResolveBlock* b = lib.get(qq.m, g))
              sb2 = b->D[kb];
            const double qb2 = qb_of(qq.r);
            { if (hyb_ce_mode()) { if (pcx < -1e299) pcx = gk * ph; pcx = cst > 0.0 ? (qce2) / cst + (pcx - (qce2) / cst) * std::exp(-cst * tt) : pcx + (qce2) * tt; } else dph = lin(sb2, gk * qb2, gk * ph, tt, cst - sb2, qce2 - gk * qb2, dph); }
            ph = sb2 > 0.0 ? qb2 / sb2 + (ph - qb2 / sb2) * std::exp(-sb2 * tt) : ph + qb2 * tt;
          }
          if (hyb_ce_mode()) dph = (pcx > -1e299 ? pcx : gk * ph) - gk * ph;
          hyb_psi = gk * ph;
          hyb_dp = o.hyb_t1 ? dph : 0.0;
        }
        const XS& c = xs_of(q.m, q.sqrtkT, q.dm, E);
        double qce = o.a_s * field.evaluate_bins(q.r, Tag::s, g, fi) +
                     o.a_f * field.evaluate_bins(q.r, Tag::f, g, fi);
        double sb = 0.0;
        if (const ResolveBlock* b = lib.get(q.m, g))
          sb = b->D[kb];
        double qbv = qb_of(q.r);
        double psi_ce = c.st > 0.0 ? qce / c.st + (psi_ce_in[j] - qce / c.st) * std::exp(-c.st * tpos)
                                   : psi_ce_in[j] + qce * tpos;
        double psi_band = sb > 0.0 ? qbv / sb + (psi_b_in[j] - qbv / sb) * std::exp(-sb * tpos)
                                   : psi_b_in[j] + qbv * tpos;
        double psi_b = gk * psi_band;
        double dpsi = lin(sb, gk * qbv, gk * psi_b_in[j], tpos, c.st - sb, qce - gk * qbv, dpsi_in[j]);
        double ref = o.phi_cv ? o.phi_cv[static_cast<size_t>(q.r) * NL + lane] * gk / (4.0 * PI) : 0.0;
        double C = C0 / (pE[kk] * nk * p_s);
        Position xs_pos = q.start + tpos * q.dir;
        if (o.phi_grad) {
          // shaped control: g_k/4pi (grad.(x - x_R) + 3 j.Omega) added
          size_t b3 = (static_cast<size_t>(q.r) * NL + lane) * 3;
          const double* gr = o.phi_grad + b3;
          const double* jc = o.phi_cur + b3;
          const double* xr = o.centroid + 3 * q.r;
          ref += gk / (4.0 * PI) *
                 (gr[0] * (xs_pos.x - xr[0]) + gr[1] * (xs_pos.y - xr[1]) + gr[2] * (xs_pos.z - xr[2]) +
                  3.0 * (jc[0] * q.dir.x + jc[1] * q.dir.y + jc[2] * q.dir.z));
        }
        for (int tg = 0; tg < 2; ++tg) {
          double S = tg == 0 ? c.ps : c.pf;
          if (!(S > 0.0))
            continue;
          const bool hyb = hyb_on && tg == 0;
          if (o.carve_rays && tg == 0 &&
              !(q.m == o.hyb_skip_m && E >= o.hyb_skip_lo && E < o.hyb_skip_hi))
            continue;   // carve-out backward: the backward estimator has these
          double ref_t = ref;
          if (tg == 1 && o.f_cur) {
            const double* jf = o.f_cur + (static_cast<size_t>(q.r) * NL + lane) * 3;
            ref_t += gk / (4.0 * PI) * 3.0 * (jf[0] * q.dir.x + jf[1] * q.dir.y + jf[2] * q.dir.z);
          }
          double w1 = C * S * (psi_ce - psi_b - (hyb ? hyb_dp : 0.0)),
                 w2 = o.t1_only ? 0.0 : C * S * (psi_b - (hyb ? hyb_psi : ref_t));
          out.t1lin[tg * 2 + 0] += std::abs(w1 - C * S * dpsi);
          out.t1lin[tg * 2 + 1] += std::abs(C * S * dpsi);
          out.stats[tg * 8 + 0] += w1;
          out.stats[tg * 8 + 1] += std::abs(w1);
          out.stats[tg * 8 + 2] += w2;
          out.stats[tg * 8 + 3] += std::abs(w2);
          bool share = o.merge == 2 || (o.merge == 1 && (w1 < 0.0) != (w2 < 0.0));
          auto draw_one = [&](double w0, double c1, double c2, int term) {
            if (w0 == 0.0)
              return;
            const int nd = o.split_w > 0.0 ? std::max(1, static_cast<int>(std::ceil(std::abs(w0) / o.split_w))) : 1;
            const double w = w0 / nd;
            c1 /= nd;
            c2 /= nd;
            for (int id = 0; id < nd; ++id) {
            probe.total(q.m, E, q.sqrtkT, q.dm);
            auto smp = sample_sampler_route(reg_all, static_cast<Tag>(tg), q.dir, probe, sp);
            if (!(smp.production > 0.0))
              continue;
            out.r.push_back(xs_pos);
            out.u.push_back(smp.u);
            out.E.push_back(smp.E);
            out.w.push_back(w);
            out.w1.push_back(c1);
            out.w2.push_back(c2);
            out.tag.push_back(tg);
            out.term.push_back(term);
            out.ray.push_back(n);
            out.region.push_back(q.r);
            out.nuc.push_back(smp.i_nuclide);
            out.kind.push_back(static_cast<int>(smp.kind));
            out.chunk.push_back(chunk_of_seg[j]);
            out.pb.push_back(psi_b);
            out.rf.push_back(ref);
            out.lane.push_back(lane);
            out.ui.push_back(q.dir);
            out.stats[tg * 8 + 4 + (term == 3 ? 2 : 0)] += w;
            out.stats[tg * 8 + 5 + (term == 3 ? 2 : 0)] += std::abs(w);
            }
          };
          if (share) {
            draw_one(w1 + w2, w1, w2, 3);
          } else {
            draw_one(w1, w1, 0.0, 1);
            draw_one(w2, 0.0, w2, 2);
          }
        }
      }
    }
    } // orientations
  }
  out.dead_mean = o.n_rays > 0 ? dead_sum / o.n_rays : 0.0;
}


void backward_quadrature_diag(const FrozenField& field, const BackQuadOptions& o, vector<double>& acc)
{
  const auto& lib = resolve_library(o.slot);
  const int G = lib.n_groups;
  const int64_t R = field.n_regions();
  vector<int> offset(G + 1, 0);
  for (int g = 0; g < G; ++g) {
    int L = 0;
    for (int m = 0; m < lib.n_mat; ++m)
      if (const ResolveBlock* b = lib.get(m, g))
        L = std::max(L, b->L);
    offset[g + 1] = offset[g] + L;
  }
  const int NL = offset[G];
  const int nM = static_cast<int>(o.Ms.size());
  const int nD = static_cast<int>(o.depths.size());
  const int stride = 4 + 2 * nD;
  acc.assign(static_cast<size_t>(nM * stride), 0.0);
  const Position lo = field.box_lower_left(), hi = field.box_upper_right();
  const double vbox = (hi.x - lo.x) * (hi.y - lo.y) * (hi.z - lo.z);
  const double sqrtkT0 = std::sqrt(K_BOLTZMANN * 293.6);
  static thread_local XsProbe probe;
  CharacteristicTracer tracer(field);
  SegmentList chunk;
  struct Seg {
    double l;
    int32_t m;
    int64_t r;
    double sqrtkT, dm;
  };
  vector<Seg> segs;
  double dmax_depth = 0.0;
  for (double d : o.depths)
    dmax_depth = std::max(dmax_depth, d);
  // band source of a region for (g, kb), as long_ray_residual's qb_of
  auto qb_of = [&](int64_t r, int g, int kb) {
    double q = 0.0;
    int32_t m = field.region_material(r);
    const ResolveBlock* b = m >= 0 ? lib.get(m, g) : nullptr;
    if (b) {
      for (int y = 0; y < 2; ++y) {
        auto it = lib.source.find(ResolveLibrary::source_key(r, y, g));
        if (it == lib.source.end())
          continue;
        double amp = y == 0 ? o.a_s : o.a_f;
        q += amp * field.emission(r, static_cast<Tag>(y), g) *
             std::max(0.0, it->second[kb] * std::sqrt(b->band_mass[kb])) / (4.0 * PI);
      }
    }
    return q;
  };
  vector<Direction> dirs;
  vector<double> sum(static_cast<size_t>(2 + 2 * nD));
  // cached source arrays per (region, tag, group) for the fast path
  vector<const vector<double>*> src(static_cast<size_t>(R) * 2 * G, nullptr);
  for (int64_t r = 0; r < R; ++r)
    for (int y = 0; y < 2; ++y)
      for (int g = 0; g < G; ++g) {
        auto it = lib.source.find(ResolveLibrary::source_key(r, y, g));
        if (it != lib.source.end())
          src[(static_cast<size_t>(r) * 2 + y) * G + g] = &it->second;
      }
  auto qb_fast = [&](int64_t r, int32_t m, int g, int kb, const ResolveBlock* b) {
    double q = 0.0;
    for (int y = 0; y < 2; ++y) {
      const vector<double>* v = src[(static_cast<size_t>(r) * 2 + y) * G + g];
      if (!v)
        continue;
      q += (y == 0 ? o.a_s : o.a_f) * field.emission(r, static_cast<Tag>(y), g) *
           std::max(0.0, (*v)[kb] * std::sqrt(b->band_mass[kb]));
    }
    return q / (4.0 * PI);
  };
  auto t_start = std::chrono::steady_clock::now();
  for (int64_t n = 0; n < o.n_z; ++n) {
    uint64_t s = future_seed(static_cast<uint64_t>(n) * 104729ULL + 3, o.seed);
    Position x;
    for (int j = 0; j < 3; ++j)
      x[j] = lo[j] + (hi[j] - lo[j]) * prn(&s);
    Direction uo = isotropic(&s);
    double xq = prn(&s) * o.e_cdf[o.n_e - 1];
    int je = static_cast<int>(std::upper_bound(o.e_cdf, o.e_cdf + o.n_e, xq) - o.e_cdf);
    je = std::min(je, o.n_e - 1);
    double wj = o.e_edges[je + 1] - o.e_edges[je];
    double Eo = o.e_edges[je] + prn(&s) * wj;
    double pE = (o.e_cdf[je] - (je > 0 ? o.e_cdf[je - 1] : 0.0)) / o.e_cdf[o.n_e - 1] / wj;
    double pz = pE / (vbox * 4.0 * PI);
    // material at x
    tracer.begin(x, uo);
    tracer.extend(1, chunk);
    if (chunk.size() == 0 || chunk.material[0] == MATERIAL_VOID || chunk.region[0] < 0)
      continue;
    const int32_t mx = chunk.material[0];
    const double sqkx = chunk.sqrtkT[0], dmx = chunk.density_mult[0];
    const Material& mat = *model::materials[mx];
    for (int iM = 0; iM < nM; ++iM) {
      const int M = o.Ms[iM];
      dirs.clear();
      if (o.iid) {
        for (int mm = 0; mm < M; ++mm)
          dirs.push_back(isotropic(&s));
      } else {
        stratified_directions(M, &s, dirs);
      }
      std::fill(sum.begin(), sum.end(), 0.0);
      for (const Direction& om : dirs) {
        // nuclide images first (energies and kernels), then one trace
        struct Img {
          double E, kap;
        };
        vector<Img> imgs;
        double mu0 = std::clamp(om.dot(uo), -1.0, 1.0);
        for (int j = 0; j < mat.nuclide_.size(); ++j) {
          int inuc = mat.nuclide_[j];
          probe.total(mx, Eo, sqkx, dmx); // for elastic_kT
          ElasticImage im = elastic_stationary(inuc, ChannelRegistry::elastic_kT(inuc, probe), Eo, mu0);
          if (!(im.density > 0.0))
            continue;
          probe.total(mx, im.E_in, sqkx, dmx);
          double kap = mat.atom_density(j, dmx) * probe.micro_elastic(inuc) * im.density / (2.0 * PI);
          if (kap > 0.0)
            imgs.push_back({im.E_in, kap});
        }
        if (imgs.empty())
          continue;
        if (o.fast) {
          // one label per direction, proportional to kappa
          double ktot = 0.0;
          for (auto& im : imgs)
            ktot += im.kap;
          double xi = prn(&s) * ktot, acc_k = 0.0;
          size_t pick = imgs.size() - 1;
          for (size_t i = 0; i < imgs.size(); ++i) {
            acc_k += imgs[i].kap;
            if (xi < acc_k) {
              pick = i;
              break;
            }
          }
          const double E = imgs[pick].E;
          int g, fi;
          field.energy_bins(E, g, fi);
          if (g < 0 || fi < 0)
            continue;
          const ResolveBlock* bb = nullptr;
          for (int m = 0; m < lib.n_mat && !bb; ++m)
            bb = lib.get(m, g);
          if (!bb || bb->band.empty())
            continue;
          int jb = static_cast<int>(std::upper_bound(bb->edges.begin(), bb->edges.end(), E) - bb->edges.begin()) - 1;
          if (jb < 0 || jb >= bb->n)
            continue;
          const int kb = bb->band[jb];
          const double gk = 1.0 / (E * bb->band_mass[kb]);
          const int lane = offset[g] + kb;
          // near -> far: psi(x) = sum_j T_j f_j q_j + ..., with joint roulette
          double Tce = 1.0, Tb = 1.0, wrr = 1.0, tau_b = 0.0, next_cp = o.rr_tau;
          double pce = 0.0, pb = 0.0;
          int32_t cm = -2;
          double cst = 0.0;
          int64_t r0 = -1;
          bool alive = true;
          tracer.begin(x, -om);
          double done = 0.0;
          while (alive && done < o.dead_max) {
            tracer.extend(64, chunk);
            if (chunk.size() == 0)
              break;
            for (int j = 0; j < chunk.size() && alive; ++j) {
              const double l = chunk.length[j];
              const int32_t m = chunk.material[j];
              const int64_t r = chunk.region[j];
              done += l;
              if (m == MATERIAL_VOID || r < 0)
                continue;
              if (r0 < 0)
                r0 = r;
              if (m != cm) {
                cst = probe.total(m, E, chunk.sqrtkT[j], chunk.density_mult[j]);
                cm = m;
              }
              const ResolveBlock* b = lib.get(m, g);
              const double sb = b ? b->D[kb] : 0.0;
              const double qce = o.a_s * field.evaluate_bins(r, Tag::s, g, fi) +
                                 o.a_f * field.evaluate_bins(r, Tag::f, g, fi);
              const double qbv = b ? qb_fast(r, m, g, kb, b) : 0.0;
              const double ece = std::exp(-cst * l), eb = std::exp(-sb * l);
              pce += wrr * Tce * (cst > 0.0 ? qce * (1.0 - ece) / cst : qce * l);
              pb += wrr * Tb * (sb > 0.0 ? qbv * (1.0 - eb) / sb : qbv * l);
              Tce *= ece;
              Tb *= eb;
              tau_b += sb * l;
              while (tau_b >= next_cp && alive) {
                // roulette on the difference from the control: the incoming
                // flux at this point is c + (psi_far - c) with c the control
                // flux of the current region (band lane; g_k c for the CE
                // lane). c is kept deterministically and only the difference
                // is played: survival adds (1 - 1/p) c and continues with
                // weight / p, termination adds c. The expectation is the
                // incoming flux, the variance that of psi_far - c.
                const double cb = o.phi_cv ? o.phi_cv[static_cast<size_t>(r) * NL + lane] / (4.0 * PI) : 0.0;
                if (prn(&s) < o.rr_p) {
                  pb += wrr * Tb * cb * (1.0 - 1.0 / o.rr_p);
                  pce += wrr * Tce * gk * cb * (1.0 - 1.0 / o.rr_p);
                  wrr /= o.rr_p;
                  next_cp += o.rr_tau;
                } else {
                  pb += wrr * Tb * cb;
                  pce += wrr * Tce * gk * cb;
                  alive = false;
                }
              }
            }
            if (chunk.ends_in_vacuum)
              break;
          }
          const double ref = (o.phi_cv && r0 >= 0) ? o.phi_cv[static_cast<size_t>(r0) * NL + lane] / (4.0 * PI) : 0.0;
          sum[0] += ktot * (pce - gk * pb);
          sum[1] += ktot * gk * (pb - ref);
          continue;
        }
        // dead length over the images' lanes
        double dead = dmax_depth;
        struct Lane {
          int g, fi, kb, lane;
          double gk;
          bool ok;
        };
        vector<Lane> lanes(imgs.size());
        for (size_t i = 0; i < imgs.size(); ++i) {
          Lane& L = lanes[i];
          L.ok = false;
          field.energy_bins(imgs[i].E, L.g, L.fi);
          if (L.g < 0 || L.fi < 0)
            continue;
          const ResolveBlock* bb = nullptr;
          for (int m = 0; m < lib.n_mat && !bb; ++m)
            bb = lib.get(m, L.g);
          if (!bb || bb->band.empty())
            continue;
          int jb = static_cast<int>(std::upper_bound(bb->edges.begin(), bb->edges.end(), imgs[i].E) - bb->edges.begin()) - 1;
          if (jb < 0 || jb >= bb->n)
            continue;
          L.kb = bb->band[jb];
          L.gk = 1.0 / (imgs[i].E * bb->band_mass[L.kb]);
          L.lane = offset[L.g] + L.kb;
          L.ok = true;
          double smin = INFTY;
          for (int m = 0; m < lib.n_mat; ++m) {
            double st = probe.total(m, imgs[i].E, sqrtkT0, 1.0);
            if (st > 0.0)
              smin = std::min(smin, st);
            if (const ResolveBlock* b = lib.get(m, L.g))
              if (b->D[L.kb] > 0.0)
                smin = std::min(smin, b->D[L.kb]);
          }
          dead = std::max(dead, std::min(o.dead_max, o.tau_dead / smin));
        }
        // backward trace: segments from x along -Omega_m
        Direction back = -om;
        segs.clear();
        tracer.begin(x, back);
        double done = 0.0;
        while (done < dead) {
          tracer.extend(64, chunk);
          if (chunk.size() == 0)
            break;
          for (int j = 0; j < chunk.size() && done < dead; ++j) {
            double l = std::min(chunk.length[j], dead - done);
            segs.push_back({l, chunk.material[j], chunk.region[j], chunk.sqrtkT[j], chunk.density_mult[j]});
            done += l;
          }
          if (chunk.ends_in_vacuum)
            break;
        }
        const size_t NS = segs.size();
        for (size_t i = 0; i < imgs.size(); ++i) {
          const Lane& L = lanes[i];
          if (!L.ok)
            continue;
          const double E = imgs[i].E;
          // per-material CE totals at E (cache)
          int32_t cm = -2;
          double cst = 0.0;
          double pce = 0.0, pb = 0.0;
          vector<double> pb_at(NS + 1, 0.0);   // band flux entering segment j from upstream
          // far -> near
          for (size_t jj = NS; jj-- > 0;) {
            const Seg& q = segs[jj];
            if (q.m == MATERIAL_VOID || q.r < 0) {
              pb_at[jj] = pb;
              continue;
            }
            if (q.m != cm) {
              cst = probe.total(q.m, E, q.sqrtkT, q.dm);
              cm = q.m;
            }
            double qce = o.a_s * field.evaluate_bins(q.r, Tag::s, L.g, L.fi) +
                         o.a_f * field.evaluate_bins(q.r, Tag::f, L.g, L.fi);
            double sb = 0.0;
            if (const ResolveBlock* b = lib.get(q.m, L.g))
              sb = b->D[L.kb];
            double qbv = qb_of(q.r, L.g, L.kb);
            pce = cst > 0.0 ? qce / cst + (pce - qce / cst) * std::exp(-cst * q.l) : pce + qce * q.l;
            pb = sb > 0.0 ? qbv / sb + (pb - qbv / sb) * std::exp(-sb * q.l) : pb + qbv * q.l;
            pb_at[jj] = pb;   // band flux at the near end of segment jj
          }
          const double kap = imgs[i].kap;
          const int64_t r0 = segs.empty() ? -1 : segs[0].r;
          const double ref = (o.phi_cv && r0 >= 0) ? o.phi_cv[static_cast<size_t>(r0) * NL + L.lane] / (4.0 * PI) : 0.0;
          sum[0] += kap * (pce - L.gk * pb);
          sum[1] += kap * L.gk * (pb - ref);
          // truncated controls
          for (int id = 0; id < nD; ++id) {
            const double d = o.depths[id];
            // segment containing depth d
            double at = 0.0;
            size_t jc = 0;
            while (jc < NS && at + segs[jc].l < d) {
              at += segs[jc].l;
              ++jc;
            }
            double pt;
            if (jc >= NS) {
              pt = 0.0;   // line shorter than d (vacuum): exact closure
              jc = NS;
            } else {
              int64_t rc = segs[jc].r;
              pt = (o.phi_cv && rc >= 0) ? o.phi_cv[static_cast<size_t>(rc) * NL + L.lane] / (4.0 * PI) : 0.0;
              // partial segment jc of length d - at
              const Seg& q = segs[jc];
              double lpart = d - at;
              if (q.m != MATERIAL_VOID && q.r >= 0 && lpart > 0.0) {
                double sb = 0.0;
                if (const ResolveBlock* b = lib.get(q.m, L.g))
                  sb = b->D[L.kb];
                double qbv = qb_of(q.r, L.g, L.kb);
                pt = sb > 0.0 ? qbv / sb + (pt - qbv / sb) * std::exp(-sb * lpart) : pt + qbv * lpart;
              }
            }
            for (size_t jj = jc; jj-- > 0;) {
              const Seg& q = segs[jj];
              if (q.m == MATERIAL_VOID || q.r < 0)
                continue;
              double sb = 0.0;
              if (const ResolveBlock* b = lib.get(q.m, L.g))
                sb = b->D[L.kb];
              double qbv = qb_of(q.r, L.g, L.kb);
              pt = sb > 0.0 ? qbv / sb + (pt - qbv / sb) * std::exp(-sb * q.l) : pt + qbv * q.l;
            }
            sum[2 + 2 * id] += kap * L.gk * (pb - pt);
            sum[3 + 2 * id] += kap * L.gk * (pt - ref);
          }
        }
      }
      const double f = 4.0 * PI / M / pz / static_cast<double>(o.n_z);
      double* a = acc.data() + static_cast<size_t>(iM) * stride;
      if (o.t_out)
        *o.t_out = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
      a[0] += std::abs(sum[0]) * f;
      a[1] += std::abs(sum[1]) * f;
      a[2] += std::abs(sum[0] + sum[1]) * f;
      a[3] += (sum[0] + sum[1]) * f;
      for (int id = 0; id < nD; ++id) {
        a[4 + 2 * id] += std::abs(sum[2 + 2 * id]) * f;
        a[5 + 2 * id] += std::abs(sum[3 + 2 * id]) * f;
      }
    }
  }
}


static double g_hyb_split_d1 = std::getenv("RMC_HYB_D1") ? std::atof(std::getenv("RMC_HYB_D1")) : 0.0;
static double g_hyb_split_p = std::getenv("RMC_HYB_P") ? std::atof(std::getenv("RMC_HYB_P")) : 1.0;
double hyb_split_d1() { return g_hyb_split_d1; }
double hyb_split_p() { return g_hyb_split_p; }
void set_hyb_split(double d1, double p)
{
  g_hyb_split_d1 = d1;
  g_hyb_split_p = p;
}

static void backward_residual_s_range(const FrozenField& field, const BackResOptions& o, int64_t i_lo,
  int64_t i_hi, const double* xs, const double* us, const double* Es, vector<double>& out);

LineOptions& lineopt()
{
  static LineOptions v;
  return v;
}

void stratified_directions_u(int J, double x1, double x2, double x3, vector<Direction>& out)
{
  // the spherical Fibonacci set of stratified_directions, rotated by Arvo's
  // method with the given uniforms (randomized QMC: uniform rotation)
  const double golden = PI * (3.0 - std::sqrt(5.0));
  out.resize(J);
  for (int j = 0; j < J; ++j) {
    double z = 1.0 - (2.0 * j + 1.0) / J;
    double rho = std::sqrt(std::max(0.0, 1.0 - z * z));
    out[j] = {rho * std::cos(golden * j), rho * std::sin(golden * j), z};
  }
  double theta = 2.0 * PI * x1, phi = 2.0 * PI * x2, z = x3;
  double c = std::cos(theta), sn = std::sin(theta);
  Direction v {std::cos(phi) * std::sqrt(z), std::sin(phi) * std::sqrt(z), std::sqrt(1 - z)};
  for (auto& d : out) {
    Direction a {c * d.x - sn * d.y, sn * d.x + c * d.y, d.z};
    double vd = v.dot(a);
    d = {2 * vd * v.x - a.x, 2 * vd * v.y - a.y, 2 * vd * v.z - a.z};
  }
}

void backward_residual_s(const FrozenField& field, const BackResOptions& o, int64_t n,
  const double* xs, const double* us, const double* Es, vector<double>& out)
{
  ProfScope prof_total(0);
  out.assign(static_cast<size_t>(4 * n), 0.0);
  // every state draws from its own streams (seeded by its index), so the
  // chunking and the thread count leave the result unchanged
  int nth = 1;
#ifdef _OPENMP
  nth = omp_get_max_threads();
#endif
  const int64_t nch = std::max<int64_t>(1, std::min<int64_t>(n, nth > 1 ? 8 * nth : 1));
#pragma omp parallel for schedule(dynamic, 1)
  for (int64_t c = 0; c < nch; ++c)
    backward_residual_s_range(field, o, n * c / nch, n * (c + 1) / nch, xs, us, Es, out);
}

static void backward_residual_s_range(const FrozenField& field, const BackResOptions& o, int64_t i_lo,
  int64_t i_hi, const double* xs, const double* us, const double* Es, vector<double>& out)
{
  const int64_t i_total = static_cast<int64_t>(out.size() / 4);
  const auto& lib = resolve_library(o.slot);
  const int G = lib.n_groups;
  const int64_t R = field.n_regions();
  vector<int> offset(G + 1, 0);
  for (int g = 0; g < G; ++g) {
    int L = 0;
    for (int m = 0; m < lib.n_mat; ++m)
      if (const ResolveBlock* b = lib.get(m, g))
        L = std::max(L, b->L);
    offset[g + 1] = offset[g] + L;
  }
  const int NL = offset[G];
  static thread_local XsProbe probe;
  CharacteristicTracer tracer(field);
  SegmentList chunk;
  vector<Direction> dirs;
  struct Img {
    double E, kap;
    int nuc;
    double dens, N;
  };
  vector<Img> imgs;
  struct HSeg {
    double l;
    int32_t m;
    int64_t r;
    double sqk, dm;
    Position p;
    Direction d;
  };
  vector<HSeg> hseg;
  const ConeTable& cone = cone_table();
  struct CFW {
    size_t k;
    double a, st, cum;
  };
  vector<CFW> cfw;
  if (cone.active() && !(o.hyb_d > 0.0))
    fatal_error("RMC cone: the correction is carried by the hybrid add-back only (hyb_d > 0).");
  // line integral of the cone correction C along the backward line (CE
  // transport at the incident energy E, one uniform point per fuel segment,
  // continued beyond depth d by a roulette-weighted trace): unbiased for
  // int_0^inf e^{-tau(s)} C(y(s), W(s), E) ds
  auto cone_line = [&](double E, uint64_t* sd, const Position& x0, const Direction& om) -> double {
    const bool cone_E = cone.on && E >= cone.E_lo && E < cone.E_hi;
    const int ib1 = cone.p1_bin(E);
    if (!cone_E && ib1 < 0)
      return 0.0;
    // the first-moment part is rouletted along the line: beyond 8 optical
    // depths it survives every 4 with probability 1/4 (weight w1)
    bool p1a = ib1 >= 0;
    double w1 = 1.0, nx1 = 8.0;
    double tau = 0.0, acc = 0.0, dn = 0.0;
    // CE totals at E by (material, sqrtkT, density): a pincell has two
    struct CS {
      int32_t m;
      double sk, dm, st;
    };
    CS cc[4];
    int ncc = 0;
    auto ctot = [&](int32_t m, double sk, double dm) {
      for (int q = 0; q < ncc; ++q)
        if (cc[q].m == m && cc[q].sk == sk && cc[q].dm == dm)
          return cc[q].st;
      const double v = probe.total(m, E, sk, dm);
      if (ncc < 4)
        cc[ncc++] = {m, sk, dm, v};
      return v;
    };
    double cst = 0.0;
    // fuel segments with weights l e^{-tau_start}; two points drawn in
    // proportion to them estimate sum_k e^{-tau_k} int_0^{l_k} e^{-S t} C dt
    // without bias (one cone evaluation each)
    cfw.clear();
    double Aw = 0.0;
    for (size_t k = 0; k < hseg.size(); ++k) {
      const HSeg& hq = hseg[k];
      if (hq.m == MATERIAL_VOID) {
        dn += hq.l;
        continue;
      }
      cst = ctot(hq.m, hq.sqk, hq.dm);
      if (p1a && hq.r >= 0 && hq.l > 0.0) {
        // the first-moment part is flat along a segment: integrated exactly
        const double c1 = cone.eval_p1_bin(-hq.d, ib1, hq.r);
        if (c1 != 0.0)
          acc += w1 * std::exp(-tau) * c1 * (cst > 0.0 ? -std::expm1(-cst * hq.l) / cst : hq.l);
      }
      if (cone_E && hq.m == cone.fuel_mat && hq.r >= 0 && hq.l > 0.0) {
        const double a = hq.l * std::exp(-tau);
        Aw += a;
        cfw.push_back({k, a, cst, Aw});
      }
      tau += cst * hq.l;
      dn += hq.l;
      while (p1a && tau >= nx1) {
        if (prn(sd) < 0.25) {
          w1 *= 4.0;
          nx1 += 4.0;
        } else {
          p1a = false;
        }
      }
      if (!p1a && !cone_E)
        return acc;
    }
    if (Aw > 0.0) {
      const int npick = 2;
      for (int q = 0; q < npick; ++q) {
        const double xq = prn(sd) * Aw;
        size_t lo = 0, hi = cfw.size() - 1;
        while (lo < hi) {
          const size_t mid = (lo + hi) / 2;
          if (cfw[mid].cum < xq)
            lo = mid + 1;
          else
            hi = mid;
        }
        const HSeg& hq = hseg[cfw[lo].k];
        const double t = prn(sd) * hq.l;
        const Position y = hq.p + t * hq.d;
        // hq.d is the backward direction; the emission travels along -hq.d
        acc += Aw / npick * std::exp(-cfw[lo].st * t) * cone.eval_cone(y, -hq.d, E, hq.r);
      }
    }
    // beyond depth d: continue with probability 1/8, then roulette every 4
    // optical depths with survival 1/4
    if ((cone_E || p1a) && prn(sd) < 0.125) {
      double w = 8.0, next = tau + 4.0;
      CharacteristicTracer tr2(*loaded_field);
      SegmentList ch;
      tr2.begin(x0, -om);
      double done = 0.0;
      bool alive = true;
      while (alive) {
        tr2.extend(64, ch);
        if (ch.size() == 0)
          break;
        for (int j = 0; j < ch.size() && alive; ++j) {
          double l = ch.length[j];
          double l0 = 0.0;
          if (done + l <= dn) {
            done += l;
            continue;
          }
          if (done < dn) {
            l0 = dn - done;
          }
          done += l;
          const int32_t m = ch.material[j];
          if (m == MATERIAL_VOID)
            continue;
          const double ls = l - l0;
          cst = ctot(m, ch.sqrtkT[j], ch.density_mult[j]);
          if (p1a && ch.region[j] >= 0 && ls > 0.0) {
            const double c1 = cone.eval_p1_bin(-ch.direction[j], ib1, ch.region[j]);
            if (c1 != 0.0)
              acc += w * w1 * std::exp(-tau) * c1 * (cst > 0.0 ? -std::expm1(-cst * ls) / cst : ls);
          }
          if (cone_E && m == cone.fuel_mat && ch.region[j] >= 0 && ls > 0.0) {
            const double tt = prn(sd) * ls;
            const Position y = ch.start[j] + (l0 + tt) * ch.direction[j];
            acc += w * ls * std::exp(-(tau + cst * tt)) * cone.eval_cone(y, -ch.direction[j], E, ch.region[j]);
          }
          tau += cst * ls;
          while (tau >= next && alive) {
            if (prn(sd) < 0.25) {
              w *= 4.0;
              next += 4.0;
            } else {
              alive = false;
            }
          }
        }
        if (ch.ends_in_vacuum)
          break;
      }
    }
    return acc;
  };
  vector<std::pair<double, const TabSeg*>> tab_h;
  struct StC {
    int32_t m;
    double sqk, dm, st;
  };
  vector<StC> st_cache;
  vector<double> qce_dir(R, 0.0);
  vector<int64_t> qce_stamp(R, -1);
  int64_t dir_stamp = 0;
  vector<double> qb_flat(static_cast<size_t>(R) * NL, -1.0);
  vector<double> dws, kgrid, kcdf;
  auto hyb_lin = [](double sg, double qv, double pin, double t, double ds, double dq, double dpin) {
    double e = std::exp(-sg * t);
    if (!(sg > 0.0))
      return dpin + dq * t - ds * (pin * t + 0.5 * qv * t * t);
    double om = -std::expm1(-sg * t);
    double dfs = -(qv / (sg * sg)) * om - t * (pin - qv / sg) * e;
    return e * dpin + om / sg * dq + dfs * ds;
  };
  // lane of an energy: (g, fi, kb, gk, lane) or false
  auto lane_of = [&](double E, int& g, int& fi, int& kb, double& gk, int& lane) {
    field.energy_bins(E, g, fi);
    if (g < 0 || fi < 0)
      return false;
    const ResolveBlock* bb = nullptr;
    for (int m = 0; m < lib.n_mat && !bb; ++m)
      bb = lib.get(m, g);
    if (!bb || bb->band.empty())
      return false;
    int jb = static_cast<int>(std::upper_bound(bb->edges.begin(), bb->edges.end(), E) - bb->edges.begin()) - 1;
    if (jb < 0 || jb >= bb->n)
      return false;
    kb = bb->band[jb];
    gk = 1.0 / (E * bb->band_mass[kb]);
    lane = offset[g] + kb;
    return true;
  };
  // elastic images of all nuclides of the material at x for (E', mu0)
  auto images = [&](const Material& mat, int32_t mx, double sqk, double dm, double Eo, double mu0) {
    ProfScope prof_img(2);
    imgs.clear();
    for (int j = 0; j < mat.nuclide_.size(); ++j) {
      int inuc = mat.nuclide_[j];
      probe.total(mx, Eo, sqk, dm);
      ElasticImage im = elastic_stationary(inuc, ChannelRegistry::elastic_kT(inuc, probe), Eo, mu0);
      if (!(im.density > 0.0))
        continue;
      probe.total(mx, im.E_in, sqk, dm);
      double kap = mat.atom_density(j, dm) * probe.micro_elastic(inuc) * im.density / (2.0 * PI);
      if (kap > 0.0)
        imgs.push_back({im.E_in, kap, inuc, im.density, mat.atom_density(j, dm)});
    }
  };
  auto pick = [&](uint64_t* s, double& ktot) -> int {
    ktot = 0.0;
    for (auto& im : imgs)
      ktot += im.kap;
    if (!(ktot > 0.0))
      return -1;
    double xi = prn(s) * ktot, acc = 0.0;
    for (size_t i = 0; i < imgs.size(); ++i) {
      acc += imgs[i].kap;
      if (xi < acc)
        return static_cast<int>(i);
    }
    return static_cast<int>(imgs.size()) - 1;
  };
  const LatticeModel& lm = lattice_model();
  const bool use_cv = lm.on && o.hyb_d > 0.0;
  struct NucK {
    int inuc, slot;
    double N, kT;
  };
  vector<NucK> nk;
  vector<Direction> gdirs;
  vector<double> line_vals;
  for (int64_t i = i_lo; i < i_hi; ++i) {
    uint64_t s = future_seed(static_cast<uint64_t>(i) * 7919ULL + 11, o.seed);
    // per-state line count and rotation of the line set (line_options):
    // both fixed before the state's own draws, so every line estimate keeps
    // its expectation
    const int Mi = (lineopt().count && lineopt().n == i_total) ? std::max(1, lineopt().count[i]) : o.M;
    const double* rot_i = (lineopt().rot && lineopt().n == i_total) ? lineopt().rot + 3 * i : nullptr;
    Position x {xs[3 * i], xs[3 * i + 1], xs[3 * i + 2]};
    Direction uo {us[3 * i], us[3 * i + 1], us[3 * i + 2]};
    const double Eo = Es[i];
    // the cone correction's own stream: the field part draws the same
    // numbers with the correction on or off
    uint64_t sc = future_seed(static_cast<uint64_t>(i) * 104729ULL + 17, o.seed ^ 0xC0FEC0FEULL);
    tracer.begin(x, uo);
    tracer.extend(1, chunk);
    if (chunk.size() == 0 || chunk.material[0] == MATERIAL_VOID || chunk.region[0] < 0)
      continue;
    const int32_t mx = chunk.material[0];
    const int64_t r0 = chunk.region[0];
    const double sqkx = chunk.sqrtkT[0], dmx = chunk.density_mult[0];
    const Material& mat = *model::materials[mx];
    // field term
    int go, fio;
    field.energy_bins(Eo, go, fio);
    double Qs = (go >= 0 && fio >= 0) ? field.evaluate_bins(r0, Tag::s, go, fio) : 0.0;
    double sampled = 0.0, addback = 0.0;
    // control variate of the line quadrature (lattice model), its lines'
    // sum and its independent mean
    double cv_lines = 0.0;
    nk.clear();
    if (use_cv) {
      probe.total(mx, Eo, sqkx, dmx);
      for (int j = 0; j < static_cast<int>(mat.nuclide_.size()); ++j) {
        const int inuc = mat.nuclide_[j];
        const int sl = lm.slot_of(inuc);
        if (sl < 0)
          continue;
        nk.push_back({inuc, sl, mat.atom_density(j, dmx), ChannelRegistry::elastic_kT(inuc, probe)});
      }
    }
    auto gfun = [&](const Direction& W) -> double {
      const double mu0 = std::clamp(W.dot(uo), -1.0, 1.0);
      double gv = 0.0;
      for (const NucK& q : nk) {
        ElasticImage im = elastic_stationary(q.inuc, q.kT, Eo, mu0);
        if (!(im.density > 0.0))
          continue;
        size_t ix;
        double fx;
        lm.locate(im.E_in, ix, fx);
        const double km = q.N * lm.at(lm.sel[q.slot], ix, fx) * im.density / (2.0 * PI);
        int g, fi, kb, lane;
        double gk;
        double ref = 0.0;
        if (lane_of(im.E_in, g, fi, kb, gk, lane) && o.phi_cv)
          ref = gk * o.phi_cv[static_cast<size_t>(r0) * NL + lane] / (4.0 * PI);
        gv += km * (o.a_s * lm.psi_at(x, W, im.E_in, ix, fx) - ref);
      }
      return gv;
    };
    // traced directions
    dirs.clear();
    dws.clear();
    if (o.mu_is > 0) {
      // resonance-following incident cosines: kappa_tot(mu) on mu_is bins
      // locates the image energies that sit on elastic resonances
      const int Jm = o.mu_is;
      kgrid.assign(Jm, 0.0);
      double ksum = 0.0;
      for (int j = 0; j < Jm; ++j) {
        images(mat, mx, sqkx, dmx, Eo, -1.0 + (j + 0.5) * 2.0 / Jm);
        double kt = 0.0;
        for (const auto& im : imgs)
          kt += im.kap;
        kgrid[j] = kt;
        ksum += kt;
      }
      kcdf.resize(Jm + 1);
      kcdf[0] = 0.0;
      for (int j = 0; j < Jm; ++j)
        kcdf[j + 1] = kcdf[j] + (ksum > 0.0 ? 0.5 * kgrid[j] / ksum : 0.0) + (ksum > 0.0 ? 0.5 : 1.0) / Jm;
      for (int i2 = 0; i2 < Mi; ++i2) {
        double xu = (i2 + prn(&s)) / Mi * kcdf[Jm];
        int j = static_cast<int>(std::upper_bound(kcdf.begin(), kcdf.end(), xu) - kcdf.begin()) - 1;
        j = std::clamp(j, 0, Jm - 1);
        double pj = (kcdf[j + 1] - kcdf[j]) / kcdf[Jm];
        double mu = -1.0 + (j + prn(&s)) * 2.0 / Jm;
        dirs.push_back(rotate_angle(uo, mu, nullptr, &s));
        dws.push_back(2.0 * PI / (pj * Jm / 2.0));     // 1 / (p(mu) / 2 pi)
      }
    } else {
      if (rot_i)
        stratified_directions_u(Mi, rot_i[0], rot_i[1], rot_i[2], dirs);
      else
        stratified_directions(Mi, &s, dirs);
      dws.assign(dirs.size(), 4.0 * PI);
    }
    // per-line contributions, for the line-noise estimate of the state
    line_vals.assign(dirs.size(), 0.0);
    for (size_t idir = 0; idir < dirs.size(); ++idir) {
      const Direction& om = dirs[idir];
      const double dw = dws[idir];
      struct LineRec {
        double& v;
        const double& smp;
        const double& cvl;
        double s0, c0, inv;
        ~LineRec() { v = (smp - s0) - (cvl - c0) * inv; }
      } line_rec {line_vals[idir], sampled, cv_lines, sampled, cv_lines, 1.0 / Mi};
      if (use_cv && !nk.empty()) {
        ProfScope prof_cv(13);
        cv_lines += gfun(om) * dw;
      }
      images(mat, mx, sqkx, dmx, Eo, std::clamp(om.dot(uo), -1.0, 1.0));
      double ktot;
      int ip = pick(&s, ktot);
      if (ip < 0)
        continue;
      if (o.hyb_d > 0.0) {
        // the geometry of the backward line is traced once per direction;
        // with hyb_all_images every elastic image of the material at x is
        // swept along it with its own energy and kernel weight, which
        // replaces the kernel-proportional label by its conditional mean
        const bool all_img = hyb_all_images();
        bool any = false;
        for (size_t ii = 0; ii < imgs.size() && !any; ++ii) {
          if (!all_img && static_cast<int>(ii) != ip)
            continue;
          const double Ei = imgs[ii].E;
          if (!(mx == o.hyb_skip_m && Ei >= o.hyb_skip_lo && Ei < o.hyb_skip_hi))
            any = true;
        }
        if (!any)
          continue;   // no hybrid control at these sites: nothing to add back
        // segments of the backward line to depth hyb_d, then the band lane
        // and its tangent-linear CE correction swept toward x from the flat
        // control at the far end
        hseg.clear();
        double dn = 0.0;
        bool stop = false;
        if (path_table().on) {
          path_table().gather(x, om, o.hyb_d, tab_h);
          for (const auto& t : tab_h)
            hseg.push_back({t.first, t.second->m, t.second->r, path_table().inst[t.second->inst].first,
                            path_table().inst[t.second->inst].second, Position {}, Direction {}});
          if (cone.active())
            fatal_error("RMC cone: the path table carries no positions; trace the lines.");
          stop = true;
        } else {
          tracer.begin(x, -om);
        }
        // split line: the part beyond the near depth d1 is swept only with
        // probability p_far (weight 1/p_far on its difference), exact for
        // any d1 and p_far
        const double hd1 = hyb_split_d1(), hpf = hyb_split_p();
        const bool split = hd1 > 0.0 && hd1 < o.hyb_d && hpf < 1.0 && !path_table().on;
        const bool far = !split || prn(&sc) < hpf;
        const double target = far ? o.hyb_d : hd1;
        ProfScope* prof_tr = new ProfScope(1);
        while (!stop && dn < target) {
          tracer.extend(64, chunk);
          if (chunk.size() == 0)
            break;
          for (int j = 0; j < chunk.size(); ++j) {
            double l = std::min(chunk.length[j], target - dn);
            hseg.push_back({l, chunk.material[j], chunk.region[j], chunk.sqrtkT[j], chunk.density_mult[j],
                            chunk.start[j], chunk.direction[j]});
            dn += l;
            if (dn >= target) {
              stop = true;
              break;
            }
          }
          if (chunk.ends_in_vacuum)
            break;
        }
        delete prof_tr;
        // the near part: segments within d1, the last one cut at d1
        size_t k1 = hseg.size();
        double l1 = hseg.empty() ? 0.0 : hseg.back().l;
        if (split && far) {
          double cum = 0.0;
          for (size_t k = 0; k < hseg.size(); ++k) {
            if (cum + hseg[k].l >= hd1) {
              k1 = k + 1;
              l1 = hd1 - cum;
              break;
            }
            cum += hseg[k].l;
          }
        }
        if (hseg.empty())
          continue;
        ProfScope prof_sw(3);
        for (size_t ii = 0; ii < imgs.size(); ++ii) {
          if (!all_img && static_cast<int>(ii) != ip)
            continue;
          const double E = imgs[ii].E;
          const double wk = all_img ? imgs[ii].kap : ktot;
          if (mx == o.hyb_skip_m && E >= o.hyb_skip_lo && E < o.hyb_skip_hi)
            continue;
          int g, fi, kb, lane;
          double gk;
          if (!lane_of(E, g, fi, kb, gk, lane))
            continue;
          auto line_value = [&](size_t nseg, double lastl) -> double {
            const HSeg& hf = hseg[nseg - 1];
            double ph = (hf.m != MATERIAL_VOID && hf.r >= 0 && o.phi_cv)
                          ? o.phi_cv[static_cast<size_t>(hf.r) * NL + lane] / (4.0 * PI) : 0.0;
            double dph = 0.0, pcx = -1e300;
            // per-direction caches (the energy is fixed along the line): CE
            // totals by cell instance, CE emission by region; band emission by
            // (region, lane) for the whole call
            ++dir_stamp;
            st_cache.clear();
            if (prof().on) {
              prof().n[9] += static_cast<long>(nseg);
              prof().t[9] += 1.0;
            }
            for (size_t k = nseg; k-- > 0;) {
              HSeg hq = hseg[k];
              if (k + 1 == nseg)
                hq.l = lastl;
              if (!(hq.l > 0.0) || hq.m == MATERIAL_VOID || hq.r < 0)
                continue;
              double sb2 = 0.0;
              if (const ResolveBlock* b = lib.get(hq.m, g))
                sb2 = b->D[kb];
              const size_t qi = static_cast<size_t>(hq.r) * NL + lane;
              double qb2 = qb_flat[qi];
              if (!(qb2 >= 0.0)) {
                qb2 = 0.0;
                if (const ResolveBlock* b = lib.get(field.region_material(hq.r), g)) {
                  for (int y = 0; y < 2; ++y) {
                    auto it = lib.source.find(ResolveLibrary::source_key(hq.r, y, g));
                    if (it == lib.source.end())
                      continue;
                    double amp = y == 0 ? o.a_s : o.a_f;
                    qb2 += amp * field.emission(hq.r, static_cast<Tag>(y), g) *
                           std::max(0.0, it->second[kb] * std::sqrt(b->band_mass[kb])) / (4.0 * PI);
                  }
                }
                qb_flat[qi] = qb2;
              }
              if (o.hyb_t1) {
                double cst = -1.0;
                for (const auto& c : st_cache)
                  if (c.m == hq.m && c.sqk == hq.sqk && c.dm == hq.dm) {
                    cst = c.st;
                    break;
                  }
                if (cst < 0.0) {
                  if (prof().on)
                    ++prof().n[10];
                  cst = probe.total(hq.m, E, hq.sqk, hq.dm);
                  st_cache.push_back({hq.m, hq.sqk, hq.dm, cst});
                }
                if (qce_stamp[hq.r] != dir_stamp) {
                  if (prof().on)
                    ++prof().n[11];
                  qce_stamp[hq.r] = dir_stamp;
                  qce_dir[hq.r] = o.a_s * field.evaluate_bins(hq.r, Tag::s, g, fi) +
                                  o.a_f * field.evaluate_bins(hq.r, Tag::f, g, fi);
                }
                if (hyb_ce_mode()) {
                  if (pcx < -1e299)
                    pcx = gk * ph;
                  pcx = cst > 0.0 ? (qce_dir[hq.r]) / cst + (pcx - (qce_dir[hq.r]) / cst) * std::exp(-cst * hq.l)
                                  : pcx + (qce_dir[hq.r]) * hq.l;
                } else if (sb2 > 0.0) {
                  // hyb_lin with its two exponentials from one expm1, shared
                  // with the band flux update below
                  const double em = std::expm1(-sb2 * hq.l);
                  const double e = 1.0 + em, om = -em;
                  const double qv = gk * qb2, pin = gk * ph, ds = cst - sb2, dq = qce_dir[hq.r] - gk * qb2;
                  const double dfs = -(qv / (sb2 * sb2)) * om - hq.l * (pin - qv / sb2) * e;
                  dph = e * dph + om / sb2 * dq + dfs * ds;
                  ph = qb2 / sb2 + (ph - qb2 / sb2) * e;
                  continue;
                } else {
                  dph = hyb_lin(sb2, gk * qb2, gk * ph, hq.l, cst - sb2, qce_dir[hq.r] - gk * qb2, dph);
                }
              }
              ph = sb2 > 0.0 ? qb2 / sb2 + (ph - qb2 / sb2) * std::exp(-sb2 * hq.l) : ph + qb2 * hq.l;
            }
            if (hyb_ce_mode()) dph = (pcx > -1e299 ? pcx : gk * ph) - gk * ph;
            return gk * ph + (o.hyb_t1 ? dph : 0.0);
          };
          double lv = line_value(k1, l1);
          if (split && far)
            lv += (line_value(hseg.size(), hseg.back().l) - lv) / hpf;
          const double ref = o.phi_cv ? gk * o.phi_cv[static_cast<size_t>(r0) * NL + lane] / (4.0 * PI) : 0.0;
          sampled += wk * (lv - ref) * dw / Mi;
          if (cone.active()) {
            ProfScope prof_cn(12);
            sampled += wk * o.a_s * cone_line(E, &sc, x, om) * dw / Mi;
          }
        }
        continue;
      }
      const double E = imgs[ip].E;
      int g, fi, kb, lane;
      double gk;
      if (!lane_of(E, g, fi, kb, gk, lane))
        continue;
      if (mx == o.hyb_skip_m && E >= o.hyb_skip_lo && E < o.hyb_skip_hi)
        continue;   // carve-out: the forward rays emit CE - control for these
      double Tce = 1.0, wrr = 1.0, tau_b = 0.0, next_cp = o.rr_tau, pce = 0.0;
      int32_t cm = -2;
      double cst = 0.0;
      bool alive = true;
      double done = 0.0;
      tracer.begin(x, -om);
      while (alive && done < o.dead_max) {
        tracer.extend(64, chunk);
        if (chunk.size() == 0)
          break;
        for (int j = 0; j < chunk.size() && alive; ++j) {
          const double l = chunk.length[j];
          const int32_t m = chunk.material[j];
          const int64_t r = chunk.region[j];
          done += l;
          if (m == MATERIAL_VOID || r < 0)
            continue;
          if (m != cm) {
            cst = probe.total(m, E, chunk.sqrtkT[j], chunk.density_mult[j]);
            cm = m;
          }
          const ResolveBlock* b = lib.get(m, g);
          const double sb = b ? b->D[kb] : 0.0;
          const double qce = o.a_s * field.evaluate_bins(r, Tag::s, g, fi) +
                             o.a_f * field.evaluate_bins(r, Tag::f, g, fi);
          const double ece = std::exp(-cst * l);
          pce += wrr * Tce * (cst > 0.0 ? qce * (1.0 - ece) / cst : qce * l);
          Tce *= ece;
          tau_b += sb * l;
          while (tau_b >= next_cp && alive) {
            const double cb = o.phi_cv ? gk * o.phi_cv[static_cast<size_t>(r) * NL + lane] / (4.0 * PI) : 0.0;
            if (prn(&s) < o.rr_p) {
              pce += wrr * Tce * cb * (1.0 - 1.0 / o.rr_p);
              wrr /= o.rr_p;
              next_cp += o.rr_tau;
            } else {
              pce += wrr * Tce * cb;
              alive = false;
            }
          }
        }
        if (chunk.ends_in_vacuum)
          break;
      }
      const double ref = o.phi_cv ? gk * o.phi_cv[static_cast<size_t>(r0) * NL + lane] / (4.0 * PI) : 0.0;
      sampled += ktot * (pce - ref) * dw / Mi;
    }
    // add-back K_el phi~ at z: the control is isotropic and flat in the
    // region, so the integrand depends on mu = Omega . Omega' only:
    // int dOmega = 2 pi int dmu, by J stratified cosines, all nuclides
    if (use_cv && !nk.empty()) {
      ProfScope prof_cv(13);
      double gm = 0.0;
      stratified_directions(lm.Mg, &sc, gdirs);
      for (const Direction& W : gdirs)
        gm += gfun(W);
      sampled += -cv_lines / Mi + 4.0 * PI * gm / gdirs.size();
      static FILE* gfp = std::getenv("RMC_CV_GOUT") ? std::fopen(std::getenv("RMC_CV_GOUT"), "w") : nullptr;
      if (gfp)
        std::fprintf(gfp, "%lld %.9e\n", static_cast<long long>(i), 4.0 * PI * gm / gdirs.size());
    }
    if (lineopt().var_out && lineopt().n == i_total && line_vals.size() > 1) {
      double mlv = 0.0;
      for (double v : line_vals)
        mlv += v;
      mlv /= line_vals.size();
      double ss = 0.0;
      for (double v : line_vals)
        ss += (v - mlv) * (v - mlv);
      // variance of the sum of the line contributions (the state's line mean)
      lineopt().var_out[i] = ss * line_vals.size() / (line_vals.size() - 1.0);
    }
    if (o.hyb_d > 0.0) {
      // the cone correction's own term at the state: - a_s C(z)
      if (cone.active())
        sampled -= o.a_s * cone.eval(x, uo, Eo, r0);
      out[4 * i + 1] = sampled;
      out[4 * i] = sampled;
      continue;
    }
    if (o.phi_cv && o.J > 0) {
      const double u0 = prn(&s);
      for (int j = 0; j < o.J; ++j) {
        const double mu = -1.0 + 2.0 * (j + u0) / o.J;
        images(mat, mx, sqkx, dmx, Eo, mu);
        for (const Img& im : imgs) {
          int g, fi, kb, lane;
          double gk;
          if (!lane_of(im.E, g, fi, kb, gk, lane))
            continue;
          addback += im.kap * gk * o.phi_cv[static_cast<size_t>(r0) * NL + lane] / (4.0 * PI) *
                     2.0 * PI * 2.0 / o.J;
        }
      }
    }
    double* q = out.data() + 4 * i;
    q[1] = sampled;
    q[2] = addback;
    q[3] = -o.b_s * Qs;
    q[0] = q[1] + q[2] + q[3];
  }
}

void incident_nearpart(const FrozenField& field, const BackResOptions& o, int64_t n,
  const double* xs, const double* us, const double* Es, int reflect, vector<double>& out)
{
  const auto& lib = resolve_library(o.slot);
  const int G = lib.n_groups;
  const int64_t R = field.n_regions();
  vector<int> offset(G + 1, 0);
  for (int g = 0; g < G; ++g) {
    int L = 0;
    for (int m = 0; m < lib.n_mat; ++m)
      if (const ResolveBlock* b = lib.get(m, g))
        L = std::max(L, b->L);
    offset[g + 1] = offset[g] + L;
  }
  const int NL = offset[G];
  constexpr int NO = 19;
  out.assign(static_cast<size_t>(NO * n), 0.0);
  static ChannelRegistry reg_all(true);
  static thread_local XsProbe probe;
  CharacteristicTracer tracer(field);
  SegmentList chunk;
  struct HSeg {
    double l;
    int32_t m;
    int64_t r;
    double sqk, dm;
    Position p;
    Direction d;
  };
  vector<HSeg> hseg;
  if (cone_table().active())
    fatal_error("RMC cone: incident_nearpart does not carry the cone correction.");
  vector<std::pair<double, const TabSeg*>> tab_h;
  vector<double> qb_flat(static_cast<size_t>(R) * NL, -1.0);
  auto hyb_lin = [](double sg, double qv, double pin, double t, double ds, double dq, double dpin) {
    double e = std::exp(-sg * t);
    if (!(sg > 0.0))
      return dpin + dq * t - ds * (pin * t + 0.5 * qv * t * t);
    double om = -std::expm1(-sg * t);
    double dfs = -(qv / (sg * sg)) * om - t * (pin - qv / sg) * e;
    return e * dpin + om / sg * dq + dfs * ds;
  };
  auto lane_of = [&](double E, int& g, int& fi, int& kb, double& gk, int& lane) {
    field.energy_bins(E, g, fi);
    if (g < 0 || fi < 0)
      return false;
    const ResolveBlock* bb = nullptr;
    for (int m = 0; m < lib.n_mat && !bb; ++m)
      bb = lib.get(m, g);
    if (!bb || bb->band.empty())
      return false;
    int jb = static_cast<int>(std::upper_bound(bb->edges.begin(), bb->edges.end(), E) - bb->edges.begin()) - 1;
    if (jb < 0 || jb >= bb->n)
      return false;
    kb = bb->band[jb];
    gk = 1.0 / (E * bb->band_mass[kb]);
    lane = offset[g] + kb;
    return true;
  };
  // near-part integrand at (x, E, incident om) in region r0 of material mx
  auto near_A = [&](const Position& x, const Direction& om, double E, int32_t mx, int64_t r0) -> double {
    int g, fi, kb, lane;
    double gk;
    if (!lane_of(E, g, fi, kb, gk, lane))
      return 0.0;
    if (mx == o.hyb_skip_m && E >= o.hyb_skip_lo && E < o.hyb_skip_hi)
      return 0.0;   // no hybrid control here: the rays carry the whole difference
    hseg.clear();
    double dn = 0.0;
    bool stop = false;
    if (path_table().on) {
      path_table().gather(x, om, o.hyb_d, tab_h);
      for (const auto& t : tab_h)
        hseg.push_back({t.first, t.second->m, t.second->r, path_table().inst[t.second->inst].first,
                        path_table().inst[t.second->inst].second});
      stop = true;
    } else {
      tracer.begin(x, -om);
    }
    while (!stop && dn < o.hyb_d) {
      tracer.extend(64, chunk);
      if (chunk.size() == 0)
        break;
      for (int j = 0; j < chunk.size(); ++j) {
        double l = std::min(chunk.length[j], o.hyb_d - dn);
        hseg.push_back({l, chunk.material[j], chunk.region[j], chunk.sqrtkT[j], chunk.density_mult[j]});
        dn += l;
        if (dn >= o.hyb_d) {
          stop = true;
          break;
        }
      }
      if (chunk.ends_in_vacuum)
        break;
    }
    if (hseg.empty())
      return 0.0;
    const HSeg& hf = hseg.back();
    double ph = (hf.m != MATERIAL_VOID && hf.r >= 0 && o.phi_cv)
                  ? o.phi_cv[static_cast<size_t>(hf.r) * NL + lane] / (4.0 * PI) : 0.0;
    double dph = 0.0, pcx = -1e300;
    for (size_t k = hseg.size(); k-- > 0;) {
      const HSeg& hq = hseg[k];
      if (!(hq.l > 0.0) || hq.m == MATERIAL_VOID || hq.r < 0)
        continue;
      double sb2 = 0.0;
      if (const ResolveBlock* b = lib.get(hq.m, g))
        sb2 = b->D[kb];
      const size_t qi = static_cast<size_t>(hq.r) * NL + lane;
      double qb2 = qb_flat[qi];
      if (!(qb2 >= 0.0)) {
        qb2 = 0.0;
        if (const ResolveBlock* b = lib.get(field.region_material(hq.r), g)) {
          for (int y = 0; y < 2; ++y) {
            auto it = lib.source.find(ResolveLibrary::source_key(hq.r, y, g));
            if (it == lib.source.end())
              continue;
            double amp = y == 0 ? o.a_s : o.a_f;
            qb2 += amp * field.emission(hq.r, static_cast<Tag>(y), g) *
                   std::max(0.0, it->second[kb] * std::sqrt(b->band_mass[kb])) / (4.0 * PI);
          }
        }
        qb_flat[qi] = qb2;
      }
      if (o.hyb_t1) {
        double cst = probe.total(hq.m, E, hq.sqk, hq.dm);
        double qce = o.a_s * field.evaluate_bins(hq.r, Tag::s, g, fi) +
                     o.a_f * field.evaluate_bins(hq.r, Tag::f, g, fi);
        { if (hyb_ce_mode()) { if (pcx < -1e299) pcx = gk * ph; pcx = cst > 0.0 ? (qce) / cst + (pcx - (qce) / cst) * std::exp(-cst * hq.l) : pcx + (qce) * hq.l; } else dph = hyb_lin(sb2, gk * qb2, gk * ph, hq.l, cst - sb2, qce - gk * qb2, dph); }
      }
      ph = sb2 > 0.0 ? qb2 / sb2 + (ph - qb2 / sb2) * std::exp(-sb2 * hq.l) : ph + qb2 * hq.l;
    }
    if (hyb_ce_mode()) dph = (pcx > -1e299 ? pcx : gk * ph) - gk * ph;
    const double ref = o.phi_cv ? gk * o.phi_cv[static_cast<size_t>(r0) * NL + lane] / (4.0 * PI) : 0.0;
    return gk * ph + (o.hyb_t1 ? dph : 0.0) - ref;
  };
  // rotation of v about the unit axis k by angle th (Rodrigues)
  auto rot = [](const Direction& v, const Direction& k, double th) {
    double c = std::cos(th), s = std::sin(th), kv = k.dot(v);
    Direction kx {k.y * v.z - k.z * v.y, k.z * v.x - k.x * v.z, k.x * v.y - k.y * v.x};
    Direction r {v.x * c + kx.x * s + k.x * kv * (1.0 - c), v.y * c + kx.y * s + k.y * kv * (1.0 - c),
                 v.z * c + kx.z * s + k.z * kv * (1.0 - c)};
    double nr = std::sqrt(r.dot(r));
    return Direction {r.x / nr, r.y / nr, r.z / nr};
  };
  auto sigma_el = [&](const Material& mat, double dm) {
    double se = 0.0;
    for (int j = 0; j < mat.nuclide_.size(); ++j)
      se += mat.atom_density(j, dm) * probe.micro_elastic(mat.nuclide_[j]);
    return se;
  };
  const int M = std::max(1, o.M);
  const bool chord = o.chord_alpha >= 0.0;
  // distance from x to the boundary of region r along d (reflections
  // followed), at most chord_max
  auto run_len = [&](const Position& p, const Direction& d, int64_t r) {
    tracer.begin(p, d);
    double t = 0.0;
    while (t < o.chord_max) {
      tracer.extend(64, chunk);
      if (chunk.size() == 0)
        break;
      for (int j = 0; j < chunk.size(); ++j) {
        if (chunk.region[j] != r)
          return t;
        t += chunk.length[j];
        if (t >= o.chord_max)
          return o.chord_max;
      }
      if (chunk.ends_in_vacuum)
        break;
    }
    return std::min(t, o.chord_max);
  };
  // band cross section of the lane of E in material m
  auto sig_lane = [&](double E, int32_t m) {
    int g, fi, kb, lane;
    double gk;
    if (!lane_of(E, g, fi, kb, gk, lane))
      return 0.0;
    const ResolveBlock* b = lib.get(m, g);
    return b ? b->D[kb] : 0.0;
  };
  // chord length times the position density along the chord at x for the
  // incident direction d: L p_t, p_t = (1 - a) sig e^{-sig t}/(1 - e^{-sig L}) + a / L
  auto chord_lp = [&](const Position& p, const Direction& d, int64_t r, double sig) {
    double tu = run_len(p, Direction {-d.x, -d.y, -d.z}, r);
    double td = run_len(p, d, r);
    double L = tu + td;
    if (!(L > 0.0))
      return 0.0;
    const double a = o.chord_alpha;
    double pe = 1.0 / L;
    if (sig * L > 1e-8)
      pe = sig * std::exp(-sig * tu) / (-std::expm1(-sig * L));
    return L * ((1.0 - a) * pe + a / L);
  };
  for (int64_t i = 0; i < n; ++i) {
    uint64_t s = future_seed(static_cast<uint64_t>(i) * 7919ULL + 13, o.seed);
    Position x {xs[3 * i], xs[3 * i + 1], xs[3 * i + 2]};
    Direction ui {us[3 * i], us[3 * i + 1], us[3 * i + 2]};
    const double E = Es[i];
    double* q = out.data() + NO * i;
    if (chord) {
      // the chord through the uniform point x along ui within its region,
      // and the incident position on it with density p_t from the upstream end
      tracer.begin(x, ui);
      tracer.extend(1, chunk);
      if (chunk.size() == 0 || chunk.material[0] == MATERIAL_VOID || chunk.region[0] < 0)
        continue;
      const int64_t ry = chunk.region[0];
      const double sig = sig_lane(E, chunk.material[0]);
      double tu = run_len(x, Direction {-ui.x, -ui.y, -ui.z}, ry);
      double td = run_len(x, ui, ry);
      double L = tu + td;
      if (!(L > 0.0))
        continue;
      double t;
      if (prn(&s) < o.chord_alpha || !(sig * L > 1e-8)) {
        t = L * prn(&s);
      } else {
        double xi = prn(&s);
        t = -std::log1p(xi * std::expm1(-sig * L)) / sig;
      }
      // walk from x by |t - tu| along the chord (forward or backward; the
      // tracer follows reflections and returns each segment's direction)
      double dt = t - tu;
      Direction dd = dt >= 0.0 ? ui : Direction {-ui.x, -ui.y, -ui.z};
      double rem = std::abs(dt);
      Position pcur = x;
      Direction dcur = dd;
      bool okm = rem <= 0.0;
      if (!okm) {
        tracer.begin(x, dd);
        while (!okm) {
          tracer.extend(64, chunk);
          if (chunk.size() == 0)
            break;
          for (int j = 0; j < chunk.size(); ++j) {
            dcur = chunk.direction[j];
            if (chunk.length[j] >= rem) {
              pcur = chunk.start[j] + rem * dcur;
              okm = true;
              break;
            }
            rem -= chunk.length[j];
          }
          if (chunk.ends_in_vacuum)
            break;
        }
      }
      if (!okm)
        continue;
      x = pcur;
      ui = dt >= 0.0 ? dcur : Direction {-dcur.x, -dcur.y, -dcur.z};
      q[14] = x.x; q[15] = x.y; q[16] = x.z;
    }
    tracer.begin(x, ui);
    tracer.extend(1, chunk);
    if (chunk.size() == 0 || chunk.material[0] == MATERIAL_VOID || chunk.region[0] < 0)
      continue;
    const int32_t mx = chunk.material[0];
    const int64_t r0 = chunk.region[0];
    const double sqkx = chunk.sqrtkT[0], dmx = chunk.density_mult[0];
    const Material& mat = *model::materials[mx];
    probe.total(mx, E, sqkx, dmx);
    const double sel1 = sigma_el(mat, dmx);
    auto smp = sample_sampler_route(reg_all, Tag::s, ui, probe, &s);
    if (!(smp.production > 0.0))
      continue;
    const Direction uo = smp.u;
    const double Eo = smp.E;
    const double mu0 = std::clamp(ui.dot(uo), -1.0, 1.0);
    q[0] = Eo;
    q[1] = uo.x; q[2] = uo.y; q[3] = uo.z;
    q[4] = smp.production;
    q[10] = sel1;
    // rotations about Omega' (random offset): same mu0, same E
    const double ph0 = 2.0 * PI * prn(&s);
    double Abar = 0.0;
    double lp1 = 0.0;
    const double sig1 = chord ? sig_lane(E, mx) : 0.0;
    for (int m = 0; m < M; ++m) {
      double th = ph0 + 2.0 * PI * m / M;
      Direction om = rot(ui, uo, th);
      double A = near_A(x, om, E, mx, r0);
      Abar += A / M;
      if (chord)
        lp1 += chord_lp(x, om, r0, sig1);
    }
    q[17] = lp1;
    q[5] = near_A(x, ui, E, mx, r0);
    q[6] = Abar;
    q[13] = 1.0;
    if (!reflect || smp.kind != ChannelKind::elastic || smp.i_nuclide < 0)
      continue;
    // reflected incident direction at the elastic image energy of (E', -mu0)
    int jn = -1;
    for (int j = 0; j < mat.nuclide_.size(); ++j)
      if (mat.nuclide_[j] == smp.i_nuclide)
        jn = j;
    if (jn < 0)
      continue;
    probe.total(mx, Eo, sqkx, dmx);
    const double kT = ChannelRegistry::elastic_kT(smp.i_nuclide, probe);
    ElasticImage im1 = elastic_stationary(smp.i_nuclide, kT, Eo, mu0);
    ElasticImage im2 = elastic_stationary(smp.i_nuclide, kT, Eo, -mu0);
    if (!(im1.density > 0.0))
      continue;
    probe.total(mx, im1.E_in, sqkx, dmx);
    q[7] = mat.atom_density(jn, dmx) * probe.micro_elastic(smp.i_nuclide) * im1.density / (2.0 * PI);
    if (!(im2.density > 0.0))
      continue;
    probe.total(mx, im2.E_in, sqkx, dmx);
    q[8] = mat.atom_density(jn, dmx) * probe.micro_elastic(smp.i_nuclide) * im2.density / (2.0 * PI);
    q[9] = im2.E_in;
    q[11] = sigma_el(mat, dmx);
    Direction ur {ui.x - 2.0 * mu0 * uo.x, ui.y - 2.0 * mu0 * uo.y, ui.z - 2.0 * mu0 * uo.z};
    double nr = std::sqrt(ur.dot(ur));
    ur = Direction {ur.x / nr, ur.y / nr, ur.z / nr};
    double Ar = 0.0;
    double lp2 = 0.0;
    const double sig2 = chord ? sig_lane(im2.E_in, mx) : 0.0;
    for (int m = 0; m < M; ++m) {
      double th = ph0 + 2.0 * PI * m / M;
      Direction om = rot(ur, uo, th);
      Ar += near_A(x, om, im2.E_in, mx, r0) / M;
      if (chord)
        lp2 += chord_lp(x, om, r0, sig2);
    }
    q[12] = Ar;
    q[18] = lp2;
  }
}


namespace {
// Real orthonormal spherical harmonics up to order 2 at direction u
inline int sh_eval(int order, Direction u, double* Y)
{
  if (order < 0)
    return 0;
  Y[0] = 0.28209479177387814;
  if (order == 0)
    return 1;
  const double c1 = 0.4886025119029199;
  Y[1] = c1 * u.y;
  Y[2] = c1 * u.z;
  Y[3] = c1 * u.x;
  if (order == 1)
    return 4;
  const double c2 = 1.0925484305920792, c20 = 0.31539156525252005, c22 = 0.5462742152960396;
  Y[4] = c2 * u.x * u.y;
  Y[5] = c2 * u.y * u.z;
  Y[6] = c20 * (3.0 * u.z * u.z - 1.0);
  Y[7] = c2 * u.x * u.z;
  Y[8] = c22 * (u.x * u.x - u.y * u.y);
  return 9;
}
} // namespace

static double td_acc[32];  // transient diagnostic; [20..24] band_ray_t2p timers
void band_ray_t2p(const FrozenField& field, const BandT2POptions& o, LongRayPoints& out,
  vector<double>& Hmom, double& dead_out)
{
  out.clear();
  static ChannelRegistry reg_all(true);
  static thread_local XsProbe probe;
  const auto& lib = resolve_library(o.slot);
  const int G = lib.n_groups;
  const int64_t R = field.n_regions();
  vector<int> offset(G + 1, 0);
  for (int g = 0; g < G; ++g) {
    int L = 0;
    for (int m = 0; m < lib.n_mat; ++m)
      if (const ResolveBlock* b = lib.get(m, g))
        L = std::max(L, b->L);
    offset[g + 1] = offset[g] + L;
  }
  const int NL = offset[G];
  vector<double> q(static_cast<size_t>(R) * NL, 0.0);
  for (int64_t r = 0; r < R; ++r) {
    int32_t m = field.region_material(r);
    if (m < 0)
      continue;
    for (int g = 0; g < G; ++g) {
      const ResolveBlock* b = lib.get(m, g);
      if (!b)
        continue;
      for (int y = 0; y < 2; ++y) {
        auto it = lib.source.find(ResolveLibrary::source_key(r, y, g));
        if (it == lib.source.end())
          continue;
        double amp = y == 0 ? o.a_s : o.a_f;
        double Q = amp * field.emission(r, static_cast<Tag>(y), g);
        for (int k = 0; k < b->L; ++k)
          q[static_cast<size_t>(r) * NL + offset[g] + k] +=
            Q * std::max(0.0, it->second[k] * std::sqrt(b->band_mass[k])) / (4.0 * PI);
      }
    }
  }
  vector<double> sig(static_cast<size_t>(lib.n_mat) * NL, 0.0);
  double smin = INFTY;
  for (int m = 0; m < lib.n_mat; ++m)
    for (int g = 0; g < G; ++g)
      if (const ResolveBlock* b = lib.get(m, g))
        for (int k = 0; k < b->L; ++k) {
          sig[static_cast<size_t>(m) * NL + offset[g] + k] = b->D[k];
          if (b->D[k] > 0.0)
            smin = std::min(smin, b->D[k]);
        }
  const double dead = std::min(o.dead_max, o.tau_dead / smin);
  dead_out = dead;
  // band energy structure: per lane its bins (lethargy), per group the union
  // grid and the lane of every bin (energy -> lane)
  vector<vector<double>> b_lo(NL), b_du(NL), b_cdf(NL);
  vector<vector<double>> g_edges(G);
  vector<vector<int>> g_lane(G);
  for (int g = 0; g < G; ++g) {
    const ResolveBlock* bb = nullptr;
    for (int m = 0; m < lib.n_mat && !bb; ++m)
      bb = lib.get(m, g);
    if (!bb || bb->band.empty())
      continue;
    g_edges[g] = bb->edges;
    for (int j = 0; j < bb->n; ++j) {
      int i = offset[g] + bb->band[j];
      g_lane[g].push_back(i);
      double u0 = std::log(bb->edges[j]), du = std::log(bb->edges[j + 1]) - u0;
      b_lo[i].push_back(u0);
      b_du[i].push_back(du);
      b_cdf[i].push_back((b_cdf[i].empty() ? 0.0 : b_cdf[i].back()) + du);
    }
  }
  auto lane_of = [&](double E) -> int {
    for (int g = 0; g < G; ++g) {
      const auto& e = g_edges[g];
      if (e.empty() || E < e.front() || E >= e.back())
        continue;
      size_t j = std::upper_bound(e.begin(), e.end(), E) - e.begin() - 1;
      return g_lane[g][j];
    }
    return -1;
  };
  // the band's within-band energy density (per unit energy): flat in lethargy
  auto g_of = [&](int i, double E) { return 1.0 / (E * b_cdf[i].back()); };

  const int nmom = o.h_order >= 0 ? (o.h_order + 1) * (o.h_order + 1) : 0;
  const int ntal = o.h_tally >= 0 ? (o.h_tally + 1) * (o.h_tally + 1) : 0;
  const bool fine = o.h_pitch > 0.0 && o.h_map;
  const int NC = o.h_nclass;
  // moments [ncell, NC, ntal], then the track length of every subcell [ncell]
  const size_t HL = static_cast<size_t>(o.h_ncell) * NC * ntal;
  Hmom.assign(ntal > 0 && fine ? HL + o.h_ncell : 0, 0.0);
  const Position lo = field.box_lower_left(), hi = field.box_upper_right();
  const double vbox = (hi.x - lo.x) * (hi.y - lo.y) * (hi.z - lo.z);
  const int n_or = o.pair ? 2 : 1;
  const double Cray = 4.0 * PI * vbox / (o.active * static_cast<double>(o.n_rays) * n_or);
  CharacteristicTracer tracer(field);
  SegmentList chunk;
  struct Seg {
    double l;
    int32_t m;
    int64_t r;
    double sqrtkT, dm;
    Position start;
    Direction dir;
    bool scored;
    int64_t cell;
  };
  vector<Seg> segs, raw;
  vector<double> psi(NL);
  // per scored piece: entering fluxes of both orientations, references
  vector<int64_t> sidx;
  vector<float> pin[2];
  vector<double> facv[2];
  vector<double> Mseg, mk;
  double Y[9], Yt[9];
  for (int64_t n = 0; n < o.n_rays; ++n) {
    uint64_t s = future_seed(static_cast<uint64_t>(n) * 7919ULL + 29, o.seed);
    Position x;
    for (int j = 0; j < 3; ++j)
      x[j] = lo[j] + (hi[j] - lo[j]) * prn(&s);
    Direction u = isotropic(&s);
    // trace [0, dead + active (+ dead)]; split at the scored part's ends
    double tm0 = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    raw.clear();
    tracer.begin(x, u);
    double done = 0.0;
    const double b1 = dead, b2 = dead + o.active;
    const double total = o.pair ? 2.0 * dead + o.active : dead + o.active;
    while (done < total) {
      tracer.extend(64, chunk);
      if (chunk.size() == 0)
        break;
      for (int j = 0; j < chunk.size() && done < total; ++j) {
        double l = std::min(chunk.length[j], total - done);
        Seg sg {l, chunk.material[j], chunk.region[j], chunk.sqrtkT[j], chunk.density_mult[j],
          chunk.start[j], chunk.direction[j], false, -1};
        double c0 = done, c1 = done + l;
        double cuts[4] = {c0, std::clamp(b1, c0, c1), std::clamp(b2, c0, c1), c1};
        for (int q2 = 0; q2 < 3; ++q2) {
          double pl = cuts[q2 + 1] - cuts[q2];
          if (!(pl > 0.0))
            continue;
          Seg a = sg;
          a.start = sg.start + (cuts[q2] - c0) * sg.dir;
          a.l = pl;
          double mid = 0.5 * (cuts[q2] + cuts[q2 + 1]);
          a.scored = mid >= b1 && mid < b2;
          raw.push_back(a);
        }
        done += l;
      }
      if (chunk.ends_in_vacuum)
        break;
    }
    // scored segments split at the fine grid (x, y lines), with their subcell
    segs.clear();
    for (const Seg& a : raw) {
      if (!a.scored || !fine || a.r < 0) {
        segs.push_back(a);
        continue;
      }
      vector<double> ts {0.0, a.l};
      for (int ax = 0; ax < 2; ++ax) {
        double d = ax == 0 ? a.dir.x : a.dir.y;
        double p0 = ax == 0 ? a.start.x : a.start.y;
        double o0 = ax == 0 ? lo.x : lo.y;
        if (std::abs(d) < 1e-14)
          continue;
        double f0 = (p0 - o0) / o.h_pitch, f1 = (p0 + d * a.l - o0) / o.h_pitch;
        int i0 = static_cast<int>(std::floor(std::min(f0, f1))) + 1;
        int i1 = static_cast<int>(std::floor(std::max(f0, f1)));
        for (int i = i0; i <= i1; ++i) {
          double t = (o0 + i * o.h_pitch - p0) / d;
          if (t > 0.0 && t < a.l)
            ts.push_back(t);
        }
      }
      std::sort(ts.begin(), ts.end());
      for (size_t j = 0; j + 1 < ts.size(); ++j) {
        double pl = ts[j + 1] - ts[j];
        if (!(pl > 1e-12))
          continue;
        Seg b = a;
        b.start = a.start + ts[j] * a.dir;
        b.l = pl;
        Position mid = b.start + 0.5 * pl * a.dir;
        int ix = std::clamp(static_cast<int>(std::floor((mid.x - lo.x) / o.h_pitch)), 0, o.h_ngx - 1);
        int iy = std::clamp(static_cast<int>(std::floor((mid.y - lo.y) / o.h_pitch)), 0, o.h_ngy - 1);
        b.cell = o.h_map[(b.r * o.h_ngx + ix) * o.h_ngy + iy];
        segs.push_back(b);
      }
    }
    const size_t NS = segs.size();
    double tm1 = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    td_acc[20] += tm1 - tm0;
    sidx.assign(NS, -1);
    size_t nsc = 0;
    for (size_t j = 0; j < NS; ++j)
      if (segs[j].scored && segs[j].m != MATERIAL_VOID && segs[j].r >= 0)
        sidx[j] = nsc++;
    for (int sg2 = 0; sg2 < n_or; ++sg2) {
      pin[sg2].assign(nsc * NL, 0.0f);
      facv[sg2].assign(nsc * std::max(NC, 1), 1.0);
    }
    // transport: orientation 0 forward, 1 reverse; entering flux of each
    // scored piece, moment tallies
    // each orientation sweeps only its own dead zone and the scored part
    vector<double> cum(NS + 1, 0.0);
    for (size_t j = 0; j < NS; ++j)
      cum[j + 1] = cum[j] + segs[j].l;
    for (int sg2 = 0; sg2 < n_or; ++sg2) {
      std::fill(psi.begin(), psi.end(), 0.0);
      Direction uo = sg2 == 0 ? u : -u;
      int nt = sh_eval(fine ? o.h_tally : -1, uo, Yt);
      int nm = sh_eval(o.h_order, uo, Y);
      for (size_t jj = 0; jj < NS; ++jj) {
        size_t j = sg2 == 0 ? jj : NS - 1 - jj;
        if (sg2 == 0 ? cum[j] >= b2 - 1e-9 : cum[j + 1] <= b1 + 1e-9)
          break;
        const Seg& g_ = segs[j];
        if (g_.m == MATERIAL_VOID || g_.r < 0)
          continue;
        const double* sgv = &sig[static_cast<size_t>(g_.m) * NL];
        const double* qq = &q[static_cast<size_t>(g_.r) * NL];
        int64_t sc = sidx[j];
        float* pp = sc >= 0 ? &pin[sg2][sc * NL] : nullptr;
        const double* hc = (sc >= 0 && nm > 0 && g_.cell >= 0 && o.h_coef)
                             ? &o.h_coef[static_cast<size_t>(g_.cell) * NC * nm] : nullptr;
        double* ht = (sc >= 0 && nt > 0 && g_.cell >= 0) ? &Hmom[static_cast<size_t>(g_.cell) * NC * nt] : nullptr;
        // the control's angular factor per band class: sqrt(4 pi) sum_a b_a Y_a
        if (ht)
          Hmom[HL + g_.cell] += g_.l / n_or;
        static thread_local vector<double> fac;
        if (hc) {
          fac.assign(NC, 0.0);
          for (int c = 0; c < NC; ++c) {
            double v = 0.0;
            for (int a = 0; a < nm; ++a)
              v += hc[static_cast<size_t>(c) * nm + a] * Y[a];
            fac[c] = 3.5449077018110318 * v;
            facv[sg2][sc * NC + c] = fac[c];
          }
        }
        for (int i = 0; i < NL; ++i) {
          double sgi = sgv[i];
          if (!(sgi > 0.0))
            continue;
          double qs = qq[i] / sgi;
          double e1 = -std::expm1(-sgi * g_.l);
          if (pp) {
            pp[i] = static_cast<float>(psi[i]);
            int cls = o.h_class ? o.h_class[i] : -1;
            if (ht && cls >= 0) {
              double tl = (qs * g_.l + (psi[i] - qs) * e1 / sgi) / n_or;
              for (int a = 0; a < nt; ++a)
                ht[static_cast<size_t>(cls) * nt + a] += tl * Yt[a];
            }
          }
          psi[i] = qs + (psi[i] - qs) * (1.0 - e1);
        }
      }
    }
    // the control at piece sc, orientation, lane
    auto refof = [&](int sg2, int64_t sc, int64_t r, int i) {
      double ref = o.phi_cv ? o.phi_cv[static_cast<size_t>(r) * NL + i] / (4.0 * PI) : 0.0;
      int cls = o.h_class ? o.h_class[i] : -1;
      if (cls >= 0 && NC > 0)
        ref *= facv[sg2][sc * NC + cls];
      return ref;
    };
    double tm2 = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    td_acc[21] += tm2 - tm1;
    // masses: both orientations, every band
    auto bound = [&](double sg_, double qs, double p_in, double ref, double l) {
      double e = sg_ > 0.0 ? -std::expm1(-sg_ * l) / sg_ : l;
      return std::abs(qs - ref) * l + std::abs(p_in - qs) * e;
    };
    Mseg.assign(NS, 0.0);
    double Mtot = 0.0;
    for (size_t j = 0; j < NS; ++j) {
      int64_t sc = sidx[j];
      if (sc < 0)
        continue;
      const Seg& g_ = segs[j];
      const double* sgv = &sig[static_cast<size_t>(g_.m) * NL];
      const double* qq = &q[static_cast<size_t>(g_.r) * NL];
      double M = 0.0;
      for (int sg2 = 0; sg2 < n_or; ++sg2)
        for (int i = 0; i < NL; ++i) {
          double sgi = sgv[i];
          if (!(sgi > 0.0) || b_cdf[i].empty())
            continue;
          M += sgi * bound(sgi, qq[i] / sgi, pin[sg2][sc * NL + i], refof(sg2, sc, g_.r, i), g_.l);
        }
      Mseg[j] = M;
      Mtot += M;
    }
    double tm3 = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    td_acc[22] += tm3 - tm2;
    if (!(Mtot > 0.0) || o.n_sites <= 0)
      continue;
    // pointwise quantities of (orientation, lane) at position t of piece j
    auto at = [&](int sg2, int i, size_t j, double t, double& psi_t, double& pt_num) {
      const Seg& g_ = segs[j];
      int64_t sc = sidx[j];
      double sgi = sig[static_cast<size_t>(g_.m) * NL + i];
      double qs = q[static_cast<size_t>(g_.r) * NL + i] / sgi;
      double p0 = pin[sg2][sc * NL + i], ref = refof(sg2, sc, g_.r, i);
      double dist = sg2 == 0 ? t : g_.l - t;
      double ex = std::exp(-sgi * dist);
      psi_t = qs + (p0 - qs) * ex - ref;
      pt_num = std::abs(qs - ref) + std::abs(p0 - qs) * ex;
      return sgi;
    };
    double shift = prn(&s);
    double acc0 = 0.0;
    size_t j = 0;
    for (int tt = 0; tt < o.n_sites; ++tt) {
      double xq0 = (tt + shift) / o.n_sites * Mtot;
      while (j < NS && acc0 + Mseg[j] <= xq0) {
        acc0 += Mseg[j];
        ++j;
      }
      if (j >= NS)
        break;
      const Seg& g_ = segs[j];
      int64_t sc = sidx[j];
      if (sc < 0)
        continue;
      const double* sgv = &sig[static_cast<size_t>(g_.m) * NL];
      const double* qq = &q[static_cast<size_t>(g_.r) * NL];
      // choose (orientation, lane) in this piece
      mk.assign(static_cast<size_t>(n_or) * NL, 0.0);
      double acc = 0.0;
      for (int sg2 = 0; sg2 < n_or; ++sg2)
        for (int i = 0; i < NL; ++i) {
          double sgi = sgv[i];
          if (sgi > 0.0 && !b_cdf[i].empty())
            acc += sgi * bound(sgi, qq[i] / sgi, pin[sg2][sc * NL + i], refof(sg2, sc, g_.r, i), g_.l);
          mk[static_cast<size_t>(sg2) * NL + i] = acc;
        }
      if (!(acc > 0.0))
        continue;
      size_t a = std::upper_bound(mk.begin(), mk.end(), prn(&s) * acc) - mk.begin();
      a = std::min(a, mk.size() - 1);
      int so = static_cast<int>(a / NL), i = static_cast<int>(a % NL);
      double sgi = sgv[i];
      double qs = qq[i] / sgi;
      double p0 = pin[so][sc * NL + i], ref = refof(so, sc, g_.r, i);
      double A1 = std::abs(qs - ref) * g_.l;
      double e1 = -std::expm1(-sgi * g_.l);
      double A2 = std::abs(p0 - qs) * e1 / sgi;
      if (!(A1 + A2 > 0.0))
        continue;
      double dist;
      if (prn(&s) * (A1 + A2) < A1)
        dist = prn(&s) * g_.l;
      else
        dist = std::min(-std::log1p(-prn(&s) * e1) / sgi, g_.l);
      double t = so == 0 ? dist : g_.l - dist;
      double diff, ptn;
      at(so, i, j, t, diff, ptn);
      double dens = o.n_sites * sgi * ptn / Mtot;
      if (!(dens > 0.0))
        continue;
      const auto& cd = b_cdf[i];
      double xu = prn(&s) * cd.back();
      size_t bi = std::min(static_cast<size_t>(std::upper_bound(cd.begin(), cd.end(), xu) - cd.begin()), cd.size() - 1);
      double E = std::exp(b_lo[i][bi] + prn(&s) * b_du[i][bi]);
      Position xs = g_.start + t * g_.dir;
      Direction ui = so == 0 ? u : -u;
      for (int tg = 0; tg < 2; ++tg) {
        probe.total(g_.m, E, g_.sqrtkT, g_.dm);
        double S = reg_all.production(static_cast<Tag>(tg), Route::sampler, probe);
        if (tg == 1)
          S /= o.k;
        if (!(S > 0.0))
          continue;
        probe.total(g_.m, E, g_.sqrtkT, g_.dm);
        auto smp = sample_sampler_route(reg_all, static_cast<Tag>(tg), ui, probe, &s);
        if (!(smp.production > 0.0))
          continue;
        double w = Cray * S * diff / dens;
        if (o.pair == 1) {
          int sp = 1 - so;
          if (tg == 1) {
            // fission: the outgoing law does not depend on the incident
            // direction; label the incident energy
            double d2, p2;
            at(sp, i, j, t, d2, p2);
            double dens2 = o.n_sites * sgi * p2 / Mtot;
            w = Cray * S * (diff + d2) / (dens + dens2);
          } else if (smp.kind == ChannelKind::elastic) {
            double kT = ChannelRegistry::elastic_kT(smp.i_nuclide, probe);
            double mu = ui.dot(smp.u);
            auto im = elastic_stationary(smp.i_nuclide, kT, smp.E, mu);
            if (im.density > 0.0 && std::abs(im.E_in - E) <= 1e-9 * E) {
              // the elastic production of this nuclide at an energy
              auto el_prod = [&](double Ei, double& Stot) {
                probe.total(g_.m, Ei, g_.sqrtkT, g_.dm);
                Stot = reg_all.production(Tag::s, Route::sampler, probe);
                for (const Channel& c : reg_all.channels(g_.m))
                  if (c.kind == ChannelKind::elastic && c.i_nuclide == smp.i_nuclide && c.tag == Tag::s)
                    return ChannelRegistry::production(c, g_.dm, probe);
                return 0.0;
              };
              double S1;
              double el1 = el_prod(E, S1);
              double F = Cray * diff * g_of(i, E) * el1 * im.density;
              double Q = dens * g_of(i, E) * el1 / S1 * im.density;
              auto im2 = elastic_stationary(smp.i_nuclide, kT, smp.E, -mu);
              if (im2.density > 0.0) {
                int i2 = lane_of(im2.E_in);
                if (i2 >= 0 && sgv[i2] > 0.0 && !b_cdf[i2].empty()) {
                  double d2, p2;
                  double sg2v = at(sp, i2, j, t, d2, p2);
                  double dens2 = o.n_sites * sg2v * p2 / Mtot;
                  double S2;
                  double el2 = el_prod(im2.E_in, S2);
                  if (el2 > 0.0 && S2 > 0.0) {
                    F += Cray * d2 * g_of(i2, im2.E_in) * el2 * im2.density;
                    Q += dens2 * g_of(i2, im2.E_in) * el2 / S2 * im2.density;
                  }
                }
              }
              w = F / Q;
            }
          }
        }
        if (w == 0.0)
          continue;
        out.r.push_back(xs);
        out.u.push_back(smp.u);
        out.E.push_back(smp.E);
        out.w.push_back(w);
        out.w1.push_back(0.0);
        out.w2.push_back(w);
        out.tag.push_back(tg);
        out.term.push_back(2);
        out.ray.push_back(n);
        out.region.push_back(g_.r);
        out.nuc.push_back(smp.i_nuclide);
        out.kind.push_back(static_cast<int>(smp.kind));
        out.chunk.push_back(-1);
        out.stats[tg * 8 + 2] += w;
        out.stats[tg * 8 + 3] += std::abs(w);
      }
    }
    td_acc[23] += std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count() - tm3;
  }
}


// Transient diagnostic: along forward all-band rays, the integrals over the
// scored chord of S |psi_b - ref| for references
//   0 flat      phi_R / 4pi
//   1 equil     q/sigma (the region's local equilibrium)
//   2 upstream  q/sigma + (q'/sigma' - q/sigma) e^{-sigma s} (the upstream
//               region's equilibrium as the entry amplitude)
//   3 pooled    q/sigma + (A - q/sigma) e^{-sigma s}, A the pooled mean entry
//               flux per (region, upstream region, direction bin, band) from
//               mode 1 calls (falls back to 2)
// and of S |ref - phi_R/4pi| (the add-back at incident level), with s the
// distance from the region's entry face. Reference 1's transient weight is
// also binned by optical distance sigma s from the entry face. mode 1: tally
// the pooled entry fluxes (all crossings); mode 2: measure.
static std::unordered_map<int64_t, int64_t> td_key;
static vector<double> td_sum;
static vector<double> td_cnt;
void transient_diag_reset() { td_key.clear(); td_sum.clear(); td_cnt.clear(); std::fill(td_acc, td_acc + 32, 0.0); }
const double* transient_diag_acc() { return td_acc; }

void band_transient_diag(const FrozenField& field, const BandT2Options& o, int mode, int n_dir)
{
  static ChannelRegistry reg_all(true);
  static thread_local XsProbe probe;
  const auto& lib = resolve_library(o.slot);
  const int G = lib.n_groups;
  const int64_t R = field.n_regions();
  vector<int> offset(G + 1, 0);
  for (int g = 0; g < G; ++g) {
    int L = 0;
    for (int m = 0; m < lib.n_mat; ++m)
      if (const ResolveBlock* b = lib.get(m, g))
        L = std::max(L, b->L);
    offset[g + 1] = offset[g] + L;
  }
  const int NL = offset[G];
  vector<double> q(static_cast<size_t>(R) * NL, 0.0);
  for (int64_t r = 0; r < R; ++r) {
    int32_t m = field.region_material(r);
    if (m < 0)
      continue;
    for (int g = 0; g < G; ++g) {
      const ResolveBlock* b = lib.get(m, g);
      if (!b)
        continue;
      for (int y = 0; y < 2; ++y) {
        auto it = lib.source.find(ResolveLibrary::source_key(r, y, g));
        if (it == lib.source.end())
          continue;
        double Q = field.emission(r, static_cast<Tag>(y), g);
        for (int k = 0; k < b->L; ++k)
          q[static_cast<size_t>(r) * NL + offset[g] + k] +=
            Q * std::max(0.0, it->second[k] * std::sqrt(b->band_mass[k])) / (4.0 * PI);
      }
    }
  }
  vector<double> sig(static_cast<size_t>(lib.n_mat) * NL, 0.0);
  double smin = INFTY;
  for (int m = 0; m < lib.n_mat; ++m)
    for (int g = 0; g < G; ++g)
      if (const ResolveBlock* b = lib.get(m, g))
        for (int k = 0; k < b->L; ++k) {
          sig[static_cast<size_t>(m) * NL + offset[g] + k] = b->D[k];
          if (b->D[k] > 0.0)
            smin = std::min(smin, b->D[k]);
        }
  const double dead = std::min(o.dead_max, o.tau_dead / smin);
  vector<double> bmid(NL, 0.0);
  for (int g = 0; g < G; ++g) {
    const ResolveBlock* bb = nullptr;
    for (int m = 0; m < lib.n_mat && !bb; ++m)
      bb = lib.get(m, g);
    if (!bb || bb->band.empty())
      continue;
    vector<double> du(NL, 0.0);
    for (int j = 0; j < bb->n; ++j) {
      int i = offset[g] + bb->band[j];
      double w = std::log(bb->edges[j + 1] / bb->edges[j]);
      if (w > du[i]) {
        du[i] = w;
        bmid[i] = std::sqrt(bb->edges[j] * bb->edges[j + 1]);
      }
    }
  }
  const Position lo = field.box_lower_left(), hi = field.box_upper_right();
  const Position ctr = 0.5 * (lo + hi);
  const double vbox = (hi.x - lo.x) * (hi.y - lo.y) * (hi.z - lo.z);
  const double Cray = 4.0 * PI * vbox / (o.active * static_cast<double>(o.n_rays));
  static std::unordered_map<int64_t, std::pair<double, double>> Smap;
  CharacteristicTracer tracer(field);
  SegmentList chunk;
  vector<double> psi(NL), psi_e(NL);
  const int NQ = 16;
  for (int64_t n = 0; n < o.n_rays; ++n) {
    uint64_t s = future_seed(static_cast<uint64_t>(n) * 7919ULL + 29, o.seed);
    Position x;
    for (int j = 0; j < 3; ++j)
      x[j] = lo[j] + (hi[j] - lo[j]) * prn(&s);
    Direction u = isotropic(&s);
    tracer.begin(x, u);
    std::fill(psi.begin(), psi.end(), 0.0);
    double done = 0.0;
    const double total = dead + o.active;
    int64_t cur = -1, prev = -1;
    int32_t prev_m = -1;
    double s_in = 0.0;
    int64_t key_id = -1;
    while (done < total) {
      tracer.extend(64, chunk);
      if (chunk.size() == 0)
        break;
      for (int j = 0; j < chunk.size() && done < total; ++j) {
        double l = std::min(chunk.length[j], total - done);
        int64_t r = chunk.region[j];
        int32_t m = chunk.material[j];
        if (m == MATERIAL_VOID || r < 0) {
          done += l;
          cur = -1;
          continue;
        }
        const double* sgv = &sig[static_cast<size_t>(m) * NL];
        const double* qq = &q[static_cast<size_t>(r) * NL];
        if (r != cur) {
          // a region entry: entry fluxes, upstream region, direction bin
          prev = cur;
          prev_m = prev >= 0 ? field.region_material(prev) : -1;
          cur = r;
          s_in = 0.0;
          psi_e = psi;
          Position p = chunk.start[j];
          double rx = p.x - ctr.x, ry = p.y - ctr.y, rn = std::sqrt(rx * rx + ry * ry);
          double cr = rn > 0 ? (u.x * rx + u.y * ry) / rn : 0.0;
          int ib = std::min(n_dir - 1, static_cast<int>((cr + 1.0) * 0.5 * n_dir));
          int iz = std::abs(u.z) > 0.5 ? 1 : 0;
          int64_t key = ((r * (R + 1) + (prev + 1)) * n_dir + ib) * 2 + iz;
          key_id = -1;
          if (prev >= 0) {
            auto it = td_key.find(key);
            if (it != td_key.end())
              key_id = it->second;
            else if (mode == 1) {
              key_id = static_cast<int64_t>(td_cnt.size());
              td_key.emplace(key, key_id);
              td_cnt.push_back(0.0);
              td_sum.resize(td_sum.size() + NL, 0.0);
            }
            if (mode == 1 && key_id >= 0) {
              td_cnt[key_id] += 1.0;
              double* sm = &td_sum[static_cast<size_t>(key_id) * NL];
              for (int i = 0; i < NL; ++i)
                sm[i] += psi[i];
            }
          }
        }
        bool scored = done + l > dead;
        if (mode == 2 && scored) {
          double t0 = std::max(0.0, dead - done);   // scored part of this segment
          double h = (l - t0) / NQ;
          const double* Ap = key_id >= 0 ? &td_sum[static_cast<size_t>(key_id) * NL] : nullptr;
          double cA = key_id >= 0 ? td_cnt[key_id] : 0.0;
          for (int i = 0; i < NL; ++i) {
            double sgi = sgv[i];
            if (!(sgi > 0.0) || bmid[i] <= 0.0)
              continue;
            int64_t sk = static_cast<int64_t>(m) * NL + i;
            auto it = Smap.find(sk);
            if (it == Smap.end()) {
              probe.total(m, bmid[i], chunk.sqrtkT[j], chunk.density_mult[j]);
              double ss = reg_all.production(Tag::s, Route::sampler, probe);
              it = Smap.emplace(sk, std::make_pair(ss, 0.0)).first;
            }
            double S = it->second.first * Cray;
            double qs = qq[i] / sgi;
            double flat = o.phi_cv ? o.phi_cv[static_cast<size_t>(r) * NL + i] / (4.0 * PI) : 0.0;
            double up = (prev >= 0 && prev_m >= 0 && sig[static_cast<size_t>(prev_m) * NL + i] > 0.0)
                          ? q[static_cast<size_t>(prev) * NL + i] / sig[static_cast<size_t>(prev_m) * NL + i]
                          : qs;
            double A = (Ap && cA > 0.0) ? Ap[i] / cA : up;
            for (int t2 = 0; t2 < NQ; ++t2) {
              double t = t0 + (t2 + 0.5) * h;
              double ps = qs + (psi[i] - qs) * std::exp(-sgi * t);
              double se = s_in + t;
              double ex = std::exp(-sgi * se);
              double refs[4] = {flat, qs, qs + (up - qs) * ex, qs + (A - qs) * ex};
              for (int c = 0; c < 4; ++c) {
                td_acc[c] += S * std::abs(ps - refs[c]) * h;
                td_acc[4 + c] += S * std::abs(refs[c] - flat) * h;
              }
              // reference 1's transient by optical distance from the entry face
              double tau = sgi * se;
              int bt = tau < 0.1 ? 0 : tau < 1.0 ? 1 : tau < 3.0 ? 2 : tau < 10.0 ? 3 : 4;
              td_acc[8 + bt] += S * std::abs(ps - qs) * h;
              // the part of the flat control's weight carried by thin layers
              td_acc[13 + bt] += S * std::abs(ps - flat) * h;
              // signed sums: flat (all), and equilibrium offset + transient
              td_acc[18] += S * (ps - flat) * h;
              // inherited (entry flux minus the reference, constant over the
              // region) and change after entry (psi_eq - psi_in)(1 - e^{-tau});
              // exposure (reference emission) by optical distance
              double pin_e = psi_e[i];
              double inh = pin_e - flat, chg = (qs - pin_e) * (1.0 - std::exp(-sgi * se));
              td_acc[24] += S * std::abs(inh) * h;
              td_acc[25] += S * std::abs(chg) * h;
              td_acc[26 + bt] += S * flat * h;
              td_acc[31] += S * std::abs(inh + chg - (ps - flat)) * h;
            }
          }
        }
        for (int i = 0; i < NL; ++i) {
          double sgi = sgv[i];
          if (!(sgi > 0.0))
            continue;
          double qs = qq[i] / sgi;
          psi[i] = qs + (psi[i] - qs) * std::exp(-sgi * l);
        }
        s_in += l;
        done += l;
      }
      if (chunk.ends_in_vacuum)
        break;
    }
  }
  td_acc[19] += static_cast<double>(td_cnt.size());
}

} // namespace rmc
} // namespace openmc

extern "C" void openmc_rmc_pck_prof(double* out, int reset)
{
  for (int i = 0; i < 6; ++i) {
    out[i] = openmc::rmc::pck_prof[i];
    if (reset)
      openmc::rmc::pck_prof[i] = 0;
  }
}
