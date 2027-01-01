#include "openmc/rmc/tracer.h"

#include <chrono>
#include <cmath>

#include <fmt/format.h>

#include "openmc/cell.h"
#include "openmc/constants.h"
#include "openmc/error.h"
#include "openmc/geometry.h"
#include "openmc/mesh.h"
#include "openmc/random_lcg.h"

namespace openmc {
namespace rmc {

CharacteristicTracer::CharacteristicTracer(const FrozenField& field)
  : field_(field)
{}

FastPin& fast_pin()
{
  static FastPin f;
  return f;
}

Row& row()
{
  static Row r;
  return r;
}

bool& row_active()
{
  static thread_local bool on = false;
  return on;
}

void CharacteristicTracer::begin(Position r, Direction u)
{
  const FastPin& fp = fast_pin();
  fast_ = fp.on;
  row_ = false;
  pin_ = 0;
  if (!fast_ && row_mode())
    fatal_error("RMC tracer: the row (lattice scaling) needs the fast pin path.");
  if (fast_) {
    row_ = row_mode();
    if (row_) {
      pin_ = row_pin(r.x, u.x);
      r = row_fold(r, pin_);
    }
    fr_ = r;
    fu_ = u;
    // indices of the start, nudged along the direction off any plane
    double xx = (r.x + 1e-12 * u.x - fp.x0) / fp.px;
    double yy = (r.y + 1e-12 * u.y - fp.y0) / fp.py;
    fix_ = std::min(std::max(static_cast<int>(std::floor(xx)), 0), fp.nx - 1);
    fiy_ = std::min(std::max(static_cast<int>(std::floor(yy)), 0), fp.ny - 1);
    double dx = r.x - fp.cxm[fix_], dy = r.y - fp.cym[fiy_];
    double q = dx * dx + dy * dy - fp.R * fp.R;
    if (std::abs(q) < 1e-12 * fp.R * fp.R)
      fin_ = (dx * u.x + dy * u.y) < 0.0 ? 1 : 0;
    else
      fin_ = q < 0.0 ? 1 : 0;
    pending_.clear();
    next_ = 0;
    ended_ = false;
    return;
  }
  // A scratch particle: only its geometry state and boundary handling are
  // used. Its coordinate levels are reset by the cell search.
  p_.r() = r;
  p_.u() = u;
  p_.r_last() = r;
  p_.u_last() = u;
  p_.r_born() = r;
  p_.wgt() = 1.0;
  p_.surface() = SURFACE_NONE;
  p_.n_coord() = 1;
  if (!exhaustive_find_cell(p_)) {
    fatal_error(fmt::format("RMC tracer: start point ({}, {}, {}) is outside "
                            "the geometry.",
      r.x, r.y, r.z));
  }
  pending_.clear();
  next_ = 0;
  ended_ = false;
}

namespace {

//! Bins of a 3-D regular mesh crossed by the segment start -> end (inside the
//! mesh), with the fraction of the length in each: an incremental grid
//! traversal (Amanatides-Woo). Returns false if the mesh is not a 3-D
//! regular mesh, so the caller falls back to Mesh::bins_crossed.
bool regular_bins_crossed(const Mesh& mesh, Position start, Position end,
  Direction u, vector<int>& bins, vector<double>& fractions)
{
  auto* rm = dynamic_cast<const RegularMesh*>(&mesh);
  if (!rm || rm->n_dimension_ != 3)
    return false;
  const double L = (end - start).norm();
  if (!(L > 0.0))
    return true;
  double ll[3] = {rm->lower_left_[0], rm->lower_left_[1], rm->lower_left_[2]};
  double w[3] = {rm->width_[0], rm->width_[1], rm->width_[2]};
  int n[3] = {rm->shape_[0], rm->shape_[1], rm->shape_[2]};
  double r0[3] = {start.x, start.y, start.z};
  double uu[3] = {u.x, u.y, u.z};
  int ijk[3];
  double t_max[3], t_delta[3];
  for (int a = 0; a < 3; ++a) {
    // Index of the start, nudged along the direction off any plane
    double x = (r0[a] + 1e-12 * L * uu[a] - ll[a]) / w[a];
    int i = static_cast<int>(std::floor(x));
    ijk[a] = std::min(std::max(i, 0), n[a] - 1);
    if (uu[a] > 0.0) {
      double plane = ll[a] + (ijk[a] + 1) * w[a];
      t_max[a] = (plane - r0[a]) / uu[a];
      t_delta[a] = w[a] / uu[a];
    } else if (uu[a] < 0.0) {
      double plane = ll[a] + ijk[a] * w[a];
      t_max[a] = (plane - r0[a]) / uu[a];
      t_delta[a] = -w[a] / uu[a];
    } else {
      t_max[a] = INFTY;
      t_delta[a] = INFTY;
    }
  }
  double t = 0.0;
  while (true) {
    int a = (t_max[0] < t_max[1]) ? ((t_max[0] < t_max[2]) ? 0 : 2)
                                   : ((t_max[1] < t_max[2]) ? 1 : 2);
    double t_next = std::min(t_max[a], L);
    double seg = t_next - t;
    if (seg > 0.0) {
      bins.push_back(ijk[0] + n[0] * (ijk[1] + n[1] * ijk[2]));
      fractions.push_back(seg / L);
    }
    t = t_next;
    if (t >= L)
      break;
    ijk[a] += (uu[a] > 0.0) ? 1 : -1;
    if (ijk[a] < 0 || ijk[a] >= n[a]) {
      // Left the mesh before the end (round-off at the edge): the caller
      // gives the remainder to the midpoint's bin
      break;
    }
    t_max[a] += t_delta[a];
  }
  return true;
}

} // namespace

void CharacteristicTracer::step()
{
  pending_.clear();
  next_ = 0;

  // Distance to the next surface (or lattice) crossing
  p_.boundary() = distance_to_boundary(p_);
  double d = p_.boundary().distance();

  // What the path passes through until then
  const Cell& cell = *model::cells[p_.lowest_coord().cell()];
  int32_t inst = p_.cell_instance();
  int32_t material = cell.material(inst);
  double sqrtkT = cell.sqrtkT(inst);
  double dm = cell.density_mult(inst);
  // The cell instance's mesh and region table, cached across steps
  if (cell.id_ != last_cell_ || inst != last_inst_) {
    last_cell_ = cell.id_;
    last_inst_ = inst;
    last_mesh_ = field_.mesh_of(cell.id_, inst);
    last_dense_ = field_.dense_regions(cell.id_, inst);
  }
  int32_t mesh_idx = last_mesh_;
  auto region_of = [&](int64_t bin) -> int64_t {
    if (last_dense_ && bin >= 0 && bin < static_cast<int64_t>(last_dense_->size()))
      return (*last_dense_)[bin];
    return field_.region(cell.id_, inst, bin);
  };

  if (mesh_idx < 0) {
    // No mesh on this instance (or an instance the field never reached)
    int64_t region = (mesh_idx == -1) ? field_.region(cell.id_, inst, 0) : -1;
    pending_.push_back(d, material, sqrtkT, dm, region, p_.r(), p_.u());
  } else {
    // Split at mesh bin crossings, as RandomRay::attenuate_flux() does
    Position start = p_.r();
    Position end = start + d * p_.u();
    bins_.clear();
    fractions_.clear();
    if (!regular_bins_crossed(
          *model::meshes[mesh_idx], start, end, p_.u(), bins_, fractions_))
      model::meshes[mesh_idx]->bins_crossed(
        start, end, p_.u(), bins_, fractions_);
    double covered = 0.0;
    for (size_t b = 0; b < bins_.size(); ++b) {
      pending_.push_back(d * fractions_[b], material, sqrtkT, dm,
        region_of(bins_[b]), start + d * covered * p_.u(), p_.u());
      covered += fractions_[b];
    }
    // Round-off in the mesh crossing (very short or grazing segments): give
    // the missing length to the bin of the segment's midpoint. A gap larger
    // than round-off means the mesh does not cover the cell.
    double gap = 1.0 - covered;
    if (gap > 1e-9) {
      if (std::abs(gap) * d > 1e-6 && std::abs(gap) > 1e-3) {
        fatal_error("RMC tracer: a source-region mesh does not cover the cell "
                    "it is applied to.");
      }
      int bin = model::meshes[mesh_idx]->get_bin(start + 0.5 * d * p_.u());
      pending_.push_back(d * gap, material, sqrtkT, dm,
        bin >= 0 ? region_of(bin) : -1, start + d * covered * p_.u(), p_.u());
    }
  }

  // Move to the surface and cross it: reflection changes the direction, a
  // vacuum boundary kills the particle
  for (int j = 0; j < p_.n_coord(); ++j)
    p_.coord(j).r() += d * p_.coord(j).u();
  p_.event_cross_surface();
  if (!p_.alive())
    ended_ = true;
}


void CharacteristicTracer::fast_step(SegmentList& dst)
{
  const FastPin& fp = fast_pin();
  const double INF = 1e300;
  double tx = INF, ty = INF, tz = INF, tc = INF;
  if (fu_.x > 0.0)
    tx = (fp.x0 + (fix_ + 1) * fp.px - fr_.x) / fu_.x;
  else if (fu_.x < 0.0)
    tx = (fp.x0 + fix_ * fp.px - fr_.x) / fu_.x;
  if (fu_.y > 0.0)
    ty = (fp.y0 + (fiy_ + 1) * fp.py - fr_.y) / fu_.y;
  else if (fu_.y < 0.0)
    ty = (fp.y0 + fiy_ * fp.py - fr_.y) / fu_.y;
  if (fu_.z > 0.0)
    tz = (fp.z1 - fr_.z) / fu_.z;
  else if (fu_.z < 0.0)
    tz = (fp.z0 - fr_.z) / fu_.z;
  double a = fu_.x * fu_.x + fu_.y * fu_.y;
  if (a > 0.0) {
    double dx = fr_.x - fp.cxm[fix_], dy = fr_.y - fp.cym[fiy_];
    double b = dx * fu_.x + dy * fu_.y;
    double c = dx * dx + dy * dy - fp.R * fp.R;
    double disc = b * b - a * c;
    if (fin_) {
      // leaving: the larger root (always real inside)
      tc = (-b + std::sqrt(std::max(disc, 0.0))) / a;
    } else if (disc > 0.0 && b < 0.0) {
      double t = (-b - std::sqrt(disc)) / a;
      if (t > 0.0)
        tc = t;
    }
  }
  tx = std::max(tx, 0.0);
  ty = std::max(ty, 0.0);
  tz = std::max(tz, 0.0);
  tc = std::max(tc, 0.0);
  double d = std::min(std::min(tx, ty), std::min(tz, tc));
  const size_t k = fp.at(fix_, fiy_, fin_);
  dst.push_back(d, fp.material[k], fp.sqrtkT[k], fp.dm[k], fp.region[k],
    row_ ? row_unfold(fr_, pin_) : fr_, fu_);
  fr_ += d * fu_;
  const double eps = 1e-12 * (1.0 + d);
  if (tx - d <= eps) {
    int nxt = fix_ + (fu_.x > 0.0 ? 1 : -1);
    if (nxt < 0 || nxt >= fp.nx) {
      // the cell's x face: into the neighbouring pin of a row, else reflective
      const int np = pin_ + (nxt < 0 ? -1 : 1);
      if (row_ && np >= 0 && np < row().n) {
        pin_ = np;
        fix_ = nxt < 0 ? fp.nx - 1 : 0;
        fr_.x = nxt < 0 ? fp.x1 : fp.x0;
      } else {
        fu_.x = -fu_.x;
        fr_.x = nxt < 0 ? fp.x0 : fp.x1;
      }
    } else {
      fix_ = nxt;
    }
  }
  if (ty - d <= eps) {
    int nxt = fiy_ + (fu_.y > 0.0 ? 1 : -1);
    if (nxt < 0 || nxt >= fp.ny) {
      fu_.y = -fu_.y;
      fr_.y = nxt < 0 ? fp.y0 : fp.y1;
    } else {
      fiy_ = nxt;
    }
  }
  if (tz - d <= eps) {
    fr_.z = fu_.z > 0.0 ? fp.z1 : fp.z0;
    fu_.z = -fu_.z;
  }
  if (tc - d <= eps)
    fin_ = 1 - fin_;
}

void CharacteristicTracer::extend(int max_segments, SegmentList& out)
{
  out.clear();
  if (fast_) {
    // all faces reflective: the path never ends, segments go straight out
    while (out.size() < max_segments)
      fast_step(out);
    return;
  }
  while (out.size() < max_segments) {
    if (next_ < pending_.size()) {
      int k = next_++;
      out.push_back(pending_.length[k], pending_.material[k],
        pending_.sqrtkT[k], pending_.density_mult[k], pending_.region[k],
        pending_.start[k], pending_.direction[k]);
    } else if (ended_) {
      out.ends_in_vacuum = true;
      return;
    } else {
      step();
    }
  }
  // A full chunk that happens to hold the last segment
  if (done())
    out.ends_in_vacuum = true;
}


void fast_pin_setup(const FrozenField& field, double x0, double x1, double y0,
  double y1, double z0, double z1, double cx, double cy, double R, int nx, int ny, int mx, int my)
{
  if (mx < 1 || my < 1 || nx % mx != 0 || ny % my != 0)
    fatal_error("RMC tracer: the mesh must divide every pin of the lattice alike.");
  FastPin& fp = fast_pin();
  fp.on = false;
  fp.mx = mx; fp.my = my;
  fp.wx = (x1 - x0) / mx;
  fp.wy = (y1 - y0) / my;
  fp.cxm.resize(nx);
  fp.cym.resize(ny);
  for (int i = 0; i < nx; ++i)
    fp.cxm[i] = cx + (i / (nx / mx)) * fp.wx;
  for (int i = 0; i < ny; ++i)
    fp.cym[i] = cy + (i / (ny / my)) * fp.wy;
  fp.x0 = x0; fp.x1 = x1; fp.y0 = y0; fp.y1 = y1; fp.z0 = z0; fp.z1 = z1;
  fp.cx = cx; fp.cy = cy; fp.R = R; fp.nx = nx; fp.ny = ny;
  fp.px = (x1 - x0) / nx;
  fp.py = (y1 - y0) / ny;
  const size_t n = static_cast<size_t>(nx) * ny * 2;
  fp.region.assign(n, -1);
  fp.material.assign(n, MATERIAL_VOID);
  fp.sqrtkT.assign(n, 0.0);
  fp.dm.assign(n, 1.0);
  CharacteristicTracer csg(field);
  SegmentList seg;
  const int G = 9;
  for (int iy = 0; iy < ny; ++iy)
    for (int ix = 0; ix < nx; ++ix)
      for (int a = 0; a < G; ++a)
        for (int b = 0; b < G; ++b) {
          Position r {x0 + (ix + (a + 0.5) / G) * fp.px, y0 + (iy + (b + 0.5) / G) * fp.py,
            0.5 * (z0 + z1)};
          const double rx = r.x - fp.cxm[ix], ry = r.y - fp.cym[iy];
          double q = rx * rx + ry * ry - R * R;
          if (std::abs(q) < 1e-6)
            continue;
          int in = q < 0.0 ? 1 : 0;
          size_t k = fp.at(ix, iy, in);
          if (fp.material[k] != MATERIAL_VOID || fp.region[k] >= 0)
            continue;
          csg.trace(r, {0.0, 0.0, 1.0}, 1, seg);
          if (seg.size() == 0)
            continue;
          fp.region[k] = seg.region[0];
          fp.material[k] = seg.material[0];
          fp.sqrtkT[k] = seg.sqrtkT[0];
          fp.dm[k] = seg.density_mult[0];
        }
  fp.on = true;
}

void fast_pin_check(const FrozenField& field, int n, double L, uint64_t seed, double* out)
{
  FastPin& fp = fast_pin();
  bool was = fp.on;
  CharacteristicTracer t(field);
  SegmentList a, b, chunk;
  for (int j = 0; j < 6; ++j)
    out[j] = 0.0;
  auto run = [&](Position r, Direction u, SegmentList& res) {
    res.clear();
    t.begin(r, u);
    double done = 0.0;
    while (done < L) {
      t.extend(64, chunk);
      if (chunk.size() == 0)
        break;
      for (int i = 0; i < chunk.size(); ++i) {
        res.push_back(chunk.length[i], chunk.material[i], chunk.sqrtkT[i],
          chunk.density_mult[i], chunk.region[i], chunk.start[i], chunk.direction[i]);
        done += chunk.length[i];
      }
      if (chunk.ends_in_vacuum)
        break;
    }
  };
  // drop zero-length segments, which either tracer may emit at corners, and join the two
  // parts of a piece that only one of them divides (the cylinder of a pin without fuel)
  auto compact = [](const SegmentList& s, SegmentList& o) {
    o.clear();
    for (int i = 0; i < s.size(); ++i)
      if (s.length[i] > 1e-9 && o.size() > 0 && o.region.back() == s.region[i] && o.material.back() == s.material[i] &&
          (o.direction.back() - s.direction[i]).norm() < 1e-9)
        o.length.back() += s.length[i];
      else if (s.length[i] > 1e-9)
        o.push_back(s.length[i], s.material[i], s.sqrtkT[i], s.density_mult[i], s.region[i],
          s.start[i], s.direction[i]);
  };
  SegmentList ca, cb;
  double t_csg = 0.0, t_fast = 0.0;
  for (int i = 0; i < n; ++i) {
    uint64_t s = future_seed(static_cast<uint64_t>(i) * 977ULL + 5, seed);
    Position r {fp.x0 + (fp.x1 - fp.x0) * prn(&s), fp.y0 + (fp.y1 - fp.y0) * prn(&s),
      fp.z0 + (fp.z1 - fp.z0) * prn(&s)};
    double mu = 2.0 * prn(&s) - 1.0, ph = 2.0 * PI * prn(&s), st = std::sqrt(1.0 - mu * mu);
    Direction u {st * std::cos(ph), st * std::sin(ph), mu};
    fp.on = false;
    auto t0 = std::chrono::steady_clock::now();
    run(r, u, a);
    auto t1 = std::chrono::steady_clock::now();
    fp.on = true;
    run(r, u, b);
    auto t2 = std::chrono::steady_clock::now();
    t_csg += std::chrono::duration<double>(t1 - t0).count();
    t_fast += std::chrono::duration<double>(t2 - t1).count();
    compact(a, ca);
    compact(b, cb);
    // compare the cumulative path up to the shorter total
    int m = std::min(ca.size(), cb.size());
    double ea = 0.0, eb = 0.0;
    for (int j = 0; j < m; ++j) {
      out[0] += 1.0;
      if (ca.region[j] != cb.region[j] || ca.material[j] != cb.material[j]) {
        out[1] += 1.0;
        break;
      }
      ea += ca.length[j];
      eb += cb.length[j];
      out[2] = std::max(out[2], std::abs(ca.length[j] - cb.length[j]));
      out[3] = std::max(out[3], (ca.start[j] - cb.start[j]).norm());
    }
  }
  out[4] = t_csg;
  out[5] = t_fast;
  fp.on = was;
}

void CharacteristicTracer::trace(
  Position r, Direction u, int max_segments, SegmentList& out)
{
  begin(r, u);
  extend(max_segments, out);
}

} // namespace rmc
} // namespace openmc
