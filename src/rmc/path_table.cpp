#include "openmc/rmc/path_table.h"

#include <algorithm>
#include <chrono>
#include <cmath>

#include "openmc/capi.h"
#include "openmc/constants.h"
#include "openmc/error.h"
#include "openmc/rmc/tracer.h"

namespace openmc {
namespace rmc {

PathTable& path_table()
{
  static PathTable t;
  return t;
}

void PathTable::build(const FrozenField& field, int nx, int ny, int nphi, double dmax2_in,
  double x0, double x1, double y0, double y1, double z)
{
  auto t0 = std::chrono::steady_clock::now();
  nx_ = nx; ny_ = ny; nphi_ = nphi;
  x0_ = x0; y0_ = y0;
  dx_ = (x1 - x0) / nx; dy_ = (y1 - y0) / ny;
  dmax2 = dmax2_in;
  off_.assign(static_cast<size_t>(nx) * ny * nphi + 1, 0);
  seg_.clear();
  inst.clear();
  CharacteristicTracer tracer(field);
  SegmentList chunk;
  size_t idx = 0;
  for (int ix = 0; ix < nx; ++ix) {
    for (int iy = 0; iy < ny; ++iy) {
      Position p {x0_ + (ix + 0.5) * dx_, y0_ + (iy + 0.5) * dy_, z};
      for (int ip = 0; ip < nphi; ++ip) {
        const double phi = 2.0 * PI * (ip + 0.5) / nphi;
        // backward characteristic: against Omega = (cos phi, sin phi, 0)
        Direction u {-std::cos(phi), -std::sin(phi), 0.0};
        tracer.begin(p, u);
        double done = 0.0;
        bool stop = false;
        while (!stop && done < dmax2) {
          tracer.extend(64, chunk);
          if (chunk.size() == 0)
            break;
          for (int j = 0; j < chunk.size(); ++j) {
            double l = std::min(chunk.length[j], dmax2 - done);
            std::pair<double, double> key {chunk.sqrtkT[j], chunk.density_mult[j]};
            uint32_t ii = 0;
            while (ii < inst.size() && inst[ii] != key)
              ++ii;
            if (ii == inst.size())
              inst.push_back(key);
            seg_.push_back({static_cast<float>(l), chunk.material[j],
                            static_cast<int32_t>(chunk.region[j]), ii});
            done += l;
            if (done >= dmax2) {
              stop = true;
              break;
            }
          }
          if (chunk.ends_in_vacuum)
            break;
        }
        off_[++idx] = static_cast<int64_t>(seg_.size());
      }
    }
  }
  build_time = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

void PathTable::gather(Position x, Direction om, double d,
  vector<std::pair<double, const TabSeg*>>& out) const
{
  out.clear();
  int ix = std::clamp(static_cast<int>(std::floor((x.x - x0_) / dx_)), 0, nx_ - 1);
  int iy = std::clamp(static_cast<int>(std::floor((x.y - y0_) / dy_)), 0, ny_ - 1);
  double phi = std::atan2(om.y, om.x);
  if (phi < 0.0)
    phi += 2.0 * PI;
  int ip = std::clamp(static_cast<int>(phi / (2.0 * PI) * nphi_), 0, nphi_ - 1);
  const size_t b = (static_cast<size_t>(ix) * ny_ + iy) * nphi_ + ip;
  const int64_t lo = off_[b], hi = off_[b + 1];
  if (lo >= hi)
    return;
  const double s = std::sqrt(std::max(0.0, om.x * om.x + om.y * om.y));
  if (s < 1.0e-9) {
    out.push_back({d, &seg_[lo]});
    return;
  }
  // projected depth d s; the table holds dmax2, and a longer projected
  // depth (never at d <= dmax2) ends at the table's last segment
  const double d2 = d * s;
  double done = 0.0;
  for (int64_t k = lo; k < hi && done < d2; ++k) {
    double l = std::min(static_cast<double>(seg_[k].l2), d2 - done);
    done += l;
    if (l > 0.0)
      out.push_back({l / s, &seg_[k]});
  }
}

} // namespace rmc
} // namespace openmc

extern "C" int openmc_rmc_path_table_build(int nx, int ny, int nphi, double dmax2, double x0,
  double x1, double y0, double y1, double z)
{
  using namespace openmc;
  if (!rmc::loaded_field) {
    set_errmsg("path table: no field loaded");
    return OPENMC_E_ALLOCATE;
  }
  try {
    rmc::path_table().build(*rmc::loaded_field, nx, ny, nphi, dmax2, x0, x1, y0, y1, z);
  } catch (const std::exception& e) {
    set_errmsg(e.what());
    return OPENMC_E_UNASSIGNED;
  }
  return 0;
}

extern "C" int openmc_rmc_path_table_set(int on)
{
  openmc::rmc::path_table().on = on != 0 && openmc::rmc::path_table().n_paths() > 0;
  return 0;
}

extern "C" int openmc_rmc_path_table_info(double* out)
{
  const auto& t = openmc::rmc::path_table();
  out[0] = static_cast<double>(t.n_paths());
  out[1] = static_cast<double>(t.n_segments());
  out[2] = t.build_time;
  out[3] = t.on ? 1.0 : 0.0;
  out[4] = t.dmax2;
  return 0;
}
