//! \file path_table.h
//! \brief Tabulated ordered paths for the hybrid control of the residual.

#ifndef OPENMC_RMC_PATH_TABLE_H
#define OPENMC_RMC_PATH_TABLE_H

#include <cstdint>

#include "openmc/position.h"
#include "openmc/rmc/field.h"
#include "openmc/vector.h"

namespace openmc {
namespace rmc {

//==============================================================================
//! One segment of a tabulated path: its length projected on the xy plane,
//! the material and field region it lies in, and the cell instance's
//! temperature and density multiplier.
//==============================================================================

struct TabSeg {
  float l2;
  int32_t m;
  int32_t r;
  uint32_t inst;   //!< index into PathTable::inst (sqrt(kT), density multiplier)
};

//==============================================================================
//! Ordered paths of an axially invariant geometry, tabulated once per
//! geometry on a grid of positions (nx by ny bins over a box in xy) and
//! directions (nphi bins of the azimuth of Omega). The path of a bin is
//! traced from the bin's centre against the bin's central azimuth in the xy
//! plane (the backward characteristic) to a projected length dmax2. A state
//! (x, Omega) with polar sine s is given the path of its bin with every
//! projected length divided by s, cut at the 3D depth d.
//!
//! The control computed along a tabulated path is a deterministic function
//! of the state, so the rays that subtract it and the add-back that
//! integrates it remain exactly consistent however coarse the bins are; the
//! resolution only sets how closely the control follows the actual flux.
//==============================================================================

class PathTable {
public:
  bool on {false};

  //! Trace and store all paths. z is the height of the traced plane.
  void build(const FrozenField& field, int nx, int ny, int nphi, double dmax2,
    double x0, double x1, double y0, double y1, double z);

  //! The segments of the tabulated path of (x, om) to the 3D depth d, in
  //! order from x outward, as (3D length, segment) pairs.
  void gather(Position x, Direction om, double d,
    vector<std::pair<double, const TabSeg*>>& out) const;

  int64_t n_paths() const { return off_.empty() ? 0 : static_cast<int64_t>(off_.size()) - 1; }
  int64_t n_segments() const { return static_cast<int64_t>(seg_.size()); }
  double build_time {0.0};
  vector<std::pair<double, double>> inst;   //!< (sqrt(kT), density multiplier)
  double dmax2 {0.0};

private:
  int nx_ {0}, ny_ {0}, nphi_ {0};
  double x0_ {0.0}, y0_ {0.0}, dx_ {1.0}, dy_ {1.0};
  vector<int64_t> off_;
  vector<TabSeg> seg_;
};

PathTable& path_table();

} // namespace rmc
} // namespace openmc

#endif // OPENMC_RMC_PATH_TABLE_H
