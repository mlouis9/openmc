#ifndef OPENMC_RMC_ROW_H
#define OPENMC_RMC_ROW_H

#include <cmath>

#include "openmc/position.h"

namespace openmc {
namespace rmc {

//==============================================================================
//! A row of n identical copies of the fast pin cell along x (lattice scaling
//! study, round 22): pin p occupies [x0 + p P, x0 + (p + 1) P], pin 0 being the
//! local cell itself, and only the row's two ends reflect. Bank sites carry
//! positions in the row; the field, the long rays and the injection live in
//! pin 0 (every pin's field and residual are the same). Code that follows a
//! bank site (its flight, its expected-value path, the exact cancellation's
//! paths) runs inside a RowScope, where the tracers cross the cell's x faces
//! into the neighbouring pin instead of reflecting and report positions in
//! the row. Outside a RowScope nothing changes.
//==============================================================================

struct Row {
  int n {1};          //!< pins in the row (1: off)
  double P {0.0};     //!< pitch [cm] (the fast pin cell's width in x)
  double x0 {0.0};    //!< the row's (and pin 0's) lower x [cm]
};
Row& row();
inline bool row_on() { return row().n > 1; }
//! true inside a RowScope (thread-local)
bool& row_active();
inline bool row_mode() { return row_active() && row_on(); }
//! The pin holding x, the position nudged along the direction ux off a face
inline int row_pin(double x, double ux)
{
  const Row& rw = row();
  int p = static_cast<int>(std::floor((x + 1e-12 * ux - rw.x0) / rw.P));
  return p < 0 ? 0 : (p >= rw.n ? rw.n - 1 : p);
}
//! The local (pin 0) position of a row position in pin p, and back
inline Position row_fold(Position r, int p) { return {r.x - p * row().P, r.y, r.z}; }
inline Position row_unfold(Position r, int p) { return {r.x + p * row().P, r.y, r.z}; }

struct RowScope {
  bool prev;
  explicit RowScope(bool on = true) : prev(row_active()) { row_active() = on && row_on(); }
  ~RowScope() { row_active() = prev; }
};

} // namespace rmc
} // namespace openmc

#endif // OPENMC_RMC_ROW_H
