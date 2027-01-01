//! \file tracer.h
//! \brief The geometry half of the backward continuous-energy characteristic.

#ifndef OPENMC_RMC_TRACER_H
#define OPENMC_RMC_TRACER_H

#include <cmath>
#include <cstdint>

#include "openmc/particle.h"
#include "openmc/position.h"
#include "openmc/rmc/field.h"
#include "openmc/rmc/row.h"
#include "openmc/vector.h"

namespace openmc {
namespace rmc {

//==============================================================================
//! The segments of one backward path, as structure-of-arrays.
//!
//! Each segment lies in one cell instance and, if a source-region mesh is
//! applied to that instance, in one bin of it. Segments are in order along
//! the path, starting at the destination. Reflections change the path's
//! direction but are not recorded: the field is isotropic, so only the
//! lengths and what the path passes through matter.
//==============================================================================

struct SegmentList {
  vector<double> length;       //!< [cm]
  vector<int32_t> material;    //!< index into model::materials, or
                               //!< MATERIAL_VOID
  vector<double> sqrtkT;       //!< sqrt(kT) [sqrt(eV)] of the cell instance
  vector<double> density_mult; //!< density multiplier of the cell instance
  vector<int64_t> region;      //!< field region, or -1 where the field is 0
  vector<Position> start;      //!< global position at the start of each segment
  vector<Direction> direction; //!< global direction, including reflections
  bool ends_in_vacuum {false}; //!< the path left through a vacuum boundary

  int size() const { return static_cast<int>(length.size()); }

  //! Empty the list, keeping capacity (no allocation in steady state)
  void clear()
  {
    length.clear();
    material.clear();
    sqrtkT.clear();
    density_mult.clear();
    region.clear();
    start.clear();
    direction.clear();
    ends_in_vacuum = false;
  }

  void push_back(double l, int32_t m, double kT, double dm, int64_t r,
    Position x, Direction u)
  {
    length.push_back(l);
    material.push_back(m);
    sqrtkT.push_back(kT);
    density_mult.push_back(dm);
    region.push_back(r);
    start.push_back(x);
    direction.push_back(u);
  }
};

//==============================================================================
//! Traces straight paths through the model, applying boundary conditions,
//! and splits them into segments by cell instance and source-region mesh
//! bin, as random ray does (RandomRay::event_advance_ray() and
//! RandomRay::attenuate_flux()).
//!
//! Theory: docs/source/methods/rmc.rst, methods_rmc_tracer.
//==============================================================================

//==============================================================================
//! Exact fast path of the tracer for an axially invariant pin cell or lattice
//! of pins: a box with reflective faces, one z-cylinder per pin and a regular
//! nx x ny mesh of source regions over the box. Paths are stepped analytically from one
//! crossing to the next (mesh lines, the cylinder, the faces with
//! reflection), which gives the same breakpoints, regions, materials and
//! directions as the CSG tracer. The table of (mesh cell, inside) pieces is
//! filled once from the CSG tracer (fast_pin_setup).
//==============================================================================

//! After g.event_cross_surface() in a RowScope: if the crossing reflected at
//! one of the cell's x faces inside the row, turn it into a crossing into the
//! neighbouring pin (pin updated, g relocated). True if it did.
bool row_cross(Particle& g, double ux_before, int& pin);

struct FastPin {
  bool on {false};
  double x0, x1, y0, y1, z0, z1, cx, cy, R, px, py;
  int nx, ny;
  //! lattice: mx x my pins of pitch wx, wy fill the box (1 x 1: a single pin with its cylinder at (cx, cy), the
  //! first pin's otherwise); the mesh divides every pin alike and every cylinder may hold another material
  int mx {1}, my {1};
  double wx, wy;
  vector<double> cxm, cym; //!< the cylinder's centre for every mesh column and row
  vector<int64_t> region; //!< [(iy*nx + ix)*2 + inside]
  vector<int32_t> material;
  vector<double> sqrtkT, dm;
  size_t at(int ix, int iy, int in) const { return (static_cast<size_t>(iy) * nx + ix) * 2 + in; }
};
FastPin& fast_pin();

//! Fill the fast path's piece table from the CSG tracer and switch it on
void fast_pin_setup(const FrozenField& field, double x0, double x1, double y0,
  double y1, double z0, double z1, double cx, double cy, double R, int nx, int ny,
  int mx = 1, int my = 1);

//! Trace n random paths of length L with both tracers; out = {segments
//! compared, mismatched regions or materials, max |length difference|, max
//! end-position difference, CSG seconds, fast seconds}
void fast_pin_check(const FrozenField& field, int n, double L, uint64_t seed, double* out);

class CharacteristicTracer {
public:
  explicit CharacteristicTracer(const FrozenField& field);

  //! Trace from r in direction u (for the backward characteristic, u is
  //! minus the incident direction) until the path leaves through a vacuum
  //! boundary or max_segments segments have been recorded. The same as
  //! begin(r, u) followed by one extend(max_segments, out).
  //! \param r             Start point; must be inside the geometry
  //! \param u             Unit direction
  //! \param max_segments  Upper bound on out.size()
  //! \param out           Cleared, then filled
  void trace(Position r, Direction u, int max_segments, SegmentList& out);

  //! Start a path at r in direction u, to be read in chunks with extend().
  void begin(Position r, Direction u);

  //! Clear out and fill it with the next segments of the path, at most
  //! max_segments of them. out.ends_in_vacuum is set on the chunk that holds
  //! the path's last segment; after that, done() is true.
  void extend(int max_segments, SegmentList& out);

  //! True once every segment of a path that left through vacuum was returned
  bool done() const { return ended_ && next_ == pending_.size(); }

private:
  //! Trace one cell crossing: its segments (split by mesh bin) go into
  //! pending_, and the particle moves to the surface and crosses it.
  void step();
  //! The fast path's step: one segment to the next crossing
  void fast_step(SegmentList& dst);

  bool fast_ {false};        //!< this path uses the fast path
  Position fr_;              //!< fast path: position, direction, piece
  Direction fu_;
  int fix_ {0}, fiy_ {0}, fin_ {0};
  bool row_ {false};         //!< the path runs in the row (row_mode() at begin)
  int pin_ {0};              //!< the row's pin of the fast path's position

  const FrozenField& field_;
  Particle p_;               //!< scratch particle, reused between paths
  SegmentList pending_;      //!< segments of the current cell crossing
  int next_ {0};             //!< next segment of pending_ to return
  bool ended_ {true};        //!< the path left through a vacuum boundary
  vector<int> bins_;         //!< scratch for Mesh::bins_crossed
  vector<double> fractions_; //!< scratch for Mesh::bins_crossed
  int32_t last_cell_ {-1};   //!< cell id and instance of the last step,
  int32_t last_inst_ {-1};   //!< with their mesh and region table
  int32_t last_mesh_ {-2};
  const vector<int64_t>* last_dense_ {nullptr};
};

} // namespace rmc
} // namespace openmc

#endif // OPENMC_RMC_TRACER_H
