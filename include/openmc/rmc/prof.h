#ifndef OPENMC_RMC_PROF_H
#define OPENMC_RMC_PROF_H

#include <chrono>
#include <cstdlib>

namespace openmc {
namespace rmc {

//! Coarse wall-clock profile of the RMC kernels (RMC_PROF=1 enables it).
//! Slots: 0 add-back total, 1 add-back tracing, 2 add-back images,
//! 3 add-back sweeps, 4 flights total, 5 flight path tallies,
//! 6 long rays total, 7 two-collision sums, 8-15 free.
struct Prof {
  double t[16] {};
  long n[16] {};
  bool on {std::getenv("RMC_PROF") != nullptr};
};
inline Prof& prof()
{
  static Prof p;
  return p;
}
struct ProfScope {
  int slot;
  std::chrono::steady_clock::time_point t0;
  explicit ProfScope(int s) : slot(s)
  {
    if (prof().on)
      t0 = std::chrono::steady_clock::now();
  }
  ~ProfScope()
  {
    if (prof().on) {
      prof().t[slot] +=
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      ++prof().n[slot];
    }
  }
};

} // namespace rmc
} // namespace openmc

#endif
