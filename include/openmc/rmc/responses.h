//! \file responses.h
//! \brief Microscopic reaction-rate responses of the regional tallies
//! (depletion rates): a list of (nuclide, kind) of one material.

#ifndef OPENMC_RMC_RESPONSES_H
#define OPENMC_RMC_RESPONSES_H

#include <cstdint>
#include <vector>

#include "openmc/rmc/xs_probe.h"

namespace openmc {
namespace rmc {

//! Responses scored by the expected-value bank tally and the cone's first
//! flight: response x is the microscopic cross section of kind[x] (0 fission,
//! 1 absorption, 2 unity (flux), 3 nu-fission) of nuclide nuc[x] in material
//! mat, zero in every other material. Each nuclide must belong to mat.
struct ResponseSet {
  int32_t mat {-1};
  std::vector<int> nuc, kind;
  //! optional incident-energy window [elo, ehi) of each response (eV; empty:
  //! no window), e.g. a response's fast range (round 23, the offset scan)
  std::vector<double> elo, ehi;
  int size() const { return static_cast<int>(nuc.size()); }
};

inline ResponseSet& responses()
{
  static ResponseSet r;
  return r;
}

//! Values of the responses at the probe's last total() state (material mat)
inline void response_values(const XsProbe& probe, int32_t mat, double* out)
{
  const ResponseSet& rs = responses();
  const bool in = mat == rs.mat;
  const bool win = !rs.elo.empty();
  const double E = probe.E();
  for (int x = 0; x < rs.size(); ++x) {
    if (!in || (win && (E < rs.elo[x] || E >= rs.ehi[x]))) {
      out[x] = 0.0;
      continue;
    }
    if (rs.kind[x] == 2) {
      out[x] = 1.0;
      continue;
    }
    const auto& mi = probe.particle().neutron_xs(rs.nuc[x]);
    out[x] = rs.kind[x] == 0 ? mi.fission : (rs.kind[x] == 1 ? mi.absorption : mi.nu_fission);
  }
}

} // namespace rmc
} // namespace openmc

#endif // OPENMC_RMC_RESPONSES_H
