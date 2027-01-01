//! \file responses.h
//! \brief Microscopic reaction-rate responses of the regional tallies
//! (depletion rates): a list of (nuclide, kind) of one material.

#ifndef OPENMC_RMC_RESPONSES_H
#define OPENMC_RMC_RESPONSES_H

#include <algorithm>
#include <cstdint>
#include <vector>

#include "openmc/material.h"
#include "openmc/rmc/xs_probe.h"

namespace openmc {
namespace rmc {

//! Responses scored by the expected-value bank tally and the cone's first
//! flight: response x is the microscopic cross section of kind[x] (0 fission,
//! 1 absorption, 2 unity (flux), 3 nu-fission) of nuclide nuc[x] in material
//! mat and the materials `more`, zero in every other material.
struct ResponseSet {
  int32_t mat {-1};
  //! further materials with the same responses (the other fuels of a lattice)
  std::vector<int32_t> more;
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

//! Whether material mat holds nuclide nuc
inline bool holds(int32_t mat, int nuc)
{
  const auto& v = model::materials[mat]->nuclide_;
  return std::find(v.begin(), v.end(), nuc) != v.end();
}

//! Values of the responses at the probe's last total() state (material mat)
inline void response_values(const XsProbe& probe, int32_t mat, double* out)
{
  const ResponseSet& rs = responses();
  bool in = mat == rs.mat;
  for (size_t i = 0; i < rs.more.size() && !in; ++i)
    in = mat == rs.more[i];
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
    if (!rs.more.empty() && !holds(mat, rs.nuc[x])) {
      out[x] = 0.0; // not in this material: the probe holds another state's value
      continue;
    }
    const auto& mi = probe.particle().neutron_xs(rs.nuc[x]);
    out[x] = rs.kind[x] == 0 ? mi.fission : (rs.kind[x] == 1 ? mi.absorption : mi.nu_fission);
  }
}

} // namespace rmc
} // namespace openmc

#endif // OPENMC_RMC_RESPONSES_H
