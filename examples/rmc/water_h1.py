"""Hydrogen-1 for the water-moderated benchmark (RMC_MODERATOR=water).

The local no-inelastic library has no hydrogen, so H1 is processed here from
the ENDF/B-VIII.0 beta6 evaluation shipped with NJOY2016's tests, in the same
form as the library's other nuclides: one temperature label ('294K', the
problems' temperature), point cross sections tabulated directly from the
evaluation's resonance-free elastic and capture data on a grid refined to at
most 1% lethargy spacing (so linear interpolation reproduces the evaluation),
no redundant total (MT1), capture without photon products, and the elastic
CM angular distribution as linear-linear tables (with their CDFs) instead of
Legendre series, which is what OpenMC's samplers and the RMC densities
(rmc::elastic_stationary, elastic_below) read.

The atomic weight ratio is set to 1.0009 (the evaluation's is 0.99917):
OpenMC samples a stationary target only for A > 1 (problems.matched_physics
sets the free-gas threshold so that every tabulated energy is above it), and
the stationary kinematics with A slightly above 1 differ from hydrogen's by
terms of order 1e-3 in the energy transfer. The analog and the RMC read the
same file, so the benchmark is exact for the nuclide as defined here.

Usage: python water_h1.py ENDF_FILE OUT_H5 [CROSS_SECTIONS_XML] [--as-built]
(--as-built reproduces the file the water benchmark ran with; see to_tabular)
"""
import sys

import numpy as np
import openmc.data
from openmc.data import K_BOLTZMANN

T = 294.0
AWR = 1.0009


def refine(x, du=0.01):
    """The grid x with points added so that no interval exceeds du in lethargy."""
    out = [x[:1]]
    for a, b in zip(x[:-1], x[1:]):
        if a > 0.0 and b > a:
            n = int(np.ceil(np.log(b / a) / du))
            if n > 1:
                out.append(a * np.exp(np.log(b / a) * np.arange(1, n) / n))
        out.append([b])
    g = np.concatenate(out)
    return np.unique(g)


def to_tabular(adist, as_built=False):
    """Legendre CM distributions as linear-linear tables (201 cosines) with
    CDFs. as_built: the benchmark's file, which summed a_l P_l without the
    (2l + 1)/2 factors before normalizing (a CM anisotropy about three times
    weaker in its P1 term than the evaluation's; |a_1| <= 0.016 up to 20 MeV,
    so the two differ by under 4% in the pdf at 20 MeV and far less below)."""
    mu = np.linspace(-1.0, 1.0, 201)
    tabs = []
    for d in adist.mu:
        if isinstance(d, openmc.data.Tabular):
            tabs.append(d)
            continue
        if as_built:
            p = np.polynomial.legendre.legval(mu, np.asarray(d.coefficients, float))
        else:
            p = np.asarray(d(mu), float)
        p = np.maximum(p, 0.0)
        t = openmc.data.Tabular(mu, p, 'linear-linear')
        t.normalize()
        c = np.concatenate([[0.0], np.cumsum(0.5 * (t.p[1:] + t.p[:-1]) * np.diff(t.x))])
        t.c = c / c[-1]
        tabs.append(t)
    return openmc.data.AngleDistribution(adist.energy, tabs)


def main(endf, out, xml=None, as_built=False):
    h = openmc.data.IncidentNeutron.from_endf(endf)
    # the redundant total is recomputed by OpenMC; the ENDF evaluation is not
    # exportable to HDF5 and is not needed
    old = '0K'                                   # from_endf's label
    base = np.unique(np.concatenate([np.asarray(rx.xs[old].x) for rx in h.reactions.values()]))
    if 1 in h.reactions:
        del h.reactions[1]
    if hasattr(h, "_evaluation"):
        del h._evaluation
    label = f'{int(round(T))}K'
    grid = refine(base)
    h.energy = {label: grid}
    h.kTs = [T * K_BOLTZMANN]
    for mt, rx in h.reactions.items():
        xs = rx.xs[old]
        rx.xs = {label: openmc.data.Tabulated1D(grid, xs(grid))}
        if mt == 102:
            rx.products = []
    el = h.reactions[2]
    for prod in el.products:
        for dist in prod.distribution:
            if hasattr(dist, 'angle') and dist.angle is not None:
                dist.angle = to_tabular(dist.angle, as_built)
    h.atomic_weight_ratio = AWR
    h.export_to_hdf5(out, 'w')
    if xml:
        lib = openmc.data.DataLibrary.from_xml(xml)
        if not any(e['materials'] == ['H1'] for e in lib.libraries):
            lib.register_file(out)
            lib.export_to_xml(xml)
    print(f'H1: {grid.size} energies, awr {AWR}, written to {out}')


if __name__ == '__main__':
    a = [x for x in sys.argv[1:] if x != '--as-built']
    main(*a, as_built='--as-built' in sys.argv)
