"""Checks of the lattice against the single pin and against OpenMC's geometry.

    python3 test_lattice.py --xs XS --work DIR [--tables T.npz --field GEO]

1. C++: the analytic tracer of a 3 x 3 lattice with two fuels and an empty pin against OpenMC's own ray tracing (segments, regions,
   lengths).
2. With the tables and the region keys of a pin cell of the same mesh: the residual kernel on a 2 x 3 lattice of that pin, whose fuel
   is entered as two materials, at the same states as on the pin; the tables of the lattice are the pin's, copied. Both must agree to
   single precision in every pin.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parent / 'snapfield')]


def lattice(work, name, pins, fuels):
    p = work / f'{name}.json'
    p.write_text(json.dumps(dict(pins=pins, fuels=fuels)))
    os.environ['RMC_LATTICE'] = str(p)


def tracer(a):
    import openmc.lib.rmc as rmc
    import geometry
    import pipeline
    import problems
    lattice(a.work, 'three', [[0, 1, 0], [1, -1, 0], [0, 0, 1]], ['fresh', 4.5])
    geometry.write(a.work / 'three', a.xs)
    model, mesh = problems.lattice()
    P, N, g = problems.PITCH, problems.MESH_N, a.work / 'three'
    with pipeline.ce_session(model, mesh, a.work / 'csg'):
        rmc.field_load(g / 'rmc_field.h5', g / 'rmc_lifts.h5', g / 'rmc_volumes.h5')
        rmc.fast_lattice_setup((0, 3 * P, 0, 3 * P, -1, 1), problems.R_FUEL, (3 * N, 3 * N), (3, 3))
        r = rmc.fast_pin_check(4000, 60.0, 3)
    print('tracer:', r)
    assert r['mismatches'] == 0 and r['dpos'] < 1e-9


def tiled(z, pin, lat):
    """The pin's tables on every pin of the lattice, per birth of the whole."""
    rep, op = pin.representatives()
    at = np.searchsorted(z['reps'], rep)

    def full(q):
        out = np.empty(q.shape[:2] + (pin.R,), np.float32)
        for k, (_, sw, fx, fy) in enumerate(pin.maps):
            r = np.flatnonzero(op == k)
            y = q[:, :, at[r]]
            a, b, d, g = (2, 1, 4, 3) if sw else (1, 2, 3, 4)
            sx, sy = (fy, fx) if sw else (fx, fy)
            out[:, :, r] = np.stack([y[:, 0], sx * y[:, a], sy * y[:, b], y[:, d], y[:, g], fx * fy * y[:, 5]], 1)
        return out
    u = np.unique(lat.representatives()[0])
    where = np.zeros(lat.R, int)
    b = np.flatnonzero(lat.mod >= 0)
    where[lat.mod[b]] = b
    b, j = np.nonzero(lat.fuel >= 0)
    where[lat.fuel[b, j]] = b
    b = where[u]
    loc = (b // lat.N[0] % lat.nl) * lat.nl + b % lat.N[0] % lat.nl
    r = np.where(lat.ring[u] < 0, pin.mod[loc], pin.fuel[loc, lat.ring[u]])
    return dict(e=z['e'], reps=u, qs=full(z['qs'])[:, :, r] / lat.npins, qf=z['qf'][:, at[r]] / lat.npins, fl=full(z['fl'])[:, :, r] / lat.npins, k=z['k'], births=z['births'], rings=z['rings'])


def kernel(a):
    import fastres as fr
    import geometry
    import proposal
    import snap_field as sf
    os.environ.pop('RMC_LATTICE', None)
    z = dict(np.load(a.tables))
    F = fr.Fast(a.tables, a.field, a.xs, fr.composition(None))
    lattice(a.work, 'rect', [[0, 1, 0], [0, 0, 1]], ['fresh', 'fresh'])
    geometry.write(a.work / 'rect', a.xs)
    np.savez(a.work / 'rect.npz', **tiled(z, F.cell, sf.cell(a.work / 'rect', tuple(z['rings']))))
    G = fr.Fast(a.work / 'rect.npz', a.work / 'rect', a.xs, fr.composition(None))
    c, rng, n = F.cell, np.random.default_rng(3), 3000
    M = proposal.Map(c.P, float(c.rr[-1]), float(c.V.sum()), emax=float(F.e[-1]))
    X, E, O = M.state(rng.integers(2, size=n), rng.random((n, 5)), rng)
    y = F(X, E, O, a=(1.0, 0.9), M=24, M2=768, seed=5)[:, 0]
    for p in range(G.cell.npins):
        s = np.array([(p % 3 + 0.5) * c.p, (p // 3 + 0.5) * c.p])
        d = G(X + s, E, O, a=(1.0, 0.9), M=24, M2=768, seed=5)[:, 0] * G.cell.npins - y
        r = np.abs(d * E).max() / np.abs(y * E).mean()
        print(f'kernel: pin {p}, largest difference over the mean residual {r:.1e}')
        assert r < 5e-3


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--xs', default=os.environ.get('OPENMC_CROSS_SECTIONS'))
    ap.add_argument('--work', type=Path, required=True)
    ap.add_argument('--tables')
    ap.add_argument('--field')
    a = ap.parse_args()
    a.work = a.work.resolve()
    a.work.mkdir(parents=True, exist_ok=True)
    if a.tables:
        kernel(a)
    tracer(a)
    print('ok')
