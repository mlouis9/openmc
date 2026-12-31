"""The cone correction's share of the injection's balancing law, for snapfield/first_flight.py --cone.

Inside a production run of the field: RMC_LAB=cone_law CONE_LAW=OUT.npz[,samples] bash production/run_lat.sh NAME ...
Writes the composition and the lattice, the correction's rates (the cone part of a --const-fixed file), the expected children of the correction's first flights and its own emission per band and material (fuel,
moderator), per unit a_s, with standard errors over 40 blocks."""
import json
import os
import sys

import numpy as np


def run(backend, state, cfg):
    rmc = backend.rmc
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'snapfield'))
    from first_flight import band_edges
    import openmc.lib
    out, _, n = os.environ['CONE_LAW'].partition(',')
    n, ob = int(n or 20_000_000), band_edges()
    fis = {'U233', 'U235', 'U238', 'Pu239', 'Pu241'}
    rmc.set_child_cells(ob, [0 if fis & set(m.nuclides) else 1 for m in openmc.lib.materials.values()])
    x, xl, R, Rx = [], [], [], []
    for b in range(40):
        X, L, r = rmc.cone_first_flight(n // 40, seed=310_000_007 + 104729 * b)
        x.append(rmc.cone_cells()); xl.append((X, L)); R.append(np.array(r, float))
        if rmc.responses_n() > 0:
            Rx.append(np.array(rmc.cone_first_flight.last_rx, float))
    x, xl = np.array(x), np.array(xl)
    comp = [{}, {}]                                     # moderator, fuel, as OpenMC holds them
    for m in openmc.lib.materials.values():
        comp[1 if fis & set(m.nuclides) else 0].update(zip(m.nuclides, map(float, m.densities)))
    np.savez(out, comp=json.dumps(comp), cells=x.mean(0), se=x.std(0, ddof=1) / 40 ** 0.5, X=xl[:, 0].mean(), L=xl[:, 1].mean(), E_EDGES=ob, samples=n,
             X_se=xl[:, 0].std(ddof=1) / 40 ** 0.5, L_se=xl[:, 1].std(ddof=1) / 40 ** 0.5, R=np.mean(R, 0), Rx=np.mean(Rx, 0) if Rx else np.zeros(0),
             pitch=float(os.environ.get('RMC_PITCH', 3.0)), mesh=int(os.environ.get('RMC_MESH_N', 28)))
    net = x[:, 0, :, :-1].sum((1, 2)) - x[:, 1].sum((1, 2))
    print(f'  cone law: X {xl[:, 0].mean():+.3e} L {xl[:, 1].mean():+.3e} +- {xl[:, 1].std(ddof=1) / 40 ** 0.5:.1e}, '
          f'net of the scattering cells {net.mean():+.3e} +- {net.std(ddof=1) / 40 ** 0.5:.1e}, written {out}', flush=True)
    sys.stdout.flush()
    os._exit(0)
