"""Analog eigenvalue replica of the lattice of RMC_LATTICE (problems.lattice) with the responses RMC_RESPONSES in every fuel region,
in the format of campaign/hpc/analog_supercell.py that pool.py reads.

    python3 analog.py SEED OUT.json [--batches 120 --inactive 30 --per-pin 20000 --threads 1]
"""
import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import openmc                                             # noqa: E402
import problems                                           # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('seed', type=int)
    ap.add_argument('out')
    ap.add_argument('--batches', type=int, default=120)
    ap.add_argument('--inactive', type=int, default=30)
    ap.add_argument('--per-pin', type=int, default=20000)
    ap.add_argument('--threads', type=int, default=1)
    a = ap.parse_args()
    pins, _ = problems.lattice_spec()
    model, mesh = problems.lattice(a.per_pin * pins.size, a.batches, a.inactive, a.seed)
    fuels = [m for m in model.materials if m.id != problems.MAT_MOD]
    dens = [m.get_nuclide_atom_densities() for m in fuels]
    f = [openmc.MeshFilter(mesh), openmc.MaterialFilter(fuels)]
    tl, resp = [], os.environ['RMC_RESPONSES'].split(',')
    t = openmc.Tally(name='all')
    t.scores = ['nu-fission']
    tl.append(t)
    for x in resp:
        t = openmc.Tally(name=x)
        t.filters = f
        if x == 'flux':
            t.scores = ['flux']
        else:
            n, k = x.split(':')
            t.nuclides, t.scores = [n], [{'f': 'fission', 'a': 'absorption'}[k]]
        tl.append(t)
    model.tallies = openmc.Tallies(tl)
    wd = Path(a.out).resolve().parent / f'run_s{a.seed}'
    t0 = time.perf_counter()
    sp_ = model.run(cwd=wd, output=False, threads=a.threads)
    dt = time.perf_counter() - t0
    with openmc.StatePoint(sp_) as sp:
        k, ta = sp.keff, float(sp.runtime['active batches'])
        P = float(sp.get_tally(name='all').mean.ravel()[0])
        out = {}
        for x in resp:
            y = sp.get_tally(name=x).mean.reshape(-1, len(fuels)) / P
            if x != 'flux':
                y = y / np.array([float(d.get(x.split(':')[0], np.inf)) for d in dens])
            out[x] = y.sum(1).tolist()
    Path(a.out).write_text(json.dumps(dict(seed=a.seed, k=k.n, k_sd=k.s, production=P, time=dt, time_active=ta * a.threads, particles=a.per_pin * pins.size,
                                           batches=a.batches, inactive=a.inactive, pins=pins.tolist(), resp_mesh=out)))
    shutil.rmtree(wd)
    print(f'seed {a.seed}: k {k.n:.5f} +- {k.s:.5f}, {dt:.0f} s', flush=True)


if __name__ == '__main__':
    main()
