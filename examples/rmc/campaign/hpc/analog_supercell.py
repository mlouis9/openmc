"""Analog CE replica of an n x n supercell of the graphite pincell (RMC_PITCH, reflective on
every face): per-pin fuel capture (absorption less fission), U-238 (n,gamma) and fission, each
per neutron produced in the whole supercell, with the problem's matched physics (problems.py).

The 1 x 1 case is the pincell of gates/analog_capture.py. Particles per batch scale with the number
of pins (20 000 per pin), so the work per pin is constant and the per-pin replica variance against
n measures how analog's pin-wise rates scale with the system (source correlation between pins and
between generations included, since every replica is an independent eigenvalue run).

    python analog_supercell.py N SEED OUT.json [--batches 120 --inactive 30 --per-pin 20000]
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import openmc  # noqa: E402
import problems  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('n', type=int)
ap.add_argument('seed', type=int)
ap.add_argument('out')
ap.add_argument('--batches', type=int, default=120)
ap.add_argument('--inactive', type=int, default=30)
ap.add_argument('--per-pin', type=int, default=20000)
a = ap.parse_args()

P, H, n = problems.PITCH, problems.HEIGHT, a.n
fuel, mod = problems.materials()
box = problems.box_region(n * P / 2, n * P / 2, H / 2)     # resets the automatic ids: build it first
pin = openmc.ZCylinder(r=problems.R_FUEL)
c_f = openmc.Cell(fill=fuel, region=-pin)
c_m = openmc.Cell(fill=mod, region=+pin)
u = openmc.Universe(cells=[c_f, c_m])
lat = openmc.RectLattice()
lat.lower_left = (-n * P / 2, -n * P / 2)
lat.pitch = (P, P)
lat.universes = [[u] * n for _ in range(n)]
root = openmc.Universe(cells=[openmc.Cell(fill=lat, region=box)])
geom = openmc.Geometry(root)
s = openmc.Settings()
s.run_mode = 'eigenvalue'
s.particles, s.batches, s.inactive, s.seed = a.per_pin * n * n, a.batches, a.inactive, a.seed
s.source = openmc.IndependentSource(space=openmc.stats.Box((-n * P / 2, -n * P / 2, -H / 2),
                                                          (n * P / 2, n * P / 2, H / 2)),
                                    constraints={'fissionable': True})
problems.matched_physics(s)
t1 = openmc.Tally(name='pins')
t1.filters = [openmc.DistribcellFilter(c_f)]
t1.scores = ['absorption', 'fission']
t2 = openmc.Tally(name='u238')
t2.filters = [openmc.DistribcellFilter(c_f)]
t2.nuclides = ['U238']
t2.scores = ['(n,gamma)']
t3 = openmc.Tally(name='all')
t3.scores = ['nu-fission']
m = openmc.Model(geometry=geom, materials=openmc.Materials([fuel, mod]), settings=s,
                 tallies=openmc.Tallies([t1, t2, t3]))
wd = Path(a.out).parent / f'run_n{n}_s{a.seed}'
t0 = time.perf_counter()
sp_path = m.run(cwd=wd, output=False, threads=1)
dt = time.perf_counter() - t0
with openmc.StatePoint(sp_path) as sp:
    k = sp.keff
    pm = sp.get_tally(name='pins').mean.reshape(n * n, 2)
    ug = sp.get_tally(name='u238').mean.ravel()
    Pt = float(sp.get_tally(name='all').mean.ravel()[0])
    ta = float(sp.runtime['active batches'])
res = dict(n=n, seed=a.seed, k=k.n, k_sd=k.s, production=Pt, capture=((pm[:, 0] - pm[:, 1]) / Pt).tolist(),
           u238_ng=(ug / Pt).tolist(), fission=(pm[:, 1] / Pt).tolist(), time=dt, time_active=ta,
           particles=s.particles, batches=a.batches, inactive=a.inactive)
Path(a.out).write_text(json.dumps(res))
for f in wd.glob('*.h5'):
    f.unlink()
print(f'n {n} seed {a.seed}: k {k.n:.5f}, {dt:.0f} s', flush=True)
