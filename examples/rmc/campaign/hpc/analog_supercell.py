"""Analog CE replica of an n x n supercell of the graphite pincell (RMC_PITCH, reflective on
every face): per-pin fuel capture (absorption less fission), U-238 (n,gamma) and fission, each
per neutron produced in the whole supercell, with the problem's matched physics (problems.py).

The 1 x 1 case is the pincell of gates/analog_capture.py. Particles per batch scale with the number
of pins (20 000 per pin), so the work per pin is constant and the per-pin replica variance against
n measures how analog's pin-wise rates scale with the system (source correlation between pins and
between generations included, since every replica is an independent eigenvalue run).

    python analog_supercell.py N SEED OUT.json [--batches 120 --inactive 30 --per-pin 20000] [--mesh]

--mesh (n = 1 only) adds U-238 (n,gamma) on the fuel cell by bin of the source-region mesh
(problems.source_region_mesh(MESH_N), RMC_MESH_N = 28 for g30): the same fuel regions as production's
per-region capture, for gates/region_compare.py.

--collisions adds the total collision rate of the whole problem, split by energy band (thermal below
0.625 eV, epithermal to 100 keV, fast above), and writes L = collisions per neutron produced. L sets
how slowly the one-collision RMC iteration moves its slow spatial modes: a mode of dominance ratio DR
decays per RMC generation by about 1 - (1 - DR)/L (reports/RMC_Twenty_Report.tex).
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
ap.add_argument('--mesh', action='store_true')
ap.add_argument('--collisions', action='store_true')
ap.add_argument('--responses', action='store_true',
                help='with --mesh: the depletion responses of RMC_RESPONSES (nuclide:f fission, nuclide:a absorption, flux) on '
                     'the fuel by mesh bin, divided by the nuclide\'s atom density (micro rates, as responses.py), per neutron '
                     'produced (round 19)')
a = ap.parse_args()

P, H, n = problems.PITCH, problems.HEIGHT, a.n
mesh = problems.source_region_mesh(problems.MESH_N) if (a.mesh and a.n == 1) else None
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
tl = [t1, t2, t3]
if a.collisions:
    t5 = openmc.Tally(name='collisions')
    t5.filters = [openmc.EnergyFilter([1e-5, 0.625, 1.0e5, 2.0e7])]
    t5.scores = ['total']
    tl.append(t5)
if mesh is not None:
    t4 = openmc.Tally(name='u238_mesh')
    t4.filters = [openmc.CellFilter([c_f]), openmc.MeshFilter(mesh)]
    t4.nuclides = ['U238']
    t4.scores = ['(n,gamma)']
    tl.append(t4)
RESP = []
if a.responses and mesh is not None:
    dens = fuel.get_nuclide_atom_densities()
    for tok in os.environ['RMC_RESPONSES'].split(','):
        tok = tok.strip()
        t = openmc.Tally(name='resp_' + tok)
        t.filters = [openmc.CellFilter([c_f]), openmc.MeshFilter(mesh)]
        base_ = tok
        if '@' in tok:
            # incident-energy window 'lo/hi' in eV (round 23), as responses.parse_token
            base_, w_ = tok.split('@')
            t.filters.append(openmc.EnergyFilter([float(v) for v in w_.split('/')]))
        if base_ == 'flux':
            t.scores = ['flux']; nd = 1.0
        else:
            nuc, k = base_.split(':')
            t.nuclides = [nuc]
            t.scores = [{'f': 'fission', 'a': 'absorption'}[k]]
            nd = float(dens[nuc])
        tl.append(t); RESP.append((tok, nd))
m = openmc.Model(geometry=geom, materials=openmc.Materials([fuel, mod]), settings=s,
                 tallies=openmc.Tallies(tl))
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
    um = sp.get_tally(name='u238_mesh').mean.ravel() if mesh is not None else None
    cl = sp.get_tally(name='collisions').mean.ravel() if a.collisions else None
    rm = {tok: sp.get_tally(name='resp_' + tok).mean.ravel() for tok, _ in RESP}
res = dict(n=n, seed=a.seed, k=k.n, k_sd=k.s, production=Pt, capture=((pm[:, 0] - pm[:, 1]) / Pt).tolist(),
           u238_ng=(ug / Pt).tolist(), fission=(pm[:, 1] / Pt).tolist(), time=dt, time_active=ta,
           particles=s.particles, batches=a.batches, inactive=a.inactive)
if um is not None:
    res['u238_ng_mesh'] = (um / Pt).tolist()
if cl is not None:
    # per neutron produced: the tallies are per source neutron, whose production is Pt (about k)
    res['collisions_by_band'] = (cl / Pt).tolist()
    res['L'] = float(cl.sum() / Pt)
if RESP:
    res['resp_mesh'] = {tok: (rm[tok] / Pt / nd).tolist() for tok, nd in RESP}
Path(a.out).write_text(json.dumps(res))
for f in wd.glob('*.h5'):
    f.unlink()
print(f'n {n} seed {a.seed}: k {k.n:.5f}, {dt:.0f} s', flush=True)
