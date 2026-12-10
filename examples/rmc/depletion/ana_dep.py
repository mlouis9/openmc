"""Analog replica with the depletion tallies of the campaign:
python ana_dep.py LATTICE COMP.json SEED OUT.json [particles batches inactive] [--no-tally]

Fuel-mesh tallies (track length) of each tracked nuclide's fission and
absorption, the fuel's nu-fission and flux, k per batch and run times.
LATTICE water|g126|fast|gd selects the moderator (and the 28 x 28 mesh for gd).
"""
import json
import os
import sys
import time
from pathlib import Path

lat, comp, seed, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), Path(sys.argv[4]).resolve()
rest = [a for a in sys.argv[5:] if not a.startswith('--')]
no_tally = '--no-tally' in sys.argv
npart = int(rest[0]) if len(rest) > 0 else 100000
nbat = int(rest[1]) if len(rest) > 1 else 50
ninact = int(rest[2]) if len(rest) > 2 else 20
os.environ['RMC_MODERATOR'] = {'water': 'water', 'gd': 'water', 'fast': 'fast', 'g126': 'graphite'}[lat]
if lat == 'fast':
    os.environ['RMC_GROUPS'] = 'FAST-8'
if lat == 'gd':
    os.environ['RMC_MESH_N'] = '28'
os.environ['RMC_FUEL_COMP'] = str(Path(comp).resolve())

import numpy as np
import openmc
sys.path.insert(0, '/home/claude/ommc/examples/rmc')
import problems as P

ACT = ['U234', 'U235', 'U236', 'U238', 'Np239', 'Pu239', 'Pu240', 'Pu241']
ABS = ['U237', 'I135', 'Xe135', 'Pm149', 'Sm149', 'Xe131', 'Rh103', 'Tc99', 'Cs133', 'Nd143',
       'Gd154', 'Gd155', 'Gd156', 'Gd157', 'Gd158']
dens = json.load(open(comp))
nucs = [n for n in ACT + ABS if dens.get(n, 0.0) > 0.0]

m, mesh = P.graphite_pincell(particles=npart, batches=nbat, inactive=ninact)
P.matched_physics(m.settings)
m.settings.seed = seed
if not no_tally:
    t1 = openmc.Tally(name='nuc')
    t1.filters = [openmc.CellFilter([P.CELL_FUEL]), openmc.MeshFilter(mesh)]
    t1.nuclides = nucs
    t1.scores = ['fission', 'absorption']
    t2 = openmc.Tally(name='tot')
    t2.filters = [openmc.CellFilter([P.CELL_FUEL]), openmc.MeshFilter(mesh)]
    t2.scores = ['nu-fission', 'flux']
    m.tallies = openmc.Tallies([t1, t2])
wd = out.parent / f'_w_{out.stem}'
wd.mkdir(parents=True, exist_ok=True)
t0 = time.perf_counter()
sp_path = m.run(cwd=wd, output=False, threads=1)
wall = time.perf_counter() - t0
res = dict(lattice=lat, comp=str(comp), seed=seed, particles=npart, batches=nbat, inactive=ninact, wall=wall,
           nuclides=nucs, atom_density={n: dens[n] for n in nucs})
with openmc.StatePoint(sp_path) as sp:
    res.update(k=sp.keff.n, k_sd=sp.keff.s, k_gen=np.asarray(sp.k_generation).tolist(),
               time_active=float(sp.runtime['active batches']),
               time_inactive=float(sp.runtime['inactive batches']),
               time_total=float(sp.runtime['total']))
    if not no_tally:
        a = sp.get_tally(name='nuc').mean.reshape(-1, len(nucs), 2)          # [mesh, nuc, (f, a)]
        b = sp.get_tally(name='tot').mean.reshape(-1, 2)                     # [mesh, (nf, flux)]
        res.update(nuc_rates=a.tolist(), tot_rates=b.tolist())
for f in wd.iterdir():
    f.unlink()
wd.rmdir()
out.write_text(json.dumps(res))
print(f'{out.name}: k {res["k"]:.5f} +/- {res["k_sd"]:.5f} wall {wall:.0f} s active {res["time_active"]:.0f} s')
