"""Analog CE replica of the graphite pincell (RMC_PITCH): U-238 capture (absorption less
fission of U-238) in the fuel per neutron produced (patch 0098; the 0097 version tallies
the whole fuel's capture, analog_capture.py)."""
import json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, '/home/claude/ommc/examples/rmc')
import openmc, problems
seed, out = int(sys.argv[1]), sys.argv[2]
model, mesh = problems.graphite_pincell()
m = openmc.Model(geometry=model.geometry, materials=model.materials, settings=model.settings)
m.settings.particles, m.settings.batches, m.settings.inactive, m.settings.seed = 20000, 120, 20, seed
t1 = openmc.Tally(name='fuel')
t1.filters = [openmc.CellFilter([problems.CELL_FUEL])]
t1.scores = ['absorption', 'fission']
t1.nuclides = ['U238']
t2 = openmc.Tally(name='all')
t2.scores = ['nu-fission']
m.tallies = openmc.Tallies([t1, t2])
t0 = time.perf_counter()
sp_path = m.run(cwd=Path(out).parent / f'rep{seed}', output=False, threads=1)
dt = time.perf_counter() - t0
with openmc.StatePoint(sp_path) as sp:
    k = sp.keff
    f = sp.get_tally(name='fuel')
    mf = f.mean.ravel()
    P = float(sp.get_tally(name='all').mean.ravel()[0])
    ta = float(sp.runtime['active batches'])
cap = mf[0] - mf[1]
res = dict(k=k.n, k_sd=k.s, capture=cap, production=P, R=cap / P, time=dt, time_active=ta,
           particles=20000, batches=120, inactive=20)
Path(out).write_text(json.dumps(res))
print(f'seed {seed}: k {k.n:.5f}, R_c {cap / P:.6f}, {dt:.0f} s ({ta:.0f} active)', flush=True)
