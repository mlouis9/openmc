"""Analog CE replicas for a pitch/mesh selected by RMC_PITCH/RMC_MESH_N, in the
format of stage8.reference (k and normalized fission by fuel region, times)."""
import json, sys, time
from pathlib import Path
import h5py, numpy as np
sys.path.insert(0, '/home/claude/ommc/examples/rmc')
import openmc, problems
field, seed, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
with h5py.File(field) as f:
    mat = f['regions/material_id'][()]; mb = f['regions/mesh_bin'][()]
idx = np.flatnonzero(mat == problems.MAT_FUEL); mbins = mb[idx]
model, mesh = problems.graphite_pincell()
m = openmc.Model(geometry=model.geometry, materials=model.materials, settings=model.settings)
m.settings.particles, m.settings.batches, m.settings.inactive, m.settings.seed = 20000, 120, 20, seed
t = openmc.Tally(name='fuel_fission')
t.filters = [openmc.CellFilter([problems.CELL_FUEL]), openmc.MeshFilter(mesh)]
t.scores = ['fission', 'nu-fission']
m.tallies = openmc.Tallies([t])
t0 = time.perf_counter()
sp_path = m.run(cwd=Path(out).parent / f'rep{seed}', output=False, threads=1)
dt = time.perf_counter() - t0
with openmc.StatePoint(sp_path) as sp:
    k = sp.keff; mean = sp.get_tally(name='fuel_fission').mean.reshape(-1, 2)
    ta = float(sp.runtime['active batches'])
r, nr = mean[mbins, 0], mean[mbins, 1]
res = dict(regions=idx.tolist(), replicas=[dict(k=k.n, k_sd=k.s, rates=(r / r.sum()).tolist(),
           nu_rates=(nr / nr.sum()).tolist(), time=dt, time_active=ta)], particles=20000, batches=120, inactive=20)
Path(out).write_text(json.dumps(res))
print(f'seed {seed}: k {k.n:.5f} +- {k.s:.5f}, {dt:.0f} s ({ta:.0f} active), {len(idx)} fuel regions', flush=True)
