"""Analog power iteration of the pincell, batch by batch, for common-random-number
(CRN) comparisons between two compositions.

Writes per-batch k (k_generation) and per-batch fuel-region nu-fission (from the
difference of the tally's running sum between batches) for one composition and one
seed, so that two runs with the same seed and different RMC_ENRICH can be differenced
batch by batch.

Usage: RMC_MODERATOR=water RMC_ENRICH=3.1 python analog_crn.py OUTDIR SEED FIELD_H5
                         [--particles 20000 --batches 220 --inactive 20]
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import openmc
import openmc.lib

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import problems  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('outdir')
ap.add_argument('seed', type=int)
ap.add_argument('field')
ap.add_argument('--particles', type=int, default=20000)
ap.add_argument('--batches', type=int, default=220)
ap.add_argument('--inactive', type=int, default=20)
a = ap.parse_args()

with h5py.File(a.field) as f:
    mat = f['regions/material_id'][()]
    mb = f['regions/mesh_bin'][()]
mbins = mb[mat == problems.MAT_FUEL]

model, mesh = problems.graphite_pincell(particles=a.particles, batches=a.batches,
                                        inactive=a.inactive)
problems.matched_physics(model.settings)
model.settings.seed = a.seed
t = openmc.Tally(name='fuel_fission')
t.filters = [openmc.CellFilter([problems.CELL_FUEL]), openmc.MeshFilter(mesh)]
t.scores = ['nu-fission']
model.tallies = openmc.Tallies([t])
tag = os.environ.get('RMC_CRN_TAG', os.environ.get('RMC_ENRICH', 'def'))
wd = Path(a.outdir) / f'e{tag}_s{a.seed}'
wd.mkdir(parents=True, exist_ok=True)
model.export_to_model_xml(wd / 'model.xml')
cwd = os.getcwd()
os.chdir(wd)
t0 = time.perf_counter()
openmc.lib.init(['-s', '1'], output=False)
openmc.lib.simulation_init()
tal = [x for x in openmc.lib.tallies.values()][0]
prev = None
rows = []
ta = None
for b in range(a.batches):
    openmc.lib.next_batch()
    if b + 1 == a.inactive:
        ta = time.perf_counter()
    if b + 1 > a.inactive:
        s = np.array(tal.results[:, 0, 1], float)   # running SUM
        cur = s - (prev if prev is not None else 0.0)
        prev = s
        rows.append(cur[mbins])
openmc.lib.simulation_finalize()
t_act = time.perf_counter() - ta
sp = sorted(Path('.').glob('statepoint.*.h5'))[-1]
with h5py.File(sp) as f:
    kg = f['k_generation'][()]
openmc.lib.finalize()
os.chdir(cwd)
R = np.array(rows)
out = dict(seed=a.seed, enrich=tag, nuc_scale=os.environ.get('RMC_NUC_SCALE'), particles=a.particles,
           batches=a.batches, inactive=a.inactive, k_gen=kg[a.inactive:].tolist(),
           pins=R.tolist(), time_total=time.perf_counter() - t0, time_active=t_act)
(Path(a.outdir) / f'ana_e{tag}_s{a.seed}.json').write_text(json.dumps(out))
print(f'seed {a.seed} enrich {out["enrich"]}: k {np.mean(out["k_gen"]):.5f}, {out["time_total"]:.0f} s')
