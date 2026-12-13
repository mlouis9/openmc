"""Analog CE replica of the graphite pincell for the response atlas (patch 0101).

    RMC_PITCH=3.0 RMC_MESH_N=28 RMC_TRACE=... python gates/analog_atlas.py SEED OUT.npz

Tallies, on the field's source-region mesh restricted to the fuel cell: nu-fission, and
fission and absorption of each atlas nuclide (U235, U238 and the trace nuclides of
RMC_TRACE), per batch (one tally per active batch is read back from the statepoint's
sum and sum of squares, so the replica gives batch-level variances as well as its mean).
Writes the means, the per-batch second moments, k and the timing."""
import json, os, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import openmc, problems
seed, out = int(sys.argv[1]), sys.argv[2]
model, mesh = problems.graphite_pincell()
nucs = ['U235', 'U238'] + [t.split(':')[0] for t in os.environ.get('RMC_TRACE', '').split(',') if t]
m = openmc.Model(geometry=model.geometry, materials=model.materials, settings=model.settings)
m.settings.particles, m.settings.batches, m.settings.inactive, m.settings.seed = 20000, 120, 20, seed
mf = openmc.MeshFilter(mesh)
cf = openmc.CellFilter([problems.CELL_FUEL])
t1 = openmc.Tally(name='rx')
t1.filters = [mf, cf]
t1.scores = ['fission', 'absorption']
t1.nuclides = nucs
t2 = openmc.Tally(name='nf')
t2.filters = [mf, cf]
t2.scores = ['nu-fission']
t3 = openmc.Tally(name='all')
t3.scores = ['nu-fission']
m.tallies = openmc.Tallies([t1, t2, t3])
t0 = time.perf_counter()
sp_path = m.run(cwd=Path(out).parent / f'rep{seed}', output=False, threads=1)
dt = time.perf_counter() - t0
with openmc.StatePoint(sp_path) as sp:
    rx = sp.get_tally(name='rx')
    nf = sp.get_tally(name='nf')
    al = sp.get_tally(name='all')
    nb = rx.num_realizations
    np.savez(out, nucs=np.array(nucs), rx_sum=rx.sum, rx_sq=rx.sum_sq, nf_sum=nf.sum, nf_sq=nf.sum_sq,
             all_sum=al.sum, n_real=nb, k=sp.keff.n, k_sd=sp.keff.s, time=dt,
             time_active=float(sp.runtime['active batches']), particles=20000, batches=120, inactive=20,
             mesh_shape=np.array(mesh.dimension))
print(f'seed {seed}: {dt:.0f} s', flush=True)
