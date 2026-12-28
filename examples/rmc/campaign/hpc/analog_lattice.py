"""Analog CE replica of a row of n graphite pincells (RMC_PITCH, reflective on every face), with every
active batch's per-pin fission and U-238 (n,gamma) recorded (lattice scaling study, round 21).

A row of n identical pins with reflective faces has a flat fundamental mode and slow spatial modes
cos(m pi x / (n P)); their dominance ratio approaches one as the row grows, which is where analog's
pin-wise rates degrade through inter-generation correlation. Particles per batch scale with n
(PER_PIN per pin), so the work per pin is constant. The batch series give, per replica, the lag
correlations of the first spatial mode's amplitude (the dominance ratio) and the naive batch
variance; independent replicas give the true per-pin variance (gates/lattice_analyze.py).

    python analog_lattice.py N SEED OUT.json [--batches 150 --inactive 30 --per-pin 5000]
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
ap.add_argument('--batches', type=int, default=150)
ap.add_argument('--inactive', type=int, default=30)
ap.add_argument('--per-pin', type=int, default=5000)
ap.add_argument('--rebalance', action='store_true',
                help='after every batch, scale the source sites\' weights pin by pin to the pins\' mean source weight '
                     '(round 23: the analog counterpart of the RMC row\'s coarse rebalance, i.e. CMFD feedback whose '
                     'coarse solution is the flat mode of identical pins)')
a = ap.parse_args()

P, H, n = problems.PITCH, problems.HEIGHT, a.n
fuel, mod = problems.materials()
box = problems.box_region(n * P / 2, P / 2, H / 2)
pin = openmc.ZCylinder(r=problems.R_FUEL)
c_f = openmc.Cell(fill=fuel, region=-pin)
c_m = openmc.Cell(fill=mod, region=+pin)
u = openmc.Universe(cells=[c_f, c_m])
lat = openmc.RectLattice()
lat.lower_left = (-n * P / 2, -P / 2)
lat.pitch = (P, P)
lat.universes = [[u] * n]
root = openmc.Universe(cells=[openmc.Cell(fill=lat, region=box)])
geom = openmc.Geometry(root)
s = openmc.Settings()
s.run_mode = 'eigenvalue'
s.particles, s.batches, s.inactive, s.seed = a.per_pin * n, a.batches, a.inactive, a.seed
s.source = openmc.IndependentSource(space=openmc.stats.Box((-n * P / 2, -P / 2, -H / 2), (n * P / 2, P / 2, H / 2)),
                                    constraints={'fissionable': True})
s.output = {'summary': False, 'tallies': False}
problems.matched_physics(s)
t1 = openmc.Tally(name='pins')
t1.filters = [openmc.DistribcellFilter(c_f)]
t1.scores = ['nu-fission']
t2 = openmc.Tally(name='u238')
t2.filters = [openmc.DistribcellFilter(c_f)]
t2.nuclides = ['U238']
t2.scores = ['(n,gamma)']
m = openmc.Model(geometry=geom, materials=openmc.Materials([fuel, mod]), settings=s,
                 tallies=openmc.Tallies([t1, t2]))
wd = Path(a.out).parent / f'lat_n{n}_s{a.seed}'
wd.mkdir(parents=True, exist_ok=True)
m.export_to_xml(wd)
os.chdir(wd)
import openmc.lib as ol  # noqa: E402
t0 = time.perf_counter()
ol.init(['-s', '1'], output=False)
ol.simulation_init()
tid = {t.name: t.id for t in (t1, t2)}
prev = {k: None for k in tid}
series = {k: [] for k in tid}
ta = 0.0
for b in range(a.batches):
    tb = time.perf_counter()
    ol.next_batch()
    if a.rebalance and b < a.batches - 1:
        sb = ol.source_bank()                        # the next batch's sites (a view: writable)
        pidx = np.clip(np.floor((sb['r'][:, 0] + n * P / 2) / P).astype(int), 0, n - 1)
        S = np.bincount(pidx, weights=sb['wgt'], minlength=n)
        fac = np.where(S > 0, S.mean() / np.where(S > 0, S, 1.0), 1.0)
        sb['wgt'] *= fac[pidx]
    if b >= a.inactive:
        ta += time.perf_counter() - tb
        for k, i in tid.items():
            sm = np.array(ol.tallies[i].results[:, 0, 1], float)     # running sum over active batches
            series[k].append((sm - prev[k]) if prev[k] is not None else sm.copy())
            prev[k] = sm
k = ol.keff()
ol.simulation_finalize()
ol.finalize()
dt = time.perf_counter() - t0
F = np.array(series['pins'])          # [T, n] nu-fission per pin, per source neutron
C = np.array(series['u238'])          # [T, n]
Pt = F.sum(1)                          # production per batch
res = dict(rebalance=bool(a.rebalance), n=n, seed=a.seed, k=float(k[0]), k_sd=float(k[1]), particles=s.particles, batches=a.batches,
           inactive=a.inactive, time=dt, time_active=ta, F_batch=F.tolist(), C_batch=C.tolist(),
           u238_ng=(C.sum(0) / Pt.sum()).tolist(), fission=(F.sum(0) / Pt.sum()).tolist())
Path(a.out).write_text(json.dumps(res))
for f in wd.glob('*.h5'):
    f.unlink()
print(f'n {n} seed {a.seed}: k {k[0]:.5f}, {dt:.0f} s', flush=True)
