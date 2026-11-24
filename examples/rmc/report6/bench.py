import time, json, math, sys
import numpy as np
sys.path.insert(0, '/home/claude/ommc/examples/rmc')
import h5py, band_field as bfm, fine_lifts as fl, pipeline, stage8
import openmc.lib.rmc as rmc
w, files, _ = fl.fine_lift_files('/home/claude/vwork/e2e/noinel', [200, 200, 200, 200, 200, 4000, 800, 200])
files = bfm.band_files(files, 128, 16)
out = {}
with pipeline.ce_session(w.model, w.mesh, files['work'] / 'tbench'):
    rmc.field_load(files['field'], files['lifts'], files['volumes'])
    for rep in range(3):
        t0 = time.time(); rmc.field_production(20000, 8, seed=11 + rep, cutoff=math.exp(-3)); t1 = time.time()
        rmc.field_first_flight_rates(100000, 1, seed=13 + rep); t2 = time.time()
        out.setdefault('X_20000', []).append(t1 - t0); out.setdefault('L_100000', []).append(t2 - t1)
    print(json.dumps(out))
json.dump(out, open('/home/claude/vwork/tbench/bench.json', 'w'))
