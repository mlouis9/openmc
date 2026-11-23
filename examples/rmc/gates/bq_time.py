"""Time per backward direction of rmc.backward_quadrature_diag at several
truncation depths (optical depth tau_dead) on the 128 x 16 band field.

    python gates/bq_time.py WORK
"""
import sys, time, json, numpy as np
WORK = sys.argv[1] if len(sys.argv) > 1 else "/home/claude/vwork/e2e/noinel"
sys.argv = sys.argv[:1]
import h5py, band_field as bfm, fine_lifts as fl, long_ray as lrm, pipeline, stage8
import openmc.lib.rmc as rmc
w, files, _ = fl.fine_lift_files(WORK, [200,200,200,200,200,4000,800,200])
base = dict(files); files = bfm.band_files(files, 128, 16)
res = {}
with pipeline.ce_session(w.model, w.mesh, files['work'] / 'time_bq'):
    rmc.field_load(files['field'], files['lifts'], files['volumes'])
    be = stage8.Stage8Backend(files, w.mesh, stage8.VARIANTS['band_lr'], 20000, 0, 0, 1, (3, 3))
    ctx = bfm.setup(rmc, files, 128, 16)
    lr = lrm.LongRayResidual(rmc, be.rep, files, base, ctx, 128, 16)
    pcv = lr.phi_bar() / lr.V[:, None]
    for tau in (30.0, 8.0, 4.0):
        t0 = time.time()
        o = rmc.backward_quadrature_diag(400, [16], [], pcv, lr.e_edges, lr.e_cdf, tau_dead=tau, seed=5)
        dt = time.time() - t0
        res[tau] = dict(t_per_dir=dt / (400 * 16), T1=float(o['T1'][0]), T2=float(o['T2'][0]))
        print(tau, res[tau], flush=True)
open('time_bq.json', 'w').write(json.dumps(res, indent=1))
