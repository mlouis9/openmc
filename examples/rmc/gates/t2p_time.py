import sys, time, numpy as np, h5py
sys.path.insert(0, __import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), '..'))
import band_field as bfm, cancellation as canc, fine_lifts as fl, long_ray as lrm, pipeline
import openmc.lib.rmc as rmc
w, files0, _ = fl.fine_lift_files('/home/claude/vwork/e2e/noinel', bfm.FINE)
files = bfm.band_files(files0, 128, 16)
with h5py.File(files['field']) as f:
    k = float(f.attrs['k_mg'])
d = bfm.band_work(files0, 128, 16)
with pipeline.ce_session(w.model, w.mesh, d / 'session_t2ptime'):
    rmc.field_load(files['field'], files['lifts'], files['volumes'])
    ctx = bfm.setup(rmc, files, 128, 16)
    rep = canc.Representation(rmc, files, w.mesh)
    lr = lrm.LongRayResidual(rmc, rep, files, files0, ctx, 128, 16)
    phi = lr.Phi_F / lr.V[:, None]
    for active in (200.0, 2000.0):
        for pair in (0, 2, 1):
            rmc.transient_diag(0, reset=True)
            t0 = time.time()
            p, H, info = rmc.band_ray_t2p(4, 2000, phi, k=k, pair=pair, active=active, seed=11)
            dt = time.time() - t0
            a = rmc.transient_diag(0)
            print(f'active {active:6.0f} pair {pair}: total {dt:6.2f} s  trace {a[20]:.2f}  sweeps {a[21]:.2f}  masses {a[22]:.2f}  sites {a[23]:.2f}  dead {info["dead"]:.0f}  T2abs {info["s_T2_abs"]:.3f}', flush=True)
