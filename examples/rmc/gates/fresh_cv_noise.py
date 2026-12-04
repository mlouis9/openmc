"""Noise of the telescoped-tally constants (fresh_cv.responses) on a field.

    python gates/fresh_cv_noise.py FIELD_DIR N_PER_TAG
"""
import sys, os, numpy as np, json, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import pipeline, problems, cancellation as canc, fresh_cv as fcv
import openmc.lib.rmc as rmc
FD, N = sys.argv[1], int(sys.argv[2])
model, mesh = problems.graphite_pincell()
files = dict(field=f'{FD}/rmc_field.h5', lifts=f'{FD}/rmc_lifts.h5', volumes=f'{FD}/rmc_volumes.h5')
with pipeline.ce_session(model, mesh, os.path.abspath('sess')):
    rmc.field_load(files['field'], files['lifts'], files['volumes'])
    rmc.set_flight_path_tally(True, 2, 0.5)
    rep = canc.Representation(rmc, files, mesh)
    fs = fcv.FieldSampler(rmc, rep)
    print('mass s %.6g (field %.6g)  f %.6g (field %.6g)' % (fs.mass('s'), rmc.field_mass('s'), fs.mass('f'), rmc.field_mass('f')))
    res = fcv.responses(rmc, rep, N, 4242, batches=8)
    np.savez('resp.npz', **{k: v for k, v in res.items() if isinstance(v, np.ndarray)}, n=N, time=res['time'])
    phi, rho = res['phi'], res['rho']
    tot = phi.sum(0)
    fuel = tot > 1e-3 * tot.max()
    E0 = fcv.expected(res, (1, 1), (1, 1), 1.126, (1, 1))
    d = res['RHO'][:, 0, 0] + res['RHO'][:, 0, 1] + (res['RHO'][:, 1, 0] + res['RHO'][:, 1, 1]) / 1.126 - res['PHI'][:, 0] - res['PHI'][:, 1]
    se_d = d.std(0, ddof=1) / np.sqrt(d.shape[0])
    print('time %.0f s, fuel regions %d' % (res['time'], fuel.sum()))
    print('phi total s %.4f f %.4f ; rho total (KQ) %.4f' % (phi[0].sum(), phi[1].sum(), (rho[0].sum() + rho[1].sum() / 1.126)))
    print('E0 (a=b=1) total %.5f ; rel to phi in fuel: rms %.4f' % (E0[fuel].sum(), np.sqrt(np.mean((E0[fuel] / tot[fuel]) ** 2))))
    print('rel se of E0 per fuel region (rms) %.4f%%' % (100 * np.sqrt(np.mean((se_d[fuel] / tot[fuel]) ** 2))))
