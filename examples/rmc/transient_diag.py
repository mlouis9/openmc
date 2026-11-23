"""Where T2's ray weight lives: flat control vs the region's equilibrium
q/sigma vs equilibrium plus an entry transient whose amplitude is the
upstream equilibrium or a pooled entry flux (rmc.transient_diag).

    python transient_diag.py WORK PILOT_RAYS MEASURE_RAYS N_DIR
"""
import json
import sys
import time

import h5py
import numpy as np

import band_field as bfm
import cancellation as canc
import fine_lifts as fl
import long_ray as lrm
import pipeline


def main():
    work, P, M, ND = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    import openmc.lib.rmc as rmc
    w, files0, _ = fl.fine_lift_files(work, bfm.FINE)
    files = bfm.band_files(files0, 128, 16)
    d = bfm.band_work(files0, 128, 16)
    with pipeline.ce_session(w.model, w.mesh, d / 'session_tdiag'):
        rmc.field_load(files['field'], files['lifts'], files['volumes'])
        ctx = bfm.setup(rmc, files, 128, 16)
        rep = canc.Representation(rmc, files, w.mesh)
        lr = lrm.LongRayResidual(rmc, rep, files, files0, ctx, 128, 16)
        phi = lr.Phi_F / lr.V[:, None]
        rmc.transient_diag(0, reset=True)
        t0 = time.time()
        for c in range(0, P, 20):
            rmc.transient_diag(1, 20, phi, ND, seed=91 + 7919 * c)
        tp = time.time() - t0
        rows = []
        for c in range(M // 10):
            a0 = rmc.transient_diag(0)
            a1 = rmc.transient_diag(2, 10, phi, ND, seed=5003 + 7919 * c)
            rows.append(a1 - a0)
            print(c, np.round((a1 - a0)[:8] * (M // 10) / (c + 1) * 0 + (a1 - a0)[:8], 3).tolist(), flush=True)
        A = np.array(rows) / 1.0
        mean = A.mean(0)
        se = A.std(0, ddof=1) / np.sqrt(len(A))
        names = ['flat', 'equilibrium', 'upstream eq. transient', 'pooled entry transient']
        res = dict(pilot_rays=P, pilot_time=tp, measure_rays=M, n_dir=ND, keys=int(mean[19] * 0 + A[0][19]))
        for i, nm in enumerate(names):
            res[nm] = dict(ray=float(mean[i]), ray_se=float(se[i]), addback_incident=float(mean[4 + i]))
        res['equilibrium transient by tau'] = dict(zip(['<0.1', '0.1-1', '1-3', '3-10', '>10'], mean[8:13].tolist()))
        res['flat weight by tau'] = dict(zip(['<0.1', '0.1-1', '1-3', '3-10', '>10'], mean[13:18].tolist()))
        res['signed flat'] = float(mean[18])
        res['inherited |psi_in - phi|'] = float(mean[24])
        res['change after entry |(psi_eq - psi_in)(1 - e^-tau)|'] = float(mean[25])
        res['exposure S phi by tau'] = dict(zip(['<0.1', '0.1-1', '1-3', '3-10', '>10'], mean[26:31].tolist()))
        res['check (should be 0)'] = float(mean[31])
        print('RESULT', json.dumps(res, indent=1))
        json.dump(res, open('/home/claude/vwork/bandruns/transient_diag.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
