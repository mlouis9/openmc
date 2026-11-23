"""Common-outgoing-state diagnostics of the long-ray residual (A1, A2).

For the elastic (tag s) terms of the field's residual, compare the absolute
weight that the forward long rays inject (one incident direction per site)
with the weight of the same terms summed over M incident directions at a
common outgoing state (rmc.backward_quadrature_diag), and the ray-side
remainder and add-back weight of a control truncated at depth d along the
unfolded line. M = 1 reproduces the forward weights (consistency check).

    python common_state_diag.py WORK OUT.json [--field band|mg] [--nz N]
           [--Ms 1 2 4 ...] [--depths 0.5 1 ...] [--iid] [--fwd-calls C]

--field band: the 128 x 16 band field with its own flux as the control;
--field mg: the multigroup field (fine lifts) with the control of
long_ray's multigroup mode (prior multigroup sweep of the frozen field split
into bands by the flux lift).
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('work')
    ap.add_argument('out')
    ap.add_argument('--field', default='band', choices=['band', 'mg'])
    ap.add_argument('--nz', type=int, default=2000)
    ap.add_argument('--Ms', type=int, nargs='+', default=[1, 2, 4, 8, 16, 32, 64, 128])
    ap.add_argument('--depths', type=float, nargs='+', default=[0.25, 0.5, 1, 2, 4, 8, 16])
    ap.add_argument('--iid', action='store_true')
    ap.add_argument('--fwd-calls', type=int, default=4)
    ap.add_argument('--fwd-rays', type=int, default=500)
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--band-field', default='128x16')
    ap.add_argument('--fine-lifts', type=int, nargs='+', default=[200, 200, 200, 200, 200, 4000, 800, 200])
    args = ap.parse_args()

    import h5py
    import band_field as bfm
    import fine_lifts as fl
    import long_ray as lrm
    import pipeline
    import stage8
    w, files, k_mg = fl.fine_lift_files(args.work, args.fine_lifts)
    base = dict(files)
    b, m = map(int, args.band_field.split('x'))
    if args.field == 'band':
        files = bfm.band_files(files, b, m)
    with h5py.File(files['field']) as f:
        k_field = float(f.attrs['k_mg'])
    import openmc.lib.rmc as rmc
    workdir = files['work'] / f'common_state_{args.field}'
    res = dict(field=args.field, k_field=k_field)
    with pipeline.ce_session(w.model, w.mesh, workdir):
        rmc.field_load(files['field'], files['lifts'], files['volumes'])
        backend = stage8.Stage8Backend(files, w.mesh, stage8.VARIANTS['band_lr'], 20000, 0, 0, 1, (3, 3))
        ctx = bfm.setup(rmc, files, b, m)
        mg = dict(mgxs=files['mgxs'], prior_rays=500) if args.field == 'mg' else None
        lr = lrm.LongRayResidual(rmc, backend.rep, files, base, ctx, b, m, n_rays=args.fwd_rays, mg=mg)
        phi_c = lr.phi_bar()
        phi_cv = phi_c / lr.V[:, None]
        if mg is not None:
            res['mg_low'] = lr.mg_low()
        # forward reference: sum |w| of T1, T2 (tag s) per call
        t0 = time.time()
        fw = []
        for c in range(args.fwd_calls):
            rmc.long_ray_set_lanes(0.0, 0)
            rmc.long_ray_set_t1_only(False)
            _, st = rmc.long_ray_residual(args.fwd_rays, 4, 8, lr.e_edges, lr.e_cdf, phi_cv=phi_cv,
                                          a=(1.0, 1.0), k=k_field, seed=1000 + c)
            fw.append([st['s_T1_abs'], st['s_T2_abs'], st['f_T1_abs'], st['f_T2_abs'], st['dead_mean']])
        fw = np.array(fw)
        res['forward'] = dict(s_T1_abs=fw[:, 0].mean(), s_T2_abs=fw[:, 1].mean(),
                              f_T1_abs=fw[:, 2].mean(), f_T2_abs=fw[:, 3].mean(),
                              s_T1_sd=fw[:, 0].std(ddof=1) if len(fw) > 1 else 0.0,
                              s_T2_sd=fw[:, 1].std(ddof=1) if len(fw) > 1 else 0.0,
                              dead_mean=fw[:, 4].mean(), t=(time.time() - t0) / args.fwd_calls)
        print('forward', res['forward'], flush=True)
        # common-state quadrature, in independent batches for error bars
        nb = 4
        outs = []
        t0 = time.time()
        for bi in range(nb):
            o = rmc.backward_quadrature_diag(args.nz // nb, args.Ms, args.depths, phi_cv, lr.e_edges, lr.e_cdf,
                                             a=(1.0, 1.0), seed=args.seed * 100 + bi, iid=args.iid)
            outs.append(o)
            print('batch', bi, 'T2', np.round(o['T2'], 3), flush=True)
        tb = time.time() - t0

        def ms(key):
            A = np.array([o[key] for o in outs])
            return A.mean(0).tolist(), (A.std(0, ddof=1) / np.sqrt(nb)).tolist()
        res['backward'] = dict(M=list(map(int, args.Ms)), depths=list(args.depths), nz=args.nz, iid=args.iid,
                               t=tb, t_per_state=tb / args.nz)
        for key in ('T1', 'T2', 'T12', 'T12_net', 'rem', 'add'):
            res['backward'][key], res['backward'][key + '_se'] = ms(key)
    Path(args.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res['backward'], indent=0)[:2000])


if __name__ == '__main__':
    main()
