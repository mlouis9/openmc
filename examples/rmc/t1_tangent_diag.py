"""T1 tangent-linear diagnostic (A3): on the long rays of the band field (or
the multigroup field), the sum |w| of T1 = K(psi_CE - psi_b), of its
first-order part in the within-band deviations of Sigma_t and of the source
along the lane, and of the remainder after subtracting that part.

    python t1_tangent_diag.py WORK OUT.json [--field band|mg] [--calls C]
"""
import argparse, json
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('work'); ap.add_argument('out')
    ap.add_argument('--field', default='band', choices=['band', 'mg'])
    ap.add_argument('--calls', type=int, default=4)
    ap.add_argument('--band-field', default='128x16')
    ap.add_argument('--fine-lifts', type=int, nargs='+', default=[200, 200, 200, 200, 200, 4000, 800, 200])
    args = ap.parse_args()
    import h5py, band_field as bfm, fine_lifts as fl, long_ray as lrm, pipeline, stage8
    w, files, _ = fl.fine_lift_files(args.work, args.fine_lifts)
    base = dict(files)
    b, m = map(int, args.band_field.split('x'))
    if args.field == 'band':
        files = bfm.band_files(files, b, m)
    with h5py.File(files['field']) as f:
        k_field = float(f.attrs['k_mg'])
    import openmc.lib.rmc as rmc
    rows = []
    with pipeline.ce_session(w.model, w.mesh, files['work'] / f't1_tangent_{args.field}_{args.band_field}'):
        rmc.field_load(files['field'], files['lifts'], files['volumes'])
        backend = stage8.Stage8Backend(files, w.mesh, stage8.VARIANTS['band_lr'], 20000, 0, 0, 1, (3, 3))
        ctx = bfm.setup(rmc, files, b, m)
        mg = dict(mgxs=files['mgxs'], prior_rays=500) if args.field == 'mg' else None
        lr = lrm.LongRayResidual(rmc, backend.rep, files, base, ctx, b, m, mg=mg)
        phi_cv = lr.phi_bar() / lr.V[:, None]
        for c in range(args.calls):
            rmc.long_ray_set_lanes(0.0, 0)
            rmc.long_ray_set_t1_only(False)
            _, st = rmc.long_ray_residual(500, 4, 8, lr.e_edges, lr.e_cdf, phi_cv=phi_cv, a=(1.0, 1.0),
                                          k=k_field, seed=2000 + c)
            g = rmc.long_ray_get_mg()
            rows.append([st['s_T1_abs'], g['t1_lin_abs'][0], g['t1_rem_abs'][0],
                         st['f_T1_abs'], g['t1_lin_abs'][1], g['t1_rem_abs'][1]])
    A = np.array(rows)
    names = ['s_T1', 's_lin', 's_rem', 'f_T1', 'f_lin', 'f_rem']
    res = {n: [float(A[:, i].mean()), float(A[:, i].std(ddof=1) / np.sqrt(len(A)))] for i, n in enumerate(names)}
    res['field'], res['band_field'] = args.field, args.band_field
    open(args.out, 'w').write(json.dumps(res, indent=1))
    print(res)


if __name__ == '__main__':
    main()
