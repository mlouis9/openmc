"""Unbiasedness gate of the backward scattering residual: the expected tag-s
injection of LongRayResidual in backward mode must equal that of the forward
mode (rays' tag-s points plus placed T3, T4) bin by bin. Both are redrawn R
times; the binned means are compared by z-scores (material x group bins, and
region totals), with the absolute weights and times per generation.

    python gates/backward_gate.py WORK OUT.json [--R 12] [--field band|mg] [--Nz 4000 --M 16]
"""
import argparse, json, time
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('work'); ap.add_argument('out')
    ap.add_argument('--R', type=int, default=12)
    ap.add_argument('--field', default='band', choices=['band', 'mg'])
    ap.add_argument('--Nz', type=int, default=4000)
    ap.add_argument('--M', type=int, default=16)
    ap.add_argument('--J', type=int, default=64)
    ap.add_argument('--rr-tau', type=float, default=2.0)
    ap.add_argument('--modes', nargs='+', default=['forward', 'backward'])
    ap.add_argument('--carve', action='store_true')
    ap.add_argument('--mg-lifts', default=None)
    ap.add_argument('--mg-match', action='store_true')
    args = ap.parse_args()
    import h5py, band_field as bfm, fine_lifts as fl, long_ray as lrm, pipeline, stage8
    import openmc.lib.rmc as rmc
    w, files, _ = fl.fine_lift_files(args.work, [200, 200, 200, 200, 200, 4000, 800, 200])
    if args.mg_lifts:
        files['lifts'] = args.mg_lifts
    base = dict(files)
    if args.field == 'band':
        files = bfm.band_files(files, 128, 16)
    with h5py.File(files['field']) as f:
        k_field = float(f.attrs['k_mg'])
    res = dict(field=args.field)
    with pipeline.ce_session(w.model, w.mesh, files['work'] / f'backward_gate_{args.field}'):
        rmc.field_load(files['field'], files['lifts'], files['volumes'])
        be = stage8.Stage8Backend(files, w.mesh, stage8.VARIANTS['band_lr'], 20000, 0, 0, 1, (3, 3))
        ctx = bfm.setup(rmc, files, 128, 16)
        mg = dict(mgxs=files['mgxs'], prior_rays=500, match=args.mg_match) if args.field == 'mg' else None
        bw = dict(Nz=args.Nz, M=args.M, J=args.J, rr_tau=args.rr_tau, rr_p=0.5, alpha=0.5, rays_f=500)
        edges = np.array(rmc.field_groups())
        G = len(edges) - 1
        out = {}
        if args.carve:
            bw['carve'] = (0, 1.0, 1.0e4)
        for mode in args.modes:
            bwm = None if mode == 'forward' else dict(bw, shape=('shape' in mode))
            lr = lrm.LongRayResidual(rmc, be.rep, files, base, ctx, 128, 16, mg=mg, backward=bwm)
            lr.control_amp = 'b'
            R_ = len(lr.V)
            nmat = lr.region_mat.max() + 1
            B_mg, B_r, Wabs, T, W2, W2b = [], [], [], [], [], []
            for rep in range(args.R):
                t0 = time.time()
                parts = lr.generation((1.0, 1.0), (1.0, 1.0), k_field, seed=31000 + 101 * rep)
                T.append(time.time() - t0)
                p = parts['s']
                reg = rmc.field_locate(p['r'])
                g = np.clip(np.searchsorted(edges, p['E'], side='right') - 1, 0, G - 1)
                m = lr.region_mat[reg]
                B_mg.append(np.bincount(m * G + g, weights=p['w'], minlength=nmat * G))
                B_r.append(np.bincount(reg, weights=p['w'], minlength=R_))
                Wabs.append(float(np.abs(p['w']).sum()))
                W2.append(float((p['w'] ** 2).sum()))
                pzb = getattr(lr, '_bw_parts', None)
                W2b.append(float((pzb['w'] ** 2).sum()) if (pzb is not None and mode != 'forward') else 0.0)
                print(mode, rep, 'W_s %.3f t %.1f' % (Wabs[-1], T[-1]), lr.info.get('s_bw_parts'), flush=True)
            out[mode] = dict(mg=np.array(B_mg), r=np.array(B_r), W=np.array(Wabs), t=np.array(T),
                             w2=np.array(W2), w2b=np.array(W2b), cost=dict(lr.cost))
        z = {}
        for mode in [m for m in out if m != 'forward']:
          z[mode] = {}
          for key in ('mg', 'r'):
            a, b = out['forward'][key], out[mode][key]
            d = b.mean(0) - a.mean(0)
            se = np.sqrt(a.var(0, ddof=1) / len(a) + b.var(0, ddof=1) / len(b))
            ok = se > 0
            zz = d[ok] / se[ok]
            z[mode][key] = dict(mean_z2=float(np.mean(zz ** 2)), max_abs_z=float(np.max(np.abs(zz))),
                          total_diff=float(d.sum()), total_se=float(np.sqrt((a.sum(1).var(ddof=1) / len(a))
                                                                            + b.sum(1).var(ddof=1) / len(b))),
                          n_bins=int(ok.sum()))
        res['z'] = z
        res['W_s'] = {m: [float(out[m]['W'].mean()), float(out[m]['W'].std(ddof=1))] for m in out}
        res['t_gen'] = {m: float(out[m]['t'].mean()) for m in out}
        res['w2_s'] = {m: float(out[m]['w2'][2:].mean()) for m in out}
        res['w2_bw'] = {m: float(out[m]['w2b'][2:].mean()) for m in out}
        res['cost'] = {m: out[m]['cost'] for m in out}
        res['totals'] = {m: [float(out[m]['mg'].sum(1).mean()), float(out[m]['mg'].sum(1).std(ddof=1))] for m in out}
    open(args.out, 'w').write(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
