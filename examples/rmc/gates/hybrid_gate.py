"""Unbiasedness and weights of the hybrid forward control: the tag-s
injection of LongRayResidual with hybrid = dict(d, t1, Nz, M) must equal the
plain forward injection bin by bin. Both are redrawn R times at a = b = 1;
the ray terms (T1, T2 sampled weights from the rays' stats), the add-back
weight and the times are reported.

    python gates/hybrid_gate.py WORK OUT.json --configs 8,0 8,1 4,1 [--R 12 --Nz 1000 --M 64]
"""
import argparse, json, time
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('work'); ap.add_argument('out')
    ap.add_argument('--R', type=int, default=12)
    ap.add_argument('--Nz', type=int, default=1000)
    ap.add_argument('--M', type=int, default=64)
    ap.add_argument('--configs', nargs='+', default=['8,0', '8,1'])
    ap.add_argument('--no-ref', action='store_true')
    args = ap.parse_args()
    import h5py, band_field as bfm, fine_lifts as fl, long_ray as lrm, pipeline, stage8
    import openmc.lib.rmc as rmc
    w, files, _ = fl.fine_lift_files(args.work, [200, 200, 200, 200, 200, 4000, 800, 200])
    base = dict(files)
    files = bfm.band_files(files, 128, 16)
    with h5py.File(files['field']) as f:
        k_field = float(f.attrs['k_mg'])
    res = dict(configs={})
    with pipeline.ce_session(w.model, w.mesh, files['work'] / 'hybrid_gate'):
        rmc.field_load(files['field'], files['lifts'], files['volumes'])
        be = stage8.Stage8Backend(files, w.mesh, stage8.VARIANTS['band_lr'], 20000, 0, 0, 1, (3, 3))
        ctx = bfm.setup(rmc, files, 128, 16)
        edges = np.array(rmc.field_groups())
        G = len(edges) - 1

        def run(hy):
            lr = lrm.LongRayResidual(rmc, be.rep, files, base, ctx, 128, 16, hybrid=hy)
            lr.control_amp = 'b'
            nmat = lr.region_mat.max() + 1
            B, Wtot, T, ray, hyb, w2 = [], [], [], [], [], []
            for rep in range(args.R):
                t0 = time.time()
                parts = lr.generation((1.0, 1.0), (1.0, 1.0), k_field, seed=51000 + 101 * rep)
                T.append(time.time() - t0)
                p = parts['s']
                reg = rmc.field_locate(p['r'])
                g = np.clip(np.searchsorted(edges, p['E'], side='right') - 1, 0, G - 1)
                B.append(np.bincount(lr.region_mat[reg] * G + g, weights=p['w'], minlength=nmat * G))
                Wtot.append(float(np.abs(p['w']).sum()))
                st = lr.info['rays']
                ray.append([st['s_T1_abs'], st['s_T2_abs']])
                hyb.append(lr.info.get('s_hyb_abs', 0.0))
                pz = getattr(lr, '_hy_parts', None)
                w2.append([float((p['w'] ** 2).sum()),
                           float((pz['w'] ** 2).sum()) if pz is not None else 0.0])
                print(hy, rep, 'W_s %.3f T1 %.3f T2 %.3f hyb %.3f t %.1f' % (Wtot[-1], ray[-1][0], ray[-1][1], hyb[-1], T[-1]),
                      flush=True)
            return dict(B=np.array(B), W=np.array(Wtot), T=np.array(T), ray=np.array(ray), hyb=np.array(hyb),
                        w2=np.array(w2), info=lr.info, pt=getattr(lr, 'pt_info', None), cost=dict(lr.cost))

        ref = run(None)
        res['forward'] = dict(W_s=float(ref['W'].mean()), T1=float(ref['ray'][:, 0].mean()),
                              T2=float(ref['ray'][:, 1].mean()), t=float(ref['T'].mean()),
                              T34=float(ref['info'].get('s_T3_abs', 0) + ref['info'].get('s_T4_abs', 0)),
                              w2_s=float(ref['w2'][:, 0].mean()), cost=ref['cost'])
        for c in args.configs:
            f_ = c.split(',')
            d, t1 = f_[:2]
            hy = dict(d=float(d), t1=bool(int(t1)), Nz=args.Nz, M=args.M,
                      skip=(0, 1.0, 1.0e4) if 'skip' in f_ else None)
            for tok in f_[2:]:
                if tok.startswith('tab='):
                    hy['table'] = tuple(int(v) for v in tok[4:].split('x'))
            o = run(hy)
            a, b = ref['B'], o['B']
            dd = b.mean(0) - a.mean(0)
            se = np.sqrt(a.var(0, ddof=1) / len(a) + b.var(0, ddof=1) / len(b))
            ok = se > 0
            zz = dd[ok] / se[ok]
            res['configs'][c] = dict(W_s=float(o['W'].mean()), T1_ray=float(o['ray'][:, 0].mean()),
                                     T2_ray=float(o['ray'][:, 1].mean()), addback=float(o['hyb'].mean()),
                                     t=float(o['T'].mean()), mean_z2=float(np.mean(zz ** 2)),
                                     max_abs_z=float(np.max(np.abs(zz))), n_bins=int(ok.sum()),
                                     total_diff=float(dd.sum()),
                                     total_se=float(np.sqrt(a.sum(1).var(ddof=1) / len(a) + b.sum(1).var(ddof=1) / len(b))),
                                     w2_s=float(o['w2'][:, 0].mean()), w2_addback=float(o['w2'][:, 1].mean()),
                                     path_table=o['pt'], cost=o['cost'])
            print(json.dumps(res['configs'][c]), flush=True)
            open(args.out, 'w').write(json.dumps(res, indent=1, default=float))
    open(args.out, 'w').write(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))


if __name__ == '__main__':
    main()
