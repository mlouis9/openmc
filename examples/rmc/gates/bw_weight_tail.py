"""Weight distribution of the backward scattering injection: effective
sample size, the share of sum w^2 in the largest weights, and where the
heaviest particles sit (material, energy)."""
import json, sys
import numpy as np
import h5py, band_field as bfm, fine_lifts as fl, long_ray as lrm, pipeline, stage8
import openmc.lib.rmc as rmc

work, out = sys.argv[1], sys.argv[2]
mode = sys.argv[3] if len(sys.argv) > 3 else 'backward'   # backward | hybrid:D:T1:M
w, files, _ = fl.fine_lift_files(work, [200, 200, 200, 200, 200, 4000, 800, 200])
base = dict(files); files = bfm.band_files(files, 128, 16)
with h5py.File(files['field']) as f:
    k_field = float(f.attrs['k_mg'])
res = {}
with pipeline.ce_session(w.model, w.mesh, files['work'] / 'bw_tail'):
    rmc.field_load(files['field'], files['lifts'], files['volumes'])
    be = stage8.Stage8Backend(files, w.mesh, stage8.VARIANTS['band_lr'], 20000, 0, 0, 1, (3, 3))
    ctx = bfm.setup(rmc, files, 128, 16)
    bw = dict(Nz=1000, M=64, J=128, rr_tau=2.0, rr_p=0.5, alpha=0.5, rays_f=100)
    if mode.startswith('{'):
        spec = json.loads(mode)
        kind = spec.pop('kind')
        if 'skip' in spec:
            spec['skip'] = tuple(spec['skip'])
        if 'carve' in spec:
            spec['carve'] = tuple(spec['carve'])
        site_expo = spec.pop('site_expo', False)
        if kind == 'forward':
            lr = lrm.LongRayResidual(rmc, be.rep, files, base, ctx, 128, 16)
            lr.site_expo = site_expo
            lr.lane_adapt = spec.pop('lane_adapt', 0.0)
            lr.site_res = spec.pop('site_res', None)
            lr.split_f = spec.pop('split_f', 0.0)
            mode = 'forward'
        elif kind == 'hybrid':
            lr = lrm.LongRayResidual(rmc, be.rep, files, base, ctx, 128, 16, hybrid=spec)
            mode = 'hybrid'
        else:
            b2 = dict(bw); b2.update(spec)
            lr = lrm.LongRayResidual(rmc, be.rep, files, base, ctx, 128, 16, backward=b2)
            mode = 'backward_carve' if 'carve' in spec else 'backward'
    elif mode == 'forward':
        lr = lrm.LongRayResidual(rmc, be.rep, files, base, ctx, 128, 16)
    elif mode.startswith('hybrid'):
        f_ = mode.split(':')
        d, t1, M = f_[1:4]
        Nz = int(f_[4]) if len(f_) > 4 else 1000
        skip = (0, 1.0, 1.0e4) if len(f_) > 5 and f_[5] == 'skip' else None
        lr = lrm.LongRayResidual(rmc, be.rep, files, base, ctx, 128, 16,
                                 hybrid=dict(d=float(d), t1=bool(int(t1)), Nz=Nz, M=int(M), skip=skip))
    else:
        lr = lrm.LongRayResidual(rmc, be.rep, files, base, ctx, 128, 16, backward=bw)
    lr.control_amp = 'b'
    W = []
    for g in range(8 if (getattr(lr, 'lane_adapt', 0) or getattr(lr, 'split_f', 0)) else 0):
        lr.generation((1.0, 1.0), (1.0, 1.0), k_field, seed=39000 + 7 * g)
    for rep in range(8):
        parts = lr.generation((1.0, 1.0), (1.0, 1.0), k_field, seed=41000 + 101 * rep)
        if mode == 'forward':
            pr = parts['s']
            W.append(dict(w=pr['w'], E=pr['E'], m=lr.region_mat[rmc.field_locate(pr['r'])], ray=True))
            continue
        p = lr._hy_parts if mode.startswith('hybrid') else lr._bw_parts
        if mode == 'backward_carve':
            pr = parts['s']
            nh = len(p['w'])
            W.append(dict(w=pr['w'][:-nh], E=pr['E'][:-nh], m=lr.region_mat[rmc.field_locate(pr['r'][:-nh])], ray=True))
        if mode.startswith('hybrid'):
            pr = parts['s']
            pr = {k: v for k, v in pr.items()}
            nh = len(p['w'])
            # the rays' own points (everything but the add-back and T3, T4)
            W.append(dict(w=pr['w'][:-nh], E=pr['E'][:-nh], m=lr.region_mat[rmc.field_locate(pr['r'][:-nh])], ray=True))
        W.append(dict(w=p['w'], E=p['E'], m=lr.region_mat[rmc.field_locate(p['r'])]))
        if getattr(lr, '_bw_rr', None) is not None and not mode.startswith('hybrid'):
            rr_ = lr._bw_rr
            res.setdefault('comp_w2', []).append([float((rr_[:, j] ** 2).sum()) for j in range(4)])
            res.setdefault('comp_abs', []).append([float(np.abs(rr_[:, j]).sum()) for j in range(4)])
    for key in ('comp_w2', 'comp_abs'):
        if key in res:
            res[key] = list(np.mean(res[key], axis=0))
    def stats(Ws):
        w_ = np.concatenate([x['w'] for x in Ws]); E = np.concatenate([x['E'] for x in Ws])
        m = np.concatenate([x['m'] for x in Ws])
        a = np.abs(w_); o = np.argsort(a)[::-1]; w2 = a ** 2
        r = dict(n=int(a.size), ess_frac=float(a.sum() ** 2 / w2.sum() / a.size),
                 top1pct_w2_share=float(w2[o[:max(a.size // 100, 1)]].sum() / w2.sum()),
                 max_over_mean=float(a.max() / a.mean()),
                 per_gen_abs=float(np.mean([np.abs(x['w']).sum() for x in Ws])),
                 per_gen_sum_w2=float(np.mean([(x['w'] ** 2).sum() for x in Ws])),
                 per_gen_net_sd=float(np.std([x['w'].sum() for x in Ws], ddof=1)))
        dec = np.floor(np.log10(np.maximum(E, 1e-5))).astype(int)
        tab = {}
        for mm in np.unique(m):
            for d in np.unique(dec):
                sel = (m == mm) & (dec == d)
                if sel.sum() >= 5:
                    tab[f'mat{mm}_1e{d}'] = dict(n=int(sel.sum()), abs_share=float(a[sel].sum() / a.sum()),
                                                 w2_share=float(w2[sel].sum() / w2.sum()))
        r['cells'] = dict(sorted(tab.items(), key=lambda kv: -kv[1]['w2_share'])[:6])
        return r
    if any(not x.get('ray') for x in W):
        res['injected'] = stats([x for x in W if not x.get('ray')])
    if any(x.get('ray') for x in W):
        res['rays'] = stats([x for x in W if x.get('ray')])
open(out, 'w').write(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))
