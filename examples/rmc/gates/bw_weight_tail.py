"""Weight distribution of the backward scattering injection: effective
sample size, the share of sum w^2 in the largest weights, and where the
heaviest particles sit (material, energy)."""
import json, sys
import numpy as np
import h5py, band_field as bfm, fine_lifts as fl, long_ray as lrm, pipeline, stage8
import openmc.lib.rmc as rmc

work, out = sys.argv[1], sys.argv[2]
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
    lr = lrm.LongRayResidual(rmc, be.rep, files, base, ctx, 128, 16, backward=bw)
    lr.control_amp = 'b'
    W = []
    for rep in range(8):
        parts = lr.generation((1.0, 1.0), (1.0, 1.0), k_field, seed=41000 + 101 * rep)
        p = lr._bw_parts
        W.append(dict(w=p['w'], E=p['E'], m=lr.region_mat[rmc.field_locate(p['r'])]))
    w_ = np.concatenate([x['w'] for x in W]); E = np.concatenate([x['E'] for x in W]); m = np.concatenate([x['m'] for x in W])
    a = np.abs(w_); o = np.argsort(a)[::-1]
    w2 = a ** 2
    res['n'] = int(a.size)
    res['ess_frac'] = float(a.sum() ** 2 / w2.sum() / a.size)
    res['top1pct_w2_share'] = float(w2[o[:a.size // 100]].sum() / w2.sum())
    res['max_over_mean'] = float(a.max() / a.mean())
    res['per_gen_net_sd'] = float(np.std([x['w'].sum() for x in W], ddof=1))
    res['per_gen_abs'] = float(np.mean([np.abs(x['w']).sum() for x in W]))
    # where: material x decade
    dec = np.floor(np.log10(np.maximum(E, 1e-5))).astype(int)
    tab = {}
    for mm in np.unique(m):
        for d in np.unique(dec):
            s = (m == mm) & (dec == d)
            if s.sum() < 5:
                continue
            tab[f'mat{mm}_1e{d}'] = dict(n=int(s.sum()), abs_share=float(a[s].sum() / a.sum()),
                                         w2_share=float(w2[s].sum() / w2.sum()))
    res['cells'] = dict(sorted(tab.items(), key=lambda kv: -kv[1]['w2_share'])[:10])
open(out, 'w').write(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))
