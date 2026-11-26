"""Exactness gate of the incident-first near part: at the fixed state (a = b
= 1, swept split, MG field, d = 4 table hybrid) the signed near-part emission
of the old add-back (outgoing states from |F_s|, M directions over the sphere)
and of the incident-first estimator (with and without reflection) are binned
by (material, outgoing-energy decade) and compared bin by bin.

    python gates/nearpart_gate.py WORK OUT.json [--R 16]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('work')
    ap.add_argument('out')
    ap.add_argument('--R', type=int, default=16)
    ap.add_argument('--noskip', action='store_true')
    ap.add_argument('--t34', action='store_true', help='compare T3+T4 placed separately with T3+T4 absorbed into the add-back (orgs 2, 3, 5)')
    args = ap.parse_args()
    import h5py
    import openmc.lib.rmc as rmc
    import band_field as bfm, fine_lifts as fl, long_ray as lrm, pipeline, stage8
    w, files, _ = fl.fine_lift_files(args.work, [200, 200, 200, 200, 200, 4000, 800, 200])
    files['lifts'] = '/home/claude/vwork/lab/relift/lifts_sweep10.h5'
    base = dict(files)
    with h5py.File(files['field']) as f:
        k_field = float(f.attrs['k_mg'])
    eb = np.logspace(-5, np.log10(2e7), 13)
    variants_t34 = {'old': None, 't34abs': 't34'}
    variants = {'old': None, 'inc': dict(N=8000, M=8, reflect=False, alpha=0.1),
                'inc_refl': dict(N=8000, M=8, reflect=True, alpha=0.1),
                'chord': dict(N=8000, M=8, reflect=False, alpha=0.1, chord=0.2),
                'chord_refl': dict(N=8000, M=8, reflect=True, alpha=0.1, chord=0.2)}
    res = {}
    with pipeline.ce_session(w.model, w.mesh, files['work'] / 'nearpart_gate'):
        rmc.field_load(files['field'], files['lifts'], files['volumes'])
        be = stage8.Stage8Backend(files, w.mesh, stage8.VARIANTS['band_lr'], 20000, 0, 0, 1, (3, 3))
        ctx = bfm.setup(rmc, files, 128, 16)
        split = np.load('/home/claude/vwork/lab/relift/splits.npz')['sweep10'].astype(float)
        if args.t34:
            variants = variants_t34
        for name, inc in variants.items():
            hy = dict(d=4.0, t1=True, Nz=4000, M=64, skip=None if args.noskip else (0, 1.0, 1.0e4),
                      table=(32, 32, 64))
            if inc == 't34':
                hy['t34'] = 0.5
            elif inc:
                hy['inc'] = inc
            mg = dict(mgxs=files['mgxs'], prior_rays=500, match=True)
            lr = lrm.LongRayResidual(rmc, be.rep, files, base, ctx, 128, 16, mg=mg, hybrid=hy)
            lr.control_amp = 'b'
            lr.n_rays = 50
            lr.set_mg_split(split, files, match=True)
            rows, W, w2, T = [], [], [], []
            for rep in range(args.R):
                outg = lr.generation((1.0, 1.0), (1.0, 1.0), k_field, seed=91000 + 101 * rep)
                p = lr._hy_parts
                if args.t34:
                    ps = outg['s']
                    sel = np.isin(ps['org'], (2, 3, 5))
                    p = {kk: ps[kk][sel] for kk in ('r', 'E', 'w')}
                reg = rmc.field_locate(p['r'])
                m = np.where(reg >= 0, lr.region_mat[np.maximum(reg, 0)], -1)
                e = np.clip(np.searchsorted(eb, p['E']) - 1, 0, eb.size - 2)
                key = np.where(m >= 0, m * (eb.size - 1) + e, 2 * (eb.size - 1))
                rows.append(np.bincount(key, weights=p['w'], minlength=2 * (eb.size - 1) + 1))
                W.append(float(np.abs(p['w']).sum()))
                w2.append(float((p['w'] ** 2).sum()))
                T.append(lr.cost.get('hybrid', 0.0))
                print(name, rep, 'W %.4f net %.5f w2 %.3e' % (W[-1], p['w'].sum(), w2[-1]), flush=True)
            rows = np.array(rows)
            res[name] = dict(mean=rows.mean(0).tolist(), se=(rows.std(0, ddof=1) / np.sqrt(args.R)).tolist(),
                             W=float(np.mean(W)), w2=float(np.mean(w2)), n=len(p['w']),
                             t=float(np.diff(T).mean()) if len(T) > 1 else 0.0)
        for name in ([v for v in variants if v != 'old']):
            a, b = np.array(res['old']['mean']), np.array(res[name]['mean'])
            sa, sb = np.array(res['old']['se']), np.array(res[name]['se'])
            z = (b - a) / np.sqrt(sa ** 2 + sb ** 2 + 1e-300)
            sig = np.abs(a) > 3 * sa
            res[name]['z'] = z.tolist()
            res[name]['chi2_per_bin'] = float(np.mean(z[np.isfinite(z) & (sa + sb > 0)] ** 2))
            res[name]['net_total'] = [float(b.sum()), float(np.sqrt((sb ** 2).sum()))]
        res['old']['net_total'] = [float(np.sum(res['old']['mean'])), float(np.sqrt(np.sum(np.square(res['old']['se']))))]
        open(args.out, 'w').write(json.dumps(res, indent=1))
        for name in res:
            print(name, 'W %.4f w2 %.3e t %.2f net %.5f +- %.5f chi2/bin %s' % (
                res[name]['W'], res[name]['w2'], res[name]['t'], res[name]['net_total'][0],
                res[name]['net_total'][1], res[name].get('chi2_per_bin')))


if __name__ == '__main__':
    main()
