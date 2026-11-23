"""T2 on all-band rays (rmc.band_ray_t2) against T2 on the long rays (the w2
part of rmc.long_ray_residual): importance-weighted yield Y over R
repetitions, its mean, sd, time and noise per root second, sum |w|.

    python t2_band_noise.py WORK R CONFIG [CONFIG ...]
    CONFIG: n_rays:n_sites:n_sample   (e.g. 2:4000:0, 8:2000:128)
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
import residual_efficiency as reff


def main():
    work, R = sys.argv[1], int(sys.argv[2])
    configs = [tuple(int(x) for x in c.split(':')) for c in sys.argv[3:]]
    import openmc.lib.rmc as rmc
    w, files0, _ = fl.fine_lift_files(work, bfm.FINE)
    files = bfm.band_files(files0, 128, 16)
    with h5py.File(files['field']) as f:
        k = float(f.attrs['k_mg'])
    d = bfm.band_work(files0, 128, 16)
    with pipeline.ce_session(w.model, w.mesh, d / 'session_t2band'):
        rmc.field_load(files['field'], files['lifts'], files['volumes'])
        table = np.load(files0['work'] / 'importance_table_own.npy')
        ctx = bfm.setup(rmc, files, 128, 16)
        rep = canc.Representation(rmc, files, w.mesh)
        lr = lrm.LongRayResidual(rmc, rep, files, files0, ctx, 128, 16)
        eta = lambda r, E: reff.lookup(table, rmc, r, E)
        phi = lr.Phi_F / lr.V[:, None]
        rows = {('long',): []}
        for c in configs:
            rows[c] = []
        info0 = None
        for i in range(R):
            seed = 4242 + 7919 * i
            t0 = time.time()
            pts, st = rmc.long_ray_residual(lr.n_rays, lr.K, lr.n_sites, lr.e_edges, lr.e_cdf, phi_cv=phi,
                                            k=k, seed=seed)
            dt = time.time() - t0
            et = eta(pts['r'], pts['E'])
            row = dict(t=dt)
            for ti, t in enumerate('sf'):
                s_ = pts['tag'] == ti
                row[f'{t}_T2'] = float((pts['w2'][s_] * et[s_]).sum())
                row[f'{t}_T2_abs'] = st[f'{t}_T2_abs']
                row[f'{t}_T2_net'] = st[f'{t}_T2_sum']
            rows[('long',)].append(row)
            for c in configs:
                nr, ns, nsm = c
                t0 = time.time()
                p2, Phi, info = rmc.band_ray_t2(nr, ns, phi, k=k, n_sample=nsm, seed=seed + 17)
                dt = time.time() - t0
                info0 = info
                et = eta(p2['r'], p2['E'])
                row = dict(t=dt, n=int(len(p2['w'])))
                for ti, t in enumerate('sf'):
                    s_ = p2['tag'] == ti
                    row[f'{t}_T2'] = float((p2['w'][s_] * et[s_]).sum())
                    row[f'{t}_T2_abs'] = float(np.abs(p2['w'][s_]).sum())
                    row[f'{t}_T2_net'] = float(p2['w'][s_].sum())
                row['Phi_ratio'] = float(Phi.sum() / lr.Phi_F.sum())
                rows[c].append(row)
            print(i, {str(kk): {a: round(b, 5) for a, b in v[-1].items()} for kk, v in rows.items()}, flush=True)
        res = {}
        for kk, v in rows.items():
            out = {}
            for a in v[0]:
                x = np.array([r[a] for r in v])
                out[a] = dict(mean=float(x.mean()), se=float(x.std(ddof=1) / np.sqrt(R)), sd=float(x.std(ddof=1)))
            tt = out['t']['mean']
            for t in 'sf':
                out[f'{t}_noise_per_root_s'] = out[f'{t}_T2']['sd'] * np.sqrt(tt)
            res[':'.join(map(str, kk))] = out
        res['dead'] = info0['dead'] if info0 else None
        json.dump(res, open('/home/claude/vwork/bandruns/t2_band_noise.json', 'w'), indent=1)
        for kk, v in res.items():
            if kk == 'dead':
                print('dead', v)
                continue
            print(kk, 'Y', round(v['s_T2']['mean'], 4), '+-', round(v['s_T2']['se'], 4), 'sd', round(v['s_T2']['sd'], 4),
                  't', round(v['t']['mean'], 3), 'per rs', round(v['s_noise_per_root_s'], 4),
                  'abs', round(v['s_T2_abs']['mean'], 3), 'net', round(v['s_T2_net']['mean'], 4), '+-', round(v['s_T2_net']['se'], 4),
                  'f per rs', round(v['f_noise_per_root_s'], 5))


if __name__ == '__main__':
    main()
