"""Noise and weight of the long-ray residual with the shaped control
(shape_control.py) against the flat control, by the importance-weighted
yield Y over R repetitions (as term_noise.py).

    python shape_noise.py WORK [R] [CALLS RAYS] [N_TS] [DIMS]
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
import shape_control as shc


def main():
    work = sys.argv[1]
    R = int(sys.argv[2]) if len(sys.argv) > 2 else 16
    calls = int(sys.argv[3]) if len(sys.argv) > 3 else 20
    rays = int(sys.argv[4]) if len(sys.argv) > 4 else 10
    n_ts = int(sys.argv[5]) if len(sys.argv) > 5 else 20000
    import openmc.lib.rmc as rmc
    w, files0, _ = fl.fine_lift_files(work, bfm.FINE)
    files = bfm.band_files(files0, 128, 16)
    with h5py.File(files['field']) as f:
        k = float(f.attrs['k_mg'])
    d = bfm.band_work(files0, 128, 16)
    with pipeline.ce_session(w.model, w.mesh, d / 'session_shape'):
        rmc.field_load(files['field'], files['lifts'], files['volumes'])
        table = np.load(files0['work'] / 'importance_table_own.npy')
        ctx = bfm.setup(rmc, files, 128, 16)
        rep = canc.Representation(rmc, files, w.mesh)
        lr = lrm.LongRayResidual(rmc, rep, files, files0, ctx, 128, 16)
        eta = lambda r, E: reff.lookup(table, rmc, r, E)
        lo, hi = np.min(rep.lo, axis=0), np.max(rep.hi, axis=0)
        t0 = time.time()
        cen, S = shc.region_geometry(rmc, lr.V, lo, hi, cache=d / 'region_geometry.npz')
        t_geo = time.time() - t0
        mfile = d / f'shape_moments_{calls}x{rays}.npz'
        try:
            z = np.load(mfile)
            Mx, J, t_mom = z['Mx'], z['J'], float(z['t'])
        except Exception:
            Mx, J, inf = shc.sweep_moments(rmc, cen, calls=calls, rays=rays)
            t_mom = inf['time']
            np.savez(mfile, Mx=Mx, J=J, t=t_mom)
        G, cur = shc.gradients(Mx, J, S, lr.V)
        mode = sys.argv[6] if len(sys.argv) > 6 else 'both'
        if mode == 'lin':
            cur = np.zeros_like(cur)
        elif mode == 'p1':
            G = np.zeros_like(G)
        ts = shc.ShapeTerm(rmc, rep, lr.tables, ctx, lr.V, cen, S, G, cur)
        print(json.dumps(dict(t_geometry=t_geo, t_moments=t_mom, M=ts.M)), flush=True)
        rng = np.random.default_rng(17)

        def rays_(shape, seed):
            if shape:
                rmc.long_ray_set_shape(G, cur, cen)
            else:
                rmc.long_ray_set_shape(None)
            t0 = time.time()
            pts, st = rmc.long_ray_residual(lr.n_rays, lr.K, lr.n_sites, lr.e_edges, lr.e_cdf,
                                            phi_cv=lr.Phi_F / lr.V[:, None], a=(1.0, 1.0), k=k, seed=seed)
            out = dict(t=time.time() - t0)
            et = eta(pts['r'], pts['E'])
            for ti, t in enumerate('sf'):
                s_ = pts['tag'] == ti
                out[t] = float((pts['w'][s_] * et[s_]).sum())
                out[f'{t}_T1'] = float((pts['w1'][s_] * et[s_]).sum())
                out[f'{t}_T2'] = float((pts['w2'][s_] * et[s_]).sum())
                out[f'{t}_abs'] = float(np.abs(pts['w'][s_]).sum())
                out[f'{t}_T1_abs'] = st[f'{t}_T1_abs']
                out[f'{t}_T2_abs'] = st[f'{t}_T2_abs']
            out['n_points'] = int(len(pts['w']))
            return out

        rows = []
        for i in range(R):
            seed = 9000 + 7919 * i
            row = dict(flat=rays_(False, seed), shaped=rays_(True, seed))
            bank, inf = ts.sample(n_ts, 1.0, k, rng, seed + 3)
            sh = row['shaped']
            sh['t_TS'] = inf['time']
            for t in 'sf':
                b = bank[t]
                y = float((b['w'] * eta(b['r'], b['E'])).sum()) if len(b['w']) else 0.0
                sh[f'{t}_TS'] = y
                sh[f'{t}_TS_abs'] = inf[f'{t}_TS_abs']
                sh[f'{t}_TS_net'] = inf[f'{t}_TS_net']
                sh[f'{t}_total'] = sh[t] + y
                row['flat'][f'{t}_total'] = row['flat'][t]
            rows.append(row)
            print(json.dumps(row), flush=True)
        rmc.long_ray_set_shape(None)
        res = {}
        for key in ('flat', 'shaped'):
            res[key] = {}
            for a in rows[0][key]:
                v = np.array([r[key][a] for r in rows])
                res[key][a] = dict(mean=float(v.mean()), se=float(v.std(ddof=1) / np.sqrt(R)),
                                   sd=float(v.std(ddof=1)))
            tt = np.mean([r[key]['t'] + r[key].get('t_TS', 0.0) for r in rows])
            res[key]['time'] = float(tt)
            for t in 'sf':
                res[key][f'{t}_noise_per_root_s'] = res[key][f'{t}_total']['sd'] * np.sqrt(tt)
        out = dict(mode=mode, R=R, calls=calls, rays=rays, n_ts=n_ts, t_geometry=t_geo, t_moments=t_mom,
                   res=res, rows=rows)
        open(f'/home/claude/vwork/bandruns/shape_noise_{mode}_{calls}x{rays}.json', 'w').write(json.dumps(out, indent=1))
        for key in res:
            print(key, {a: (round(v['mean'], 4), round(v['sd'], 4)) if isinstance(v, dict) else round(v, 4)
                        for a, v in res[key].items()})


if __name__ == '__main__':
    main()
