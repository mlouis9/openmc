"""The sweep-flux control for T2: T2 computed against this generation's single
band sweep flux phi_hat (independent rays, all bands), plus the mismatch

    M = K (phi_hat - phi_bar) g / 4 pi = (K_low + Delta K)(phi_hat - phi_bar) / 4 pi,

booked deterministically (placed with many particles), with T3, T4 at phi_bar.
The sum T2(phi_hat) + M has the expectation of T2(phi_bar) for any phi_hat.
Measured as the importance-weighted yield Y (as term_noise.py) over R
repetitions, against T2 at phi_bar on the same seeds.

    python t2cv_noise.py WORK [R] [N_SWEEP_RAYS ...]
"""
import json
import sys
import time

import h5py
import numpy as np

import band_field as bfm
import cancellation as canc
import data_term as dtm
import fine_lifts as fl
import long_ray as lrm
import pipeline
import residual_efficiency as reff


def main():
    work = sys.argv[1]
    R = int(sys.argv[2]) if len(sys.argv) > 2 else 16
    sweeps = [int(x) for x in sys.argv[3:]] or [2, 8]
    import openmc.lib.rmc as rmc
    w, files0, _ = fl.fine_lift_files(work, bfm.FINE)
    files = bfm.band_files(files0, 128, 16)
    with h5py.File(files['field']) as f:
        k = float(f.attrs['k_mg'])
    d = bfm.band_work(files0, 128, 16)
    with pipeline.ce_session(w.model, w.mesh, d / 'session_t2cv'):
        rmc.field_load(files['field'], files['lifts'], files['volumes'])
        table = np.load(files0['work'] / 'importance_table_own.npy')
        ctx = bfm.setup(rmc, files, 128, 16)
        rep = canc.Representation(rmc, files, w.mesh)
        lr = lrm.LongRayResidual(rmc, rep, files, files0, ctx, 128, 16)
        eta = lambda r, E: reff.lookup(table, rmc, r, E)
        rng = np.random.default_rng(11)

        def ydet(arr, edges, tag, n=400000):
            p = lr._place(arr, n, edges, tag, rng)
            return 0.0 if p is None else float((p['w'] * eta(p['r'], p['E'])).sum())

        def rays(phi, seed):
            t0 = time.time()
            pts, st = rmc.long_ray_residual(lr.n_rays, lr.K, lr.n_sites, lr.e_edges, lr.e_cdf,
                                            phi_cv=phi / lr.V[:, None], a=(1.0, 1.0), k=k, seed=seed)
            dt = time.time() - t0
            et = eta(pts['r'], pts['E'])
            out = dict(t=dt)
            for ti, t in enumerate('sf'):
                s_ = pts['tag'] == ti
                out[t] = float((pts['w'][s_] * et[s_]).sum())
                out[f'{t}_T2'] = float((pts['w2'][s_] * et[s_]).sum())
                out[f'{t}_abs'] = float(np.abs(pts['w'][s_]).sum())
                out[f'{t}_T2_abs'] = st[f'{t}_T2_abs']
            return out

        rows = []
        for i in range(R):
            seed = 5000 + 7919 * i
            row = dict(base=rays(lr.Phi_F, seed))
            for ns in sweeps:
                t0 = time.time()
                Ph, _ = rmc.band_sweep(ns, dead=40.0, active=200.0, seed=seed + 17 * ns, tags=3)
                ts = time.time() - t0
                r_ = rays(Ph, seed)
                D = Ph - lr.Phi_F
                em = dtm.emission(lr.dk, D, lr.off, lr.region_mat, lr.n_sub, lr.nF)
                c = lr.tables.collide(D, lr.off, lr.region_mat, which=('el', 'ne', 'fp'))
                Ms_f, Ms_s = c['el'] + c['ne'], em['el']
                Mf_f, Mf_s = c['fp'] / k, em['fp'] / k
                r_['t_sweep'] = ts
                r_['s_M'] = ydet(Ms_f, lr.fine, 0) + ydet(Ms_s, lr.sub, 0)
                r_['f_M'] = ydet(Mf_f, lr.fine, 1) + ydet(Mf_s, lr.sub, 1)
                r_['s_M_abs'] = float(np.abs(Ms_f).sum() + np.abs(Ms_s).sum())
                r_['f_M_abs'] = float(np.abs(Mf_f).sum() + np.abs(Mf_s).sum())
                row[f'sw{ns}'] = r_
            rows.append(row)
            print(json.dumps(row), flush=True)
        res = {}
        for key in rows[0]:
            A = rows[0][key].keys()
            res[key] = {}
            for a in A:
                v = np.array([r[key][a] for r in rows])
                res[key][a] = dict(mean=float(v.mean()), sd=float(v.std(ddof=1)))
            for t in 'sf':
                y = np.array([r[key][t] + r[key].get(f'{t}_M', 0.0) for r in rows])
                tt = np.mean([r[key]['t'] + r[key].get('t_sweep', 0.0) for r in rows])
                res[key][f'{t}_total'] = dict(mean=float(y.mean()), se=float(y.std(ddof=1) / np.sqrt(R)),
                                              sd=float(y.std(ddof=1)),
                                              noise_per_root_s=float(y.std(ddof=1) * np.sqrt(tt)), time=float(tt))
        json.dump(dict(R=R, res=res, rows=rows), open('t2cv_noise.json', 'w'), indent=1)
        for key in res:
            print(key, {t: res[key][f'{t}_total'] for t in 'sf'})


if __name__ == '__main__':
    main()
