"""Noise and weight of each term of the long-ray residual (T1, T2, T3, T4)
and of the previous residual (part 8 / part 7 points against the band
partner, plus the bracket at fine-bin resolution), measured by the
importance-weighted total Y = sum_i w_i eta(x_i, E_i) over R independent
repetitions at a = b = 1, k = k_field (one generation's residual each).

    python term_noise.py WORK [R] [N_RAYS] [K] [N_SITES] [OUT]

eta: residual_efficiency.importance_table of the work directory (computed
and cached if absent). Reports, per term: mean and standard error of Y,
the noise per root second (sd(Y) x sqrt(time)), and the absolute weight.
The difference of the two methods' mean Y is the importance-weighted
projection term that the previous residual leaves out (plus its bracket's
error).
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
    work = sys.argv[1]
    R = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    NR = int(sys.argv[3]) if len(sys.argv) > 3 else 500
    K = int(sys.argv[4]) if len(sys.argv) > 4 else 4
    NS = int(sys.argv[5]) if len(sys.argv) > 5 else 8
    out = sys.argv[6] if len(sys.argv) > 6 else 'term_noise.json'
    import openmc.lib.rmc as rmc
    w, files0, _ = fl.fine_lift_files(work, bfm.FINE)
    files = bfm.band_files(files0, 128, 16)
    with h5py.File(files['field']) as f:
        k = float(f.attrs['k_mg'])
    d = bfm.band_work(files0, 128, 16)
    with pipeline.ce_session(w.model, w.mesh, d / 'session_term_noise'):
        rmc.field_load(files['field'], files['lifts'], files['volumes'])
        tpath = files0['work'] / 'importance_table_own.npy'
        if tpath.exists():
            table = np.load(tpath)
        else:
            t0 = time.time()
            table = reff.importance_table(rmc, files, k)
            np.save(tpath, table)
            print(f'importance table {time.time() - t0:.0f} s', flush=True)
        ctx = bfm.setup(rmc, files, 128, 16)
        rep = canc.Representation(rmc, files, w.mesh)
        lr = lrm.LongRayResidual(rmc, rep, files, files0, ctx, 128, 16, n_rays=NR, K=K, n_sites=NS)
        eta = lambda r, E: reff.lookup(table, rmc, r, E)
        rows = []
        for i in range(R):
            seed = 1000 + 7919 * i
            row = {}
            t0 = time.time()
            pts, st = rmc.long_ray_residual(NR, K, NS, lr.e_edges, lr.e_cdf,
                                            phi_cv=lr.phi_bar() / lr.V[:, None], a=(1.0, 1.0), k=k,
                                            seed=seed)
            row['t_rays'] = time.time() - t0
            et = eta(pts['r'], pts['E'])
            for ti, t in enumerate('sf'):
                s_ = pts['tag'] == ti
                row[f'{t}_T1'] = float((pts['w1'][s_] * et[s_]).sum())
                row[f'{t}_T2'] = float((pts['w2'][s_] * et[s_]).sum())
                row[f'{t}_rays'] = float((pts['w'][s_] * et[s_]).sum())
                row[f'{t}_T1_abs'] = st[f'{t}_T1_abs']
                row[f'{t}_T2_abs'] = st[f'{t}_T2_abs']
                row[f'{t}_rays_abs'] = float(np.abs(pts['w'][s_]).sum())
            # T3, T4 placed as in the iteration
            t0 = time.time()
            gen = lr.generation((1.0, 1.0), (1.0, 1.0), k, seed)
            row['t_generation'] = time.time() - t0
            info = lr.info
            for t in 'sf':
                for name in ('T3', 'T4'):
                    row[f'{t}_{name}_abs'] = info.get(f'{t}_{name}_abs', 0.0)
                    row[f'{t}_{name}_net'] = info.get(f'{t}_{name}_net', 0.0)
            # placed T3/T4 particles: the generation's banks hold rays first,
            # then T3, then T4 (counts in info)
            for ti, t in enumerate('sf'):
                b = gen[t]
                n_r = int((pts['tag'] == ti).sum()) if False else None
                et_b = eta(b['r'], b['E'])
                n3 = info.get(f'{t}_T3_n', 0)
                n4 = info.get(f'{t}_T4_n', 0)
                n_tot = len(b['w'])
                i3 = slice(n_tot - n4 - n3, n_tot - n4)
                i4 = slice(n_tot - n4, n_tot)
                row[f'{t}_T3'] = float((b['w'][i3] * et_b[i3]).sum())
                row[f'{t}_T4'] = float((b['w'][i4] * et_b[i4]).sum())
            # the previous residual: part 8 (s) / part 7 (f) points and the
            # fine-bin bracket against the build's averaged flux
            t0 = time.time()
            for t, part in (('s', 8), ('f', 7)):
                pp, _ = rmc.forward_points(t, part, 20000, a=(1.0, 1.0), k=k, lam=0.45, seed=seed + 3)
                wv = pp['w_ce'] - pp['w_mg']
                row[f'{t}_old_points'] = float((wv * eta(pp['r'], pp['E'])).sum())
                row[f'{t}_old_points_abs'] = float(np.abs(wv).sum())
            row['t_old_points'] = time.time() - t0
            rows.append(row)
            print(json.dumps({kk: round(v, 6) for kk, v in row.items() if v is not None}), flush=True)
        keys = [kk for kk in rows[0] if rows[0][kk] is not None]
        A = {kk: np.array([r[kk] for r in rows]) for kk in keys}
        res = {}
        for kk, v in A.items():
            res[kk] = dict(mean=float(v.mean()), se=float(v.std(ddof=1) / np.sqrt(R)), sd=float(v.std(ddof=1)))
        tr = A['t_rays'].mean()
        for t in 'sf':
            for name in ('T1', 'T2', 'rays'):
                res[f'{t}_{name}']['noise_per_root_s'] = res[f'{t}_{name}']['sd'] * np.sqrt(tr)
        json.dump(dict(R=R, n_rays=NR, K=K, n_sites=NS, k=k, res=res, rows=rows), open(out, 'w'), indent=1)


if __name__ == '__main__':
    main()
