"""T2 with paired orientations and a fine (subcell x P_N) control on all-band
rays (rmc.band_ray_t2p + fine_control.AddBack): importance-weighted yield Y
of T2 (rays + add-back) over R repetitions; mean, sd, time, noise per root
second, sum |w| of each part.

    python t2p_noise.py WORK R N_RAYS N_SITES PITCH PILOT CONFIG [CONFIG ...]
    CONFIG: pair:order:mode  pair 0/1/2; order -1 flat, 0..2; mode frozen
            (pilot of PILOT calls) or lag (running over the earlier
            repetitions, prior 25 rays as flat)
"""
import json
import sys
import time

import h5py
import numpy as np

import band_field as bfm
import cancellation as canc
import fine_control as fc
import fine_lifts as fl
import long_ray as lrm
import pipeline
import residual_efficiency as reff


def main():
    work, R, NR, NS = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    pitch, P = float(sys.argv[5]), int(sys.argv[6])
    NSIG = 8
    PRIOR = 4.0
    NADD = 20000
    configs = []
    for c in sys.argv[7:]:
        a, b, m = c.split(':')
        configs.append((int(a), int(b), m))
    import openmc.lib.rmc as rmc
    w, files0, _ = fl.fine_lift_files(work, bfm.FINE)
    files = bfm.band_files(files0, 128, 16)
    with h5py.File(files['field']) as f:
        k = float(f.attrs['k_mg'])
    d = bfm.band_work(files0, 128, 16)
    with pipeline.ce_session(w.model, w.mesh, d / 'session_t2p'):
        rmc.field_load(files['field'], files['lifts'], files['volumes'])
        table = np.load(files0['work'] / 'importance_table_own.npy')
        ctx = bfm.setup(rmc, files, 128, 16)
        rep = canc.Representation(rmc, files, w.mesh)
        lr = lrm.LongRayResidual(rmc, rep, files, files0, ctx, 128, 16)
        eta = lambda r, E: reff.lookup(table, rmc, r, E)
        phi = lr.Phi_F / lr.V[:, None]
        lo, hi = np.min(rep.lo, axis=0), np.max(rep.hi, axis=0)
        t0 = time.time()
        h = fc.subcells(rmc, lr.V, lo, hi, pitch)
        NL = phi.shape[1]
        import os
        if os.environ.get('FC_PERBAND'):
            h['lane_class'], h['nclass'] = np.arange(NL, dtype=np.int32), NL
        else:
            h['lane_class'], h['nclass'] = fc.lane_classes(rmc, lr, ctx, NSIG)
        print('subcells', h['ncell'], 'NL', NL, 'classes', h['nclass'], 'geom s', round(time.time() - t0, 1), flush=True)
        add = fc.AddBack(rmc, lr.tables, h, lr)
        orders = [c[1] for c in configs if c[1] >= 0]
        tal = max(orders) if orders else -1
        # pilot (frozen control)
        pilot = fc.Moments(h, phi, max(tal, 0), lr.vbox, 200.0)
        tp = time.time()
        for i in range(P):
            _, H, _ = rmc.band_ray_t2p(NR, 1, phi, k=k, pair=2, h=h, h_tally=tal, seed=777 + 7919 * i)
            pilot.add(H, NR, h['last_track'])
        tp = time.time() - tp
        for rat in (False, True):
            cb = pilot.coef(max(tal, 0), ratio=rat)
            wt = h['vol'][:, None] * pilot.Phi[h['region']]
            print('ratio', rat, 'pilot b0 weighted mean', float((cb[:, :, 0] * wt).sum() / wt.sum()),
                  'weighted sd', float(np.sqrt(((cb[:, :, 0] - 1) ** 2 * wt).sum() / wt.sum())), flush=True)
        cb = pilot.coef(max(tal, 0))
        wt = h['vol'][:, None] * pilot.Phi[h['region']]
        print('pilot b0 weighted mean', float((cb[:, :, 0] * wt).sum() / wt.sum()),
              'weighted sd', float(np.sqrt(((cb[:, :, 0] - 1) ** 2 * wt).sum() / wt.sum())),
              'b1 rms', float(np.sqrt(((cb[:, :, 1:] ** 2).sum(2) * wt).sum() / wt.sum())) if cb.shape[2] > 1 else 0,
              flush=True)
        lag = {c: fc.Moments(h, phi, max(tal, 0), lr.vbox, 200.0) for c in configs if c[2].startswith('lag')}
        rows = {c: [] for c in configs}
        for i in range(R):
            seed = 4242 + 7919 * i
            for c in configs:
                pair, order, mode = c
                coef = None
                if order >= 0:
                    rat = mode.endswith('R')
                    coef = (pilot.coef(order, ratio=rat) if mode.startswith('frozen')
                            else lag[c].coef(order, prior=PRIOR, ratio=rat))
                t0 = time.time()
                p2, H, info = rmc.band_ray_t2p(NR, NS, phi, k=k, pair=pair, h=h if (order >= 0 or c in lag) else None,
                                               h_order=order, h_tally=tal if c in lag else -1, h_coef=coef,
                                               seed=seed + 17)
                t_r = time.time() - t0
                if c in lag:
                    lag[c].add(H, NR, h['last_track'])
                et = eta(p2['r'], p2['E'])
                row = dict(t_rays=t_r)
                for ti, t in enumerate('sf'):
                    s_ = p2['tag'] == ti
                    row[f'{t}_Y'] = float((p2['w'][s_] * et[s_]).sum())
                    row[f'{t}_ray_abs'] = float(np.abs(p2['w'][s_]).sum())
                    row[f'{t}_ray_net'] = float(p2['w'][s_].sum())
                    row[f'{t}_add_abs'] = 0.0
                row['t_add'] = 0.0
                if order >= 0:
                    rng = np.random.default_rng(seed + 3)
                    ab, ai = add.sample(coef, phi, NADD, k, rng, seed + 5)
                    row['t_add'] = ai['time']
                    for t in 'sf':
                        b = ab[t]
                        if b is None or len(b['w']) == 0:
                            continue
                        e2 = eta(b['r'], b['E'])
                        row[f'{t}_Y'] += float((b['w'] * e2).sum())
                        row[f'{t}_add_abs'] = float(np.abs(b['w']).sum())
                row['t'] = row['t_rays'] + row['t_add']
                rows[c].append(row)
            print(i, {':'.join(map(str, c)): {a: round(b, 4) for a, b in v[-1].items()} for c, v in rows.items()},
                  flush=True)
        res = dict(pilot_time=tp, ncell=h['ncell'], pitch=pitch, n_rays=NR, n_sites=NS)
        for c, v in rows.items():
            out = {}
            for a in v[0]:
                x = np.array([r[a] for r in v])
                out[a] = dict(mean=float(x.mean()), se=float(x.std(ddof=1) / np.sqrt(R)), sd=float(x.std(ddof=1)))
            for t in 'sf':
                out[f'{t}_noise_per_root_s'] = out[f'{t}_Y']['sd'] * np.sqrt(out['t']['mean'])
            res[':'.join(map(str, c))] = out
            print(':'.join(map(str, c)), 'Y', round(out['s_Y']['mean'], 4), '+-', round(out['s_Y']['se'], 4),
                  'sd', round(out['s_Y']['sd'], 4), 't', round(out['t']['mean'], 2),
                  'per rs', round(out['s_noise_per_root_s'], 4), 'ray abs', round(out['s_ray_abs']['mean'], 3),
                  'add abs', round(out['s_add_abs']['mean'], 3), 'f per rs', round(out['f_noise_per_root_s'], 5),
                  flush=True)
        json.dump(res, open(f'/home/claude/vwork/bandruns/t2p_noise_{pitch}.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
