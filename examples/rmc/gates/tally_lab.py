"""Noise of the field part of the fuel regions' nu-fission rates estimated on
the residual rays (no separate point estimator), MG field with the swept
band split, a = b = 1.

Per generation and fuel region it records
  MG    the tandem multigroup sweeps' production, sum_g nuSf_g phi_g, with
        phi from this generation's MG lane track integrals;
  CE    the plain CE production of the field's first-flight flux on the lanes
        (energy sampled by the residual's proposal, weight 1/p(E));
  CE-B  the same minus the CE production density times the lane's band flux;
  CE-C  the same minus the CE production density times the flat control
        (MG flux times the band split), whose expectation is deterministic;
  BL    the band field's production from the lane constants: the lane-averaged
        CE production density <nu Sigma_f>_l times the band flux, which has the
        expectation of the subtracted term in CE-B;
  FLD   BL + CE-B, the field part of the production (expectation CE).
The relative standard deviation per generation (RMS over fuel regions,
relative to the mean CE rate) is reported for each.

    python gates/tally_lab.py WORK OUT.json [--R 24] [--stride 1]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('work')
    ap.add_argument('out')
    ap.add_argument('--R', type=int, default=24)
    ap.add_argument('--stride', type=int, default=1)
    ap.add_argument('--lifts', default='/home/claude/vwork/lab/relift/lifts_sweep10.h5')
    ap.add_argument('--split', default='/home/claude/vwork/lab/relift/splits.npz')
    ap.add_argument('--pair', action='store_true')
    ap.add_argument('--n-rays', type=int, default=500)
    ap.add_argument('--sweep-rays', type=int, nargs='*', default=[10, 40])
    ap.add_argument('--sweeps', type=int, default=4)
    ap.add_argument('--sweep-dead', type=float, default=40.0)
    args = ap.parse_args()
    import h5py
    import openmc.lib.rmc as rmc
    import band_field as bfm, fine_lifts as fl, long_ray as lrm, pipeline, stage8
    w, files, _ = fl.fine_lift_files(args.work, [200, 200, 200, 200, 200, 4000, 800, 200])
    files['lifts'] = args.lifts
    base = dict(files)
    with h5py.File(files['field']) as f:
        k_field = float(f.attrs['k_mg'])
    with pipeline.ce_session(w.model, w.mesh, files['work'] / 'tally_lab'):
        rmc.field_load(files['field'], files['lifts'], files['volumes'])
        be = stage8.Stage8Backend(files, w.mesh, stage8.VARIANTS['band_lr'], 20000, 0, 0, 1, (3, 3))
        ctx = bfm.setup(rmc, files, 128, 16)
        mg = dict(mgxs=files['mgxs'], prior_rays=0, match=True, stride=args.stride)
        lr = lrm.LongRayResidual(rmc, be.rep, files, base, ctx, 128, 16, mg=mg)
        lr.control_amp = 'b'
        lr.pair = args.pair
        lr.n_rays = args.n_rays
        lr.set_mg_split(np.load(args.split)['sweep10'].astype(float), files, match=True)
        R = len(lr.V)
        fuel = np.flatnonzero(lr.region_mat == 0)
        rows = dict(MG=[], CE=[], CEB=[], CEC=[], BL=[], FLD=[], LMG=[], DMG=[], FMG=[], LMGr=[], FMGr=[])
        # MG-consistent decomposition: the flux lift h_mg(E) (per eV, unit
        # integral over each group) reconstructs the MG flux in energy; the low
        # part uses sigma_mg = int_g nuSf(E)/k h_mg(E) dE, integrated exactly
        # (trapezoid on the union grid refined by the lift edges, lin-lin data)
        edges_f = np.array(rmc.field_groups())
        with h5py.File(files['lifts']) as lf:
            fine = lf['fine_edges'][()]
            hphi = lf['h_phi'][()].reshape(-1, fine.size - 1)
            mids = lf['material_ids'][()]
        id2row = {int(mm): j for j, mm in enumerate(mids)}
        Gf = edges_f.size - 1
        sig_mg = np.zeros((len(ctx['mats']), Gf))
        for mi, mid in ctx['mats'].items():
            row = id2row.get(int(mid), 0)
            for g in range(Gf):
                pts = np.union1d(np.asarray(ctx['grids'][g], float),
                                 fine[(fine >= edges_f[g]) & (fine <= edges_f[g + 1])])
                pts = pts[(pts >= max(edges_f[g], 1e-5)) & (pts <= edges_f[g + 1])]
                _, _, nf = rmc.xs(mid, pts)
                jb = np.clip(np.searchsorted(fine, 0.5 * (pts[:-1] + pts[1:]), side='right') - 1, 0, fine.size - 2)
                hv = hphi[row, jb]
                sig_mg[mi, g] = float(np.sum(0.5 * (nf[:-1] + nf[1:]) * np.diff(pts) * hv)) / k_field
        res_sig = sig_mg.tolist()
        matrow = np.array([id2row.get(int(ctx['mats'][mi]), 0) for mi in sorted(ctx['mats'])])
        mgC = 4.0 * np.pi * lr.vbox / (lr.active * lr.n_rays)
        dbg_rec, dbg_low, dbg_ce = [], [], []
        off = bfm.offsets(lr.tables)
        NF = np.zeros((len(lr.tables.mats), off[-1]))
        for mi in lr.tables.mats:
            for g in range(lr.tables.G):
                v = lr.tables.nu_fission(mi, g)
                NF[mi, off[g]:off[g] + v.size] = v
        T = []
        tl_all = []
        for rep in range(args.R):
            I0, L0 = lr.mg_I.copy(), lr.mg_len.copy()
            t0 = time.time()
            lr.generation((1.0, 1.0), (1.0, 1.0), k_field, seed=81000 + 101 * rep)
            T.append(time.time() - t0)
            dI, dL = lr.mg_I - I0, lr.mg_len - L0
            phi = 4.0 * np.pi * lr.V[None, :, None] * dI / np.where(dL > 0, dL, np.inf)[None, :, None]
            phi = phi.sum(0)                                         # both tags at unit amplitude
            m = np.maximum(lr.region_mat, 0)
            rows['MG'].append((lr.mg_nsf[m] * phi).sum(1))
            rows['LMG'].append(k_field * mgC * (sig_mg[m] * dI.sum(0)).sum(1))
            rows['LMGr'].append(k_field * (sig_mg[m] * phi).sum(1))
            tl = getattr(lr, '_last_tallies', None)
            tl_all.append(dict(region=tl['region'].copy(), lane=tl['lane'].copy(), ck=tl['ck'].copy(), value=tl['value'].copy()))
            if tl is None:
                raise RuntimeError('no lane tallies in lr.info')
            reg = tl['region']
            for key, val in (('CE', tl['fce']), ('CEB', tl['fce'] - tl['fb']), ('CEC', tl['fce'] - tl['fr'])):
                rows[key].append(np.bincount(reg, weights=val, minlength=R))
            mreg = np.maximum(lr.region_mat[reg], 0)
            jf = np.clip(np.searchsorted(fine, tl['E'], side='right') - 1, 0, fine.size - 2)
            hrow = matrow[mreg]
            dmg = tl['fce'] - tl['ck'] * tl['pf'] * hphi[hrow, jf] * (tl['m0'] + tl['m1'])
            gq = np.clip(np.searchsorted(edges_f, tl['E'], side='right') - 1, 0, Gf - 1)
            sub = tl['ck'] * tl['pf'] * hphi[hrow, jf] * (tl['m0'] + tl['m1'])
            fz = lr.region_mat[reg] == 0
            dbg_rec.append(np.bincount(gq[fz], weights=sub[fz], minlength=Gf))
            dbg_low.append(k_field * mgC * (sig_mg[0][None, :] * dI.sum(0)[lr.region_mat == 0]).sum(0))
            dbg_ce.append(np.bincount(gq[fz], weights=tl['fce'][fz], minlength=Gf))
            rows['DMG'].append(np.bincount(reg, weights=np.nan_to_num(dmg), minlength=R))
            rows['FMG'].append(rows['LMG'][-1] + rows['DMG'][-1])
            rows['FMGr'].append(rows['LMGr'][-1] + rows['DMG'][-1])
            bl = NF[np.maximum(lr.region_mat[reg], 0), tl['lane']] / k_field * tl['ck'] * tl['value']
            rows['BL'].append(np.bincount(reg, weights=bl, minlength=R))
            rows['FLD'].append(rows['BL'][-1] + rows['CEB'][-1])
            print(rep, 't %.1f' % T[-1], flush=True)
        res = dict(R=args.R, stride=args.stride, t=float(np.mean(T[1:])), sig_mg=res_sig,
                   dbg_rec=np.mean(dbg_rec, 0).tolist(), dbg_low=np.mean(dbg_low, 0).tolist(), dbg_ce=np.mean(dbg_ce, 0).tolist())
        # the band field's production from full band sweeps (every lane):
        # low_r = sum_l <nu Sigma_f>_l / k_field Phi_b[r, l]
        fbm = np.array(rows['CE']).mean(0) - np.array(rows['CEB']).mean(0)
        # exact lane constants from the transport code's own nu-fission
        # (rmc.xs at each material's temperature, 4-point Gauss-Legendre in
        # lethargy per bin of the lane)
        import openmc.lib
        xg, xw = np.polynomial.legendre.leggauss(4)
        NFx = np.zeros_like(NF)
        kT_of = {}
        for c in openmc.lib.cells.values():
            fill = c.fill
            for mm in (fill if isinstance(fill, (list, tuple)) else [fill]):
                if isinstance(mm, openmc.lib.Material):
                    kT_of.setdefault(mm.id, float(np.atleast_1d(c.get_temperature())[0]) * 8.617333262e-5)
        for mi, mid in ctx['mats'].items():
            for g in range(lr.tables.G):
                e = np.asarray(ctx['grids'][g], float); u0, u1 = np.log(e[:-1]), np.log(e[1:])
                band, mass = ctx['info'][(mi, g)]['band'], ctx['info'][(mi, g)]['mass']
                uu = 0.5 * (u0 + u1)[:, None] + 0.5 * (u1 - u0)[:, None] * xg[None, :]
                ww = 0.5 * (u1 - u0)[:, None] * xw[None, :]
                _, _, nfx = rmc.xs(mid, np.exp(uu).ravel(), kT=kT_of.get(mid, 294.0 * 8.617333262e-5))
                v = np.bincount(band, weights=(nfx.reshape(uu.shape) * ww).sum(1), minlength=mass.size) / mass
                NFx[mi, off[g]:off[g] + v.size] = v
        res['kT'] = {str(k): v for k, v in kT_of.items()}
        res['NFx_over_NF_fuel'] = float((NFx[0] * (NF[0] > 0)).sum() / NF[0].sum())
        blx = []
        for tlr in tl_all:
            m_ = np.maximum(lr.region_mat[tlr['region']], 0)
            blx.append(np.bincount(tlr['region'], weights=NFx[m_, tlr['lane']] * tlr['ck'] * tlr['value'], minlength=R))
        blx = np.array(blx)[:, fuel]
        res['BLx_over_fb'] = float(blx.mean() / fbm[fuel].mean())
        res['BLx_over_fb_by_region_sd'] = float((blx.mean(0) / fbm[fuel]).std())
        NF = NFx
        for nr in args.sweep_rays:
            lows, ts = [], []
            for sd in range(args.sweeps):
                t0 = time.time()
                Ph, _ = rmc.band_sweep(nr, dead=args.sweep_dead, active=200.0, seed=7001 + 13 * sd + nr, tags=3)
                ts.append(time.time() - t0)
                m_ = np.maximum(lr.region_mat, 0)
                lows.append((NF[m_, :Ph.shape[1]] * Ph).sum(1) / k_field)
            lows = np.array(lows)[:, fuel]
            ratio = fbm[fuel] / lows.mean(0)
            res[f'sweep{nr}'] = dict(t=float(np.mean(ts)), rel_sd_rms=float(np.sqrt(np.mean((lows.std(0, ddof=1) / lows.mean(0)) ** 2))),
                                     ratio_mean=float(ratio.mean()), ratio_sd=float(ratio.std()))
        ref = np.array(rows['CE']).mean(0)[fuel]
        glob = {}
        for key in ('CE', 'FMG', 'FMGr', 'LMGr', 'DMG', 'MG'):
            gsum = np.array(rows[key])[:, fuel].sum(1) / np.array(rows['CE'])[:, fuel].sum(1).mean()
            glob[key] = [float(gsum.mean()), float(gsum.std(ddof=1) / np.sqrt(len(gsum))), float(gsum.std(ddof=1))]
        res['global_over_CEmean'] = glob
        for key, v in rows.items():
            v = np.array(v)[:, fuel]
            rel = v.std(0, ddof=1) / np.abs(ref)
            res[key] = dict(rel_sd_rms=float(np.sqrt(np.mean(rel ** 2))), mean_over_CE=float(v.mean() / ref.mean()))
        print(json.dumps(res, indent=1))
        open(args.out, 'w').write(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
