"""Field/control laboratory: the injection of the residual at a = b = 1 for
several fields and controls, its decomposition by term, and the binned L1
norm of the true residual (netting over generations, extrapolated in
1/sqrt(n)).

    python gates/field_lab.py WORK OUT.json --field band|mg [--R 24]
        [--configs mat oracle nr mat+h oracle+h nr+h]

Configs (MG field): the control's band split per material (mat, collision
matched), per region from the band field's own band flux (oracle), or per
(region, group) from the narrow-resonance shape mass_l / (Sigma_l + sigma0)
with sigma0 fitted per (region, group) to the oracle split (nr). '+h' adds
the d = 4 cm tabulated hybrid with the carve-out. Band field: 'band' and
'band+h'.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def mat_split(tables, off, region_mat, lifts, mats, field_edges):
    """The per-material band split of the flux lift (as in long_ray._mg_setup)."""
    import h5py
    import band_field as bfm
    with h5py.File(lifts) as lf:
        fine = lf['fine_edges'][()]
        hphi = lf['h_phi'][()].reshape(-1, fine.size - 1)
        mids = lf['material_ids'][()]
        rows = lf['region_rows'][()] if 'region_rows' in lf else None
    if rows is None:
        id2row = {int(m): j for j, m in enumerate(mids)}
        rows = np.array([id2row.get(int(mats.get(int(mi), -1)), 0) if mi >= 0 else 0 for mi in region_mat])
    dE = np.diff(fine)
    gof = bfm.group_of_fine(fine, field_edges)
    R, G, NL = len(region_mat), len(field_edges) - 1, int(off[-1])
    split = np.zeros((R, G, NL))
    for r in range(R):
        if region_mat[r] < 0:
            continue
        hb = hphi[rows[r]] * dE
        for g in range(G):
            lane = tables.A[g].T @ np.where(gof == g, hb, 0.0)
            split[r, g, off[g]:off[g] + lane.size] = lane[:off[g + 1] - off[g]]
    return split


def nr_split(lr, ctx, oracle, base, n_grid=46):
    """Per (region, group) narrow-resonance reweighting of the per-material
    split base: beta_rl ~ base_rl (Sigma_l + c_mg) / (Sigma_l + s0_rg), with
    c per (material, group) and s0 per (region, group) fitted to the oracle
    split by least squares on a log grid. Returns the split and s0 [R, G]."""
    R, G, NL = oracle.shape
    info = ctx['info']
    Dsig = lr.tables.Dsig
    grid = np.concatenate([[0.0], np.logspace(-4, 5, n_grid - 1)])
    out = base.copy()
    s0 = np.full((R, G), np.nan)
    for g in range(G):
        lo, hi = lr.off[g], lr.off[g + 1]
        for mi in ctx['mats']:
            if (mi, g) not in info:
                continue
            sig = np.asarray(Dsig[(mi, g)], float)
            n = min(hi - lo, sig.size)
            rs = np.flatnonzero(lr.region_mat == mi)
            if rs.size == 0:
                continue
            O = oracle[rs, g, lo:lo + n]                  # [nr, n]
            B = base[rs, g, lo:lo + n]
            tot = O.sum(1, keepdims=True)
            best = None
            for c in grid:
                fam = B[:, None, :] * ((sig[:n] + c)[None, None, :] / (sig[:n][None, None, :] + grid[None, :, None]))
                fam = fam / np.maximum(fam.sum(2, keepdims=True), 1e-300) * tot[:, None, :]
                err = ((fam - O[:, None, :]) ** 2).sum(2)            # [nr, S]
                j = err.argmin(1)
                e = err[np.arange(rs.size), j].sum()
                if best is None or e < best[0]:
                    best = (e, c, j, fam[np.arange(rs.size), j])
            out[rs, g, lo:lo + n] = best[3]
            s0[rs, g] = grid[best[2]]
    return out, s0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('work')
    ap.add_argument('out')
    ap.add_argument('--field', default='mg', choices=['band', 'mg'])
    ap.add_argument('--R', type=int, default=24)
    ap.add_argument('--configs', nargs='+', default=None)
    ap.add_argument('--mg-lifts', default='/home/claude/vwork/e2e/noinel/pincell_exact_volumes/mg_relift/rmc_lifts.h5')
    ap.add_argument('--pair', action='store_true')
    ap.add_argument('--n-sites', type=int, default=8)
    ap.add_argument('--n-rays', type=int, default=500)
    args = ap.parse_args()
    import h5py
    import openmc.lib.rmc as rmc
    import band_field as bfm, fine_lifts as fl, long_ray as lrm, pipeline, stage8
    w, files, _ = fl.fine_lift_files(args.work, [200, 200, 200, 200, 200, 4000, 800, 200])
    if args.field == 'mg':
        files['lifts'] = args.mg_lifts
    base = dict(files)
    if args.field == 'band':
        files = bfm.band_files(files, 128, 16)
    with h5py.File(files['field']) as f:
        k_field = float(f.attrs['k_mg'])
    configs = args.configs or (['mat', 'oracle', 'nr', 'mat+h', 'nr+h'] if args.field == 'mg' else ['band', 'band+h'])
    res = dict(field=args.field, R=args.R, configs={})
    with pipeline.ce_session(w.model, w.mesh, files['work'] / f'field_lab_{args.field}'):
        rmc.field_load(files['field'], files['lifts'], files['volumes'])
        be = stage8.Stage8Backend(files, w.mesh, stage8.VARIANTS['band_lr'], 20000, 0, 0, 1, (3, 3))
        ctx = bfm.setup(rmc, files, 128, 16)
        edges = np.array(rmc.field_groups())
        G = len(edges) - 1
        ebins = np.logspace(-5, np.log10(2.0e7), 61)
        for c in configs:
            hy = None
            if '+h' in c:
                # '+h' (d = 4), '+h8' (d = 8), '+h8t48' (d = 8, 48 x 48 x 96 table), '+h8tr' (traced)
                spec = c.split('+h', 1)[1]
                dd = float(spec.split('t')[0]) if spec and spec[0].isdigit() else 4.0
                tab = (32, 32, 64)
                if 't48' in spec:
                    tab = (48, 48, 96)
                if 'tr' in spec:
                    tab = None
                hy = dict(d=dd, t1=True, Nz=1000, M=64, skip=(0, 1.0, 1.0e4), table=tab)
            mg = dict(mgxs=files['mgxs'], prior_rays=500, match=True) if args.field == 'mg' else None
            lr = lrm.LongRayResidual(rmc, be.rep, files, base, ctx, 128, 16, mg=mg, hybrid=hy)
            lr.control_amp = 'b'
            lr.pair = args.pair
            lr.n_rays = args.n_rays
            lr.n_sites = args.n_sites
            kind = c.split('+')[0]
            extra = {}
            if args.field == 'mg' and (kind in ('oracle', 'nr', 'matavg') or kind.startswith('sweep')):
                P = np.asarray(lr.Phi_F, float)                  # band field's band flux [R, NL]
                orc = np.zeros_like(lr.mg_split)
                for g in range(G):
                    lo, hi = lr.off[g], lr.off[g + 1]
                    tot = P[:, lo:hi].sum(1, keepdims=True)
                    orc[:, g, lo:hi] = np.where(tot > 0, P[:, lo:hi] / np.where(tot > 0, tot, 1.0), 0.0)
                if kind == 'matavg':
                    for mi in ctx['mats']:
                        rs = lr.region_mat == mi
                        if rs.any():
                            vw = lr.V[rs] / lr.V[rs].sum()
                            orc[rs] = np.tensordot(vw, orc[rs], axes=1)[None]
                if kind == 'nr':
                    t0 = time.time()
                    base_split = mat_split(lr.tables, lr.off, lr.region_mat, args.mg_lifts, ctx['mats'], edges)
                    orc, s0 = nr_split(lr, ctx, orc, base_split)
                    extra['nr_fit_time'] = time.time() - t0
                    fuel = lr.region_mat == 0
                    extra['sigma0_fuel_median_by_group'] = [float(np.nanmedian(s0[fuel, g])) for g in range(G)]
                    extra['sigma0_fuel_spread_by_group'] = [
                        [float(np.nanpercentile(s0[fuel, g], 10)), float(np.nanpercentile(s0[fuel, g], 90))]
                        for g in range(G)]
                if kind.startswith('sweep'):
                    orc = np.load('/home/claude/vwork/lab/relift/splits.npz')[kind].astype(float)
                lr.set_mg_split(orc, files, match=True)
                extra['match'] = np.round(lr.mg_match, 4).tolist()
            W, comp, w2, T, NB = [], [], [], [], []
            for rep in range(args.R):
                t0 = time.time()
                parts = lr.generation((1.0, 1.0), (1.0, 1.0), k_field, seed=71000 + 101 * rep)
                T.append(time.time() - t0)
                p = parts['s']
                W.append(float(np.abs(p['w']).sum()))
                w2.append(float((p['w'] ** 2).sum()))
                st = lr.info['rays']
                comp.append([st['s_T1_abs'], st['s_T2_abs'], lr.info.get('s_T3_abs', 0.0),
                             lr.info.get('s_T4_abs', 0.0), lr.info.get('s_hyb_abs', 0.0)])
                reg = rmc.field_locate(p['r'])
                eb = np.clip(np.searchsorted(ebins, p['E']) - 1, 0, ebins.size - 2)
                ok = reg >= 0
                key = reg[ok] * (ebins.size - 1) + eb[ok]
                NB.append(np.bincount(key, weights=p['w'][ok], minlength=len(lr.V) * (ebins.size - 1)))
                print(c, rep, 'W_s %.3f  T1 %.3f T2 %.3f T3 %.3f T4 %.3f add %.3f  t %.1f' %
                      ((W[-1],) + tuple(comp[-1]) + (T[-1],)), flush=True)
            NB = np.array(NB)
            # binned L1 of the mean, at subsets of n generations, extrapolated in 1/sqrt(n)
            rng = np.random.default_rng(3)
            ns, l1 = [], []
            for n in (args.R // 4, args.R // 2, args.R):
                v = []
                for _ in range(8 if n < args.R else 1):
                    idx = rng.choice(args.R, n, replace=False)
                    v.append(np.abs(NB[idx].mean(0)).sum())
                ns.append(n)
                l1.append(float(np.mean(v)))
            A = np.c_[np.ones(3), 1.0 / np.sqrt(ns)]
            coef = np.linalg.lstsq(A, np.array(l1), rcond=None)[0]
            comp = np.array(comp)
            res['configs'][c] = dict(
                W_s=float(np.mean(W)), W_sd=float(np.std(W)), w2_s=float(np.mean(w2)),
                T1=float(comp[:, 0].mean()), T2=float(comp[:, 1].mean()), T3=float(comp[:, 2].mean()),
                T4=float(comp[:, 3].mean()), addback=float(comp[:, 4].mean()),
                net_total=float(NB.sum(1).mean()), net_total_sd=float(NB.sum(1).std(ddof=1)),
                l1_n=ns, l1=l1, r_norm_binned=float(coef[0]), t=float(np.mean(T[1:])),
                cost=dict(lr.cost), **extra)
            print(json.dumps({k: v for k, v in res['configs'][c].items() if k != 'match'}), flush=True)
            open(args.out, 'w').write(json.dumps(res, indent=1, default=float))
    print('done')


if __name__ == '__main__':
    main()
