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
import os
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
    ap.add_argument('--nz', type=int, default=1000)
    ap.add_argument('--m', type=int, default=64)
    ap.add_argument('--lane-adapt', type=float, default=0.0)
    ap.add_argument('--site-res', type=float, default=None)
    ap.add_argument('--tag', default='')
    ap.add_argument('--inc', type=int, nargs=2, default=None, metavar=('N', 'M'),
                    help='incident-first near part with N states and M rotations')
    ap.add_argument('--reflect', action='store_true')
    ap.add_argument('--noskip', action='store_true')
    ap.add_argument('--alpha', type=float, default=0.1)
    ap.add_argument('--chord', type=float, default=-1.0)
    ap.add_argument('--hy-adapt', action='store_true')
    ap.add_argument('--hy-lifted', type=float, default=0.0)
    ap.add_argument('--hy-shape', action='store_true')
    ap.add_argument('--hy-t34', type=float, default=0.0)
    ap.add_argument('--hy-ce', action='store_true')
    ap.add_argument('--hy-allimg', action='store_true')
    ap.add_argument('--hy-mu-is', type=int, default=0)
    ap.add_argument('--hy-shadow', nargs=2, default=None, metavar=('BETA', 'NPZ'))
    ap.add_argument('--hy-fan', type=float, nargs=2, default=None, metavar=('K', 'DELTA'))
    ap.add_argument('--hy-rim', type=float, nargs=2, default=None, metavar=('GAMMA', 'DELTA'),
                    help='share GAMMA of the add-back states uniform in the fuel surface shell of depth DELTA')
    ap.add_argument('--fast-pin', action='store_true', help='exact fast tracer for the pincell (box, cylinder, 12x12 mesh)')
    ap.add_argument('--fast-check', type=int, default=0, help='compare N random paths of both tracers, then exit')
    ap.add_argument('--hy-skip', type=float, nargs=3, default=None, metavar=('MAT', 'ELO', 'EHI'))
    ap.add_argument('--bq-nz', type=int, default=0)
    ap.add_argument('--bq-Ms', type=int, nargs='+', default=[1, 2, 4, 8, 16, 32, 64, 128])
    ap.add_argument('--bq-depths', type=float, nargs='+', default=[1, 2, 4, 8, 16, 32])
    ap.add_argument('--bq-only', action='store_true')
    ap.add_argument('--site-alloc', type=float, default=0.0)
    ap.add_argument('--site-nmax', type=int, default=16)
    ap.add_argument('--not1', action='store_true')
    ap.add_argument('--resolve-field', default=None, help='RESOLVE low order directory (field, lifts, volumes, lo.pkl)')
    ap.add_argument('--resolve-rays', type=int, default=400)
    ap.add_argument('--fixed-control', default=None)
    args = ap.parse_args()
    import h5py
    import openmc.lib.rmc as rmc
    import band_field as bfm, fine_lifts as fl, long_ray as lrm, pipeline, stage8
    w, files, _ = fl.fine_lift_files(args.work, [200, 200, 200, 200, 200, 4000, 800, 200])
    if args.field == 'mg':
        files['lifts'] = args.mg_lifts
    if args.resolve_field:
        rd = Path(args.resolve_field)
        args.mg_lifts = str(rd / 'rmc_lifts.h5')
        files = dict(files, field=rd / 'rmc_field.h5', volumes=rd / 'rmc_volumes.h5', lifts=rd / 'rmc_lifts.h5')
    base = dict(files)
    if args.field == 'band':
        files = bfm.band_files(files, 128, 16)
    with h5py.File(files['field']) as f:
        k_field = float(f.attrs['k_mg'])
    configs = args.configs or (['mat', 'oracle', 'nr', 'mat+h', 'nr+h'] if args.field == 'mg' else ['band', 'band+h'])
    res = dict(field=args.field, R=args.R, configs={})
    with pipeline.ce_session(w.model, w.mesh, files['work'] / f'field_lab_{args.field}'):
        rmc.field_load(files['field'], files['lifts'], files['volumes'])
        if args.fast_pin or args.fast_check:
            rmc.fast_pin_setup((-0.63, 0.63, -0.63, 0.63, -1.0, 1.0), (0.0, 0.0, 0.4096), (12, 12))
            if args.fast_check:
                for L in (5.0, 30.0):
                    print('fast_pin_check L=%g' % L, rmc.fast_pin_check(args.fast_check, L, seed=3), flush=True)
                return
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
                hy = dict(d=dd, t1=not args.not1, Nz=args.nz, M=args.m, skip=None if args.noskip else (0, 1.0, 1.0e4), table=tab)
                if args.hy_adapt:
                    hy['adapt'] = True
                if args.hy_lifted > 0:
                    hy['lifted'] = args.hy_lifted
                if args.hy_shape:
                    hy['shape'] = True
                if args.hy_allimg:
                    hy['allimg'] = True
                if args.hy_skip is not None:
                    hy['skip'] = (int(args.hy_skip[0]), args.hy_skip[1], args.hy_skip[2])
                if args.hy_rim is not None:
                    hy['rim'] = (args.hy_rim[0], args.hy_rim[1], 0.4096, 0.0, 0.0, -1.0, 1.0)
                if args.hy_shadow is not None:
                    hy['shadow'] = (float(args.hy_shadow[0]), args.hy_shadow[1])
                if args.hy_fan is not None:
                    hy['fan'] = (int(args.hy_fan[0]), float(args.hy_fan[1]))
                if args.hy_mu_is > 0:
                    hy['mu_is'] = args.hy_mu_is
                if args.hy_ce:
                    hy['ce'] = True
                    hy['t1'] = True
                if args.hy_t34 > 0:
                    hy['t34'] = args.hy_t34
                if args.inc:
                    hy['inc'] = dict(N=args.inc[0], M=args.inc[1], reflect=args.reflect, alpha=args.alpha, chord=args.chord)
            mg = dict(mgxs=files['mgxs'], prior_rays=500, match=True) if args.field == 'mg' else None
            lr = lrm.LongRayResidual(rmc, be.rep, files, base, ctx, 128, 16, mg=mg, hybrid=hy)
            lr.control_amp = 'b'
            lr.pair = args.pair
            lr.n_rays = args.n_rays
            lr.n_sites = args.n_sites
            lr.lane_adapt = args.lane_adapt
            lr.site_res = args.site_res
            lr.site_alloc = args.site_alloc
            lr.site_nmax = args.site_nmax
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
            if kind == 'resolve':
                import pickle
                import resolve_lo as rlo
                with open(Path(args.resolve_field) / 'lo.pkl', 'rb') as fh_:
                    lo_ = pickle.load(fh_)
                lo_.load(rmc, slot=2)
                t0 = time.time()
                ctl, _ = rlo.control(rmc, lo_, files, None, lr.off, n_rays=args.resolve_rays)
                lr.fixed_control = ctl
                extra['resolve_control_time'] = time.time() - t0
                if lr.mg is not None:
                    mgc = lr.mg_control()
                    extra['control_vs_mg_L1'] = float(np.abs(ctl - mgc).sum() / np.abs(mgc).sum())
            if kind == 'fixed':
                lr.fixed_control = np.load(args.fixed_control)
            if args.bq_nz > 0:
                # common-outgoing-state quadrature of the elastic T1, T2 with this
                # config's control: weight against the number M of incident
                # directions combined at a state (M = 1 is the forward ray)
                phi_cv = lr.phi_bar() / lr.V[:, None]
                outs = []
                t0 = time.time()
                for bi in range(4):
                    outs.append(rmc.backward_quadrature_diag(args.bq_nz // 4, args.bq_Ms, args.bq_depths, phi_cv,
                                                             lr.e_edges, lr.e_cdf, a=(1.0, 1.0), seed=700 + bi))
                    print('  bq', c, bi, 'T1', np.round(outs[-1]['T1'], 3), 'T2', np.round(outs[-1]['T2'], 3), flush=True)
                bq = dict(M=list(map(int, args.bq_Ms)), depths=list(args.bq_depths), t=time.time() - t0)
                for key in ('T1', 'T2', 'T12', 'T12_net', 'rem', 'add'):
                    A_ = np.array([o[key] for o in outs])
                    bq[key] = A_.mean(0).tolist()
                    bq[key + '_se'] = (A_.std(0, ddof=1) / 2.0).tolist()
                extra['bq'] = bq
                if args.bq_only:
                    res['configs'][c] = dict(extra=extra)
                    open(args.out, 'w').write(json.dumps(res, indent=1, default=float))
                    continue
            W, comp, w2, T, NB = [], [], [], [], []
            w2o, Wo, No = {}, {}, {}
            w2me = np.zeros((3, 7, 7))   # org(1 ray, 5 near part, other) x material(+void) x energy decade bins
            for rep in range(args.R):
                t0 = time.time()
                parts = lr.generation((1.0, 1.0), (1.0, 1.0), k_field, seed=int(os.environ.get("RMC_LAB_SEED", "71000")) + 101 * rep)
                T.append(time.time() - t0)
                p = parts['s']
                pf_ = parts['f']
                w2o.setdefault(99, []).append(float((pf_['w'] ** 2).sum()))
                Wo.setdefault(99, []).append(float(np.abs(pf_['w']).sum()))
                No.setdefault(99, []).append(int(len(pf_['w'])))
                W.append(float(np.abs(p['w']).sum()))
                w2.append(float((p['w'] ** 2).sum()))
                if rep == args.R - 1 and os.environ.get('RMC_LANE_DUMP'):
                    El, Ml = rmc.long_ray_lanes()
                    np.savez(os.environ['RMC_LANE_DUMP'], E=El, M=Ml, e_edges=lr.e_edges, e_cdf=lr.e_cdf,
                             w=p['w'], org=p['org'], Eo=p['E'], r=p['r'])
                regp = rmc.field_locate(p['r'])
                mp = np.where(regp >= 0, lr.region_mat[np.maximum(regp, 0)], 2)
                ed = np.clip(np.floor((np.log10(p['E']) + 3) / 1.5).astype(int), 0, 6)
                oi = np.where(p['org'] == 1, 0, np.where(p['org'] == 5, 1, 2))
                np.add.at(w2me, (oi, np.clip(mp, 0, 6), ed), p['w'] ** 2)
                for oc in np.unique(p['org']):
                    so = p['org'] == oc
                    w2o.setdefault(int(oc), []).append(float((p['w'][so] ** 2).sum()))
                    Wo.setdefault(int(oc), []).append(float(np.abs(p['w'][so]).sum()))
                    No.setdefault(int(oc), []).append(int(so.sum()))
                st = lr.info['rays']
                comp.append([st['s_T1_abs'], st['s_T2_abs'], lr.info.get('s_T3_abs', 0.0),
                             lr.info.get('s_T4_abs', 0.0), lr.info.get('s_hyb_abs', 0.0)])
                reg = rmc.field_locate(p['r'])
                eb = np.clip(np.searchsorted(ebins, p['E']) - 1, 0, ebins.size - 2)
                ok = reg >= 0
                key = reg[ok] * (ebins.size - 1) + eb[ok]
                NB.append(np.bincount(key, weights=p['w'][ok], minlength=len(lr.V) * (ebins.size - 1)))
                if 'inc' in lr.info:
                    print('   inc', json.dumps(lr.info['inc']), 'hyb W %.4f ess %.3f' % (lr.info['s_hyb_abs'], lr.info['s_hyb_ess']), flush=True)
                print(c, rep, 'W_s %.3f  T1 %.3f T2 %.3f T3 %.3f T4 %.3f add %.3f  t %.1f  pre_t34 %.3f' %
                      ((W[-1],) + tuple(comp[-1]) + (T[-1], lr.info.get('s_hyb_abs_pre_t34', float('nan')))), flush=True)
            NB = np.array(NB)
            np.savez(args.out.replace('.json', f'_{c}_NB.npz'), NB=NB)
            # binned L1 of the mean, at subsets of n generations, extrapolated in 1/sqrt(n)
            rng = np.random.default_rng(3)
            ns, l1 = [], []
            for n in sorted(set(max(1, k) for k in (args.R // 4, args.R // 2, args.R))):
                v = []
                for _ in range(8 if n < args.R else 1):
                    idx = rng.choice(args.R, n, replace=False)
                    v.append(np.abs(NB[idx].mean(0)).sum())
                ns.append(n)
                l1.append(float(np.mean(v)))
            if len(ns) >= 2:
                A = np.c_[np.ones(len(ns)), 1.0 / np.sqrt(ns)]
                coef = np.linalg.lstsq(A, np.array(l1), rcond=None)[0]
            else:
                coef = [float('nan')]
            comp = np.array(comp)
            res['configs'][c] = dict(
                W_s=float(np.mean(W)), W_sd=float(np.std(W)), w2_s=float(np.mean(w2)),
                T1=float(comp[:, 0].mean()), T2=float(comp[:, 1].mean()), T3=float(comp[:, 2].mean()),
                T4=float(comp[:, 3].mean()), addback=float(comp[:, 4].mean()),
                net_total=float(NB.sum(1).mean()), net_total_sd=float(NB.sum(1).std(ddof=1)),
                l1_n=ns, l1=l1, r_norm_binned=float(coef[0]), t=float(np.mean(T[1:])),
                cost=dict(lr.cost),
                w2_by_org_mat_E=(w2me / args.R).tolist(),
                by_org={str(o): dict(W=float(np.mean(Wo[o])), w2=float(np.mean(w2o[o])), n=float(np.mean(No[o]))) for o in w2o},
                **extra)
            print(json.dumps({k: v for k, v in res['configs'][c].items() if k != 'match'}), flush=True)
            res['args'] = vars(args)
            open(args.out, 'w').write(json.dumps(res, indent=1, default=float))
    print('done')


if __name__ == '__main__':
    main()
