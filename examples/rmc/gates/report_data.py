"""Data for the method report (one session, a = b = 1, k = k_field):

1. field: the band field's control flux Phi [R, lanes], the multigroup flux
   per region, lifts, region geometry, band membership on the union grids,
   field masses M_s, M_f;
2. injections: one generation of the residual of each estimator (forward,
   backward full range and carve-out, hybrid at several depths and
   direction counts), with the term of every particle, for spatial and
   energy plots and weight distributions;
3. fixed-state diagnostic: at the same outgoing states z, two independent
   evaluations of the common-state estimates (backward, carve-out backward,
   hybrid add-back at M = 16 and 64), splitting the second moment of the
   injected weights into the variation of r(z) under the outgoing proposal
   and the noise of evaluating r at fixed z, by stratum;
4. multigroup mode: the running multigroup flux, the running constants X, L
   and the sweep eigenvalue over 40 generations of long rays.

    python gates/report_data.py WORK OUTDIR
"""
import json
import sys
import time
from pathlib import Path

import numpy as np


def strata(region_mat, fuel, reg, E):
    mat = region_mat[np.maximum(reg, 0)]
    dec = np.clip(np.floor(np.log10(np.maximum(E, 1e-5))).astype(int), -2, 6)
    # fuel = 0..8, moderator = 9..17 by decade -2 .. 6
    return np.where(mat == fuel, 0, 9) + (dec + 2)


def main():
    work, outdir = sys.argv[1], Path(sys.argv[2])
    outdir.mkdir(parents=True, exist_ok=True)
    import h5py
    import band_field as bfm
    import fine_lifts as fl
    import long_ray as lrm
    import pipeline
    import problems
    import stage8
    import openmc.lib.rmc as rmc
    w, files, _ = fl.fine_lift_files(work, [200, 200, 200, 200, 200, 4000, 800, 200])
    base = dict(files)
    mgfiles = dict(files)
    files = bfm.band_files(files, 128, 16)
    with h5py.File(files['field']) as f:
        k_field = float(f.attrs['k_mg'])
    log = {}
    with pipeline.ce_session(w.model, w.mesh, files['work'] / 'report_data'):
        rmc.field_load(files['field'], files['lifts'], files['volumes'])
        be = stage8.Stage8Backend(files, w.mesh, stage8.VARIANTS['band_lr'], 20000, 0, 0, 1, (3, 3))
        ctx = bfm.setup(rmc, files, 128, 16)
        fuel = [i for i, mid in ctx['mats'].items() if int(mid) == problems.MAT_FUEL][0]
        rm = ctx['region_mat']
        log['M_s'], log['M_f'] = float(rmc.field_mass('s')), float(rmc.field_mass('f'))
        log['k_field'] = k_field
        print('masses', log['M_s'], log['M_f'], flush=True)

        # 1. field data ---------------------------------------------------------
        lr = lrm.LongRayResidual(rmc, be.rep, files, base, ctx, 128, 16)
        lr.control_amp = 'b'
        g = np.linspace(-0.63, 0.63, 361)
        X, Y = np.meshgrid(g, g)
        pts = np.column_stack([X.ravel(), Y.ravel(), np.zeros(X.size)])
        regmap = rmc.field_locate(pts).reshape(X.shape)
        with h5py.File(files['field']) as f:
            phi_mg = f['regions/phi'][()].reshape(len(lr.V), -1)
            Qs = f['regions/Q_s'][()].reshape(len(lr.V), -1)
            Qf = f['regions/Q_f'][()].reshape(len(lr.V), -1)
            gedges = f['group_edges'][()]
        with h5py.File(files['lifts']) as lf:
            fine = lf['fine_edges'][()]
            hphi = lf['h_phi'][()].reshape(-1, fine.size - 1)
            hs = lf['h_s'][()].reshape(-1, fine.size - 1)
            rows = lf['region_rows'][()]
        # band membership on the union grid of each group (fuel, moderator)
        bandinfo = {}
        for (mi, gg), v in ctx['info'].items():
            bandinfo[f'm{mi}_g{gg}_grid'] = np.asarray(ctx['grids'][gg])
            bandinfo[f'm{mi}_g{gg}_band'] = np.asarray(v['band'])
            bandinfo[f'm{mi}_g{gg}_mass'] = np.asarray(v['mass'])
        # the fuel's CE total cross section on the union grid of group 5
        # CE cross sections of both materials on a fine log grid
        Egrid = np.geomspace(1e-3, 2e7, 60000)
        xsd = {}
        for mi in ctx['mats']:
            try:
                t_, el_, nf_ = rmc.xs(mi, Egrid)
            except Exception:
                t_, el_, nf_ = rmc.xs(ctx['mats'][mi], Egrid)
            xsd[f'xs_t_m{mi}'], xsd[f'xs_el_m{mi}'], xsd[f'xs_nf_m{mi}'] = t_, el_, nf_
        bandinfo.update(xsd)
        bandinfo['xs_E'] = Egrid
        if not (outdir / 'field.npz').exists():
          np.savez_compressed(outdir / 'field.npz', Phi=lr.Phi_F, off=lr.off, V=lr.V, region_mat=rm,
                            fuel=fuel, regmap=regmap, grid=g, phi_mg=phi_mg, Qs=Qs, Qf=Qf,
                            gedges=gedges, fine=fine, hphi=hphi, hs=hs, rows=rows,
                            F_s=lr.F['s'], F_f=lr.F['f'], sub=lr.sub, lift_s=lift_s_of(lr),
                            **bandinfo)
        print('field saved', flush=True)

        # 2. injections ---------------------------------------------------------
        configs = {
            'forward': {},
            'backward': dict(backward=dict(Nz=1000, M=64, J=128, rr_tau=2.0, rr_p=0.5, alpha=0.5,
                                           rays_f=500)),
            'backward_carve': dict(backward=dict(Nz=1000, M=64, J=128, rr_tau=2.0, rr_p=0.5, alpha=0.5,
                                                 rays_f=500, carve=(fuel, 1.0, 1e4))),
            'hybrid_d8_M64': dict(hybrid=dict(d=8.0, t1=True, Nz=1000, M=64)),
            'hybrid_d8_M64_carve': dict(hybrid=dict(d=8.0, t1=True, Nz=1000, M=64, skip=(fuel, 1.0, 1e4))),
            'hybrid_d4_M64': dict(hybrid=dict(d=4.0, t1=True, Nz=1000, M=64)),
            'hybrid_d16_M64': dict(hybrid=dict(d=16.0, t1=True, Nz=1000, M=64)),
            'hybrid_d8_M16': dict(hybrid=dict(d=8.0, t1=True, Nz=1000, M=16)),
            'hybrid_d8_M64_not1': dict(hybrid=dict(d=8.0, t1=False, Nz=1000, M=64)),
        }
        inj = {}
        for name, kw in configs.items():
            if (outdir / f'inj_{name}_3.npz').exists():
                continue
            lr = lrm.LongRayResidual(rmc, be.rep, files, base, ctx, 128, 16, **kw)
            lr.control_amp = 'b'
            Wl, net, times = [], [], []
            for rep in range(4):
                t0 = time.time()
                parts = lr.generation((1.0, 1.0), (1.0, 1.0), k_field, seed=71000 + 101 * rep)
                times.append(time.time() - t0)
                d = {}
                for t in 'sf':
                    for key in ('r', 'E', 'w', 'org'):
                        d[f'{t}_{key}'] = parts[t][key]
                pt = lr._last_pts
                for key in ('r', 'E', 'w', 'w1', 'w2', 'tag', 'term'):
                    d[f'pts_{key}'] = pt[key]
                np.savez_compressed(outdir / f'inj_{name}_{rep}.npz', **d)
                Wl.append({t: float(np.abs(parts[t]['w']).sum()) for t in 'sf'})
            inj[name] = dict(W=Wl, time=times, info={k: v for k, v in lr.info.items()
                                                     if isinstance(v, (int, float))},
                             cost=lr.cost)
            print(name, Wl[-1], np.mean(times), flush=True)
        log['injections'] = inj

        # 3. fixed-state diagnostic ---------------------------------------------
        lr = lrm.LongRayResidual(rmc, be.rep, files, base, ctx, 128, 16)
        lr.control_amp = 'b'
        lr.generation((1.0, 1.0), (1.0, 1.0), k_field, seed=12345)   # fills caches
        phi = lr.phi_ctl()
        lam = 1.0
        C = lr._cache
        T3s = lam * C['T3s']
        T4s = lam * C['Ks'] - lr.F['s']
        T34s = T3s + np.repeat(T4s / lr.n_sub, lr.n_sub, axis=1)
        Fs = np.repeat(np.abs(lr.F['s']) / lr.n_sub, lr.n_sub, axis=1)
        prop_bw = 0.5 * np.abs(T34s) / np.abs(T34s).sum() + 0.5 * Fs / Fs.sum()
        prop_hy = Fs / Fs.sum()
        Nz = 4000
        fsd = {}
        for mode, prop, M, hyb, carve in (('backward', prop_bw, 64, None, False),
                                         ('backward_carve', prop_bw, 64, None, True),
                                         ('backward_M16', prop_bw, 16, None, False),
                                         ('addback_M64', prop_hy, 64, 8.0, False),
                                         ('addback_M16', prop_hy, 16, 8.0, False),
                                         ('addback_M64_carve', prop_hy, 64, 8.0, True)):
            rng = np.random.default_rng(555)
            pz = lr._place(prop, Nz, lr.sub, 0, rng)
            reg = rmc.field_locate(pz['r'])
            dE = pz['pEhi'] - pz['pElo']
            n_exp = Nz / prop.sum()
            cm = lr.V[reg] * dE * 4.0 * np.pi
            fac = cm / (n_exp * prop.ravel()[lr._cell_index(reg, pz['E'])])
            outs = []
            t0 = time.time()
            for sd in (1001, 2002):
                if carve:
                    rmc.set_hybrid_skip(fuel, 1.0, 1e4)
                if hyb:
                    rmc.set_hybrid(hyb, True)
                try:
                    rr = rmc.backward_residual_s(pz['r'], pz['u'], pz['E'], phi / lr.V[:, None],
                                                 M=M, J=0 if hyb else 128, a=(1.0, 1.0), b_s=1.0,
                                                 rr_tau=2.0, rr_p=0.5, seed=sd, hybrid=bool(hyb))
                finally:
                    rmc.set_hybrid(0.0, False)
                    rmc.set_hybrid_skip(-1, 0.0, 0.0)
                outs.append(rr * fac[:, None])
            tm = (time.time() - t0) / 2
            w1, w2 = outs[0][:, 0], outs[1][:, 0]
            st = strata(rm, fuel, reg, pz['E'])
            ns = 18
            between = np.bincount(st, weights=w1 * w2, minlength=ns)       # sum over z: E = sum r^2/q^2 ...
            within = np.bincount(st, weights=0.5 * (w1 - w2) ** 2, minlength=ns)
            tot = np.bincount(st, weights=0.5 * (w1 ** 2 + w2 ** 2), minlength=ns)
            absw = np.bincount(st, weights=0.5 * (np.abs(w1) + np.abs(w2)), minlength=ns)
            nz = np.bincount(st, minlength=ns)
            fsd[mode] = dict(between=between.tolist(), within=within.tolist(), total=tot.tolist(),
                             absw=absw.tolist(), nz=nz.tolist(), time=tm, Nz=Nz, M=M,
                             parts_w2=[float(((o[:, j]) ** 2).sum()) for o in outs[:1] for j in range(4)],
                             sum_between=float(between.sum()), sum_within=float(within.sum()),
                             sum_absw=float(absw.sum()))
            np.savez_compressed(outdir / f'fixed_{mode}.npz', w1=w1, w2=w2, E=pz['E'], reg=reg,
                                parts1=outs[0], parts2=outs[1])
            print(mode, 'between %.3g within %.3g  |w| %.3f  t %.1f' %
                  (between.sum(), within.sum(), absw.sum(), tm), flush=True)
        log['fixed_state'] = fsd
        (outdir / 'report_data.json').write_text(json.dumps(log, indent=1, default=float))
        rmc.field_free()

    # 4. multigroup mode ---------------------------------------------------------
    try:
        mg_mode(w, mgfiles, base, outdir)
    except Exception as e:      # the report's other data do not depend on it
        print('multigroup mode failed:', repr(e), flush=True)


def mg_mode(w, mgfiles, base, outdir):
    import h5py
    import band_field as bfm
    import long_ray as lrm
    import pipeline
    import stage8
    import openmc.lib.rmc as rmc
    with pipeline.ce_session(w.model, w.mesh, mgfiles['work'] / 'report_data_mg'):
        rmc.field_load(mgfiles['field'], mgfiles['lifts'], mgfiles['volumes'])
        be = stage8.Stage8Backend(mgfiles, w.mesh, stage8.VARIANTS['band_lr'], 20000, 0, 0, 1, (3, 3))
        ctx = bfm.setup(rmc, mgfiles, 128, 16)
        with h5py.File(mgfiles['field']) as f:
            k_mg = float(f.attrs['k_mg'])
        lr = lrm.LongRayResidual(rmc, be.rep, mgfiles, base, ctx, 128, 16,
                                 mg=dict(mgxs=mgfiles['mgxs'], prior_rays=0))
        lr.control_amp = 'b'
        hist = dict(phi=[], X=[], L=[], k_sweep=[], P=[], Lsw=[])
        for gen in range(40):
            lr.generation((1.0, 1.0), (1.0, 1.0), k_mg, seed=91000 + 37 * gen)
            hist['phi'].append(lr.mg_flux().sum(0))
            hist['X'].append(lr.XLt['X'] / lr.XLt['n'])
            hist['L'].append(lr.XLt['L'] / lr.XLt['n'])
            m = lr.mg_low()
            hist['k_sweep'].append(m['k_sweep'])
            hist['P'].append(m['P'])
            hist['Lsw'].append(m['L'])
            print('mg gen', gen, m, flush=True)
        with h5py.File(mgfiles['field']) as f:
            phi_field = f['regions/phi'][()].reshape(len(lr.V), -1)
        np.savez_compressed(outdir / 'mg_running.npz', phi=np.array(hist['phi']), X=np.array(hist['X']),
                            L=np.array(hist['L']), k_sweep=np.array(hist['k_sweep']),
                            P=np.array(hist['P']), Lsw=np.array(hist['Lsw']), phi_field=phi_field,
                            V=lr.V, region_mat=lr.region_mat, k_mg=k_mg)
        rmc.field_free()


def lift_s_of(lr):
    return lr.lift_s


if __name__ == '__main__':
    main()
