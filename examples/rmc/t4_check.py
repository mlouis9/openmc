"""T4 check for the multigroup field: does the T4 builder reproduce the
multigroup update of the averaged flux?

With the running multigroup flux phi_bar of the residual's rays (prior sweep
of n rays) and the multigroup field Q^F, compare per region and group:
  D_MG  = C_MG phi_bar - Q^F        (the multigroup update: nu-scatter matrix
                                      and chi nu-fission / k of the MGXS)
  T4    = K_band phi~ - Q^F          (the long-ray builder: band tables applied
                                      to phi_bar split into bands by the flux lift)
  T3    = (K - K_band) phi~          (data term)
and the L1 norms of each, of T3 + T4, and of D_MG, against the number of rays
in the average. Also the field's own random-ray flux through C_MG (the
construction check).

    python t4_check.py WORK OUT.json [--rays 250 500 1000 2000 4000]
"""
import argparse, json
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('work'); ap.add_argument('out')
    ap.add_argument('--rays', type=int, nargs='+', default=[250, 500, 1000, 2000, 4000])
    args = ap.parse_args()
    import h5py, openmc, band_field as bfm, fine_lifts as fl, long_ray as lrm, pipeline, stage8
    import data_term as dtm
    w, files, _ = fl.fine_lift_files(args.work, [200, 200, 200, 200, 200, 4000, 800, 200])
    base = dict(files)
    import field as fieldmod
    FD = fieldmod.FieldFile.load(files['field'])
    k_field = FD.k_mg
    Qs, Qf, phiRR = FD.Q_s, FD.Q_f, FD.phi
    import openmc.lib.rmc as rmc
    res = dict(k_field=k_field)
    with pipeline.ce_session(w.model, w.mesh, files['work'] / 't4_check'):
        rmc.field_load(files['field'], files['lifts'], files['volumes'])
        be = stage8.Stage8Backend(files, w.mesh, stage8.VARIANTS['band_lr'], 20000, 0, 0, 1, (3, 3))
        ctx = bfm.setup(rmc, files, 128, 16)
        lr = lrm.LongRayResidual(rmc, be.rep, files, base, ctx, 128, 16,
                                 mg=dict(mgxs=files['mgxs'], prior_rays=0))
        R, G = len(lr.V), lr.mg_st.shape[1]
        
        # MG transfer exactly as the field was built (field file, ascending groups)
        mid2row = {int(x): j for j, x in enumerate(FD.mat_ids)}
        rrow = np.array([mid2row.get(int(x), -1) for x in FD.material_id])
        Ssc, nsf, chi = FD.sigma_s, FD.nu_sigma_f, FD.chi
        orient = {'v': 0}

        def CMG(phi, k):
            """multigroup update: per region, scattering and fission emission [R, G]"""
            s = np.zeros((R, G)); f = np.zeros((R, G))
            for r in range(R):
                j = rrow[r]
                if j < 0:
                    continue
                s[r] = phi[r] @ Ssc[j] if orient['v'] == 0 else Ssc[j] @ phi[r]
                f[r] = chi[j] * (nsf[j] @ phi[r]) / k
            return s, f
        # construction check: the field's own random-ray flux
        best = None
        for o in (0, 1):
            orient['v'] = o
            for scale_name, ph in (('phiRR', phiRR), ('phiRR*V', phiRR * lr.V[:, None])):
                s, f = CMG(ph, k_field)
                d = dict(s_rel=float(np.abs(s - Qs).sum() / np.abs(Qs).sum()),
                         f_rel=float(np.abs(f - Qf).sum() / np.abs(Qf).sum()))
                res[f'construct_{scale_name}_o{o}'] = d
                if best is None or d['s_rel'] < best[0]:
                    best = (d['s_rel'], o, scale_name)
        orient['v'] = best[1]
        res['construct_best'] = best
        print('construction', res, flush=True)
        # field emission per fine bin as the builder uses it
        Fs, Ff = lr.F['s'], lr.F['f']
        res['F_total'] = dict(s=float(np.abs(Fs).sum()), f=float(np.abs(Ff).sum()))
        rows = []
        n_done = 0
        for n in args.rays:
            add = n - n_done
            rmc.long_ray_residual(add, 1, 0, lr.e_edges, lr.e_cdf, phi_cv=None, a=(1.0, 1.0), k=1.0,
                                  tau_dead=lr.tau_dead, active=lr.active, seed=4242 + n)
            mm = rmc.long_ray_get_mg()
            lr.mg_I += mm['I']; lr.mg_len += mm['len']
            n_done = n
            phib = lr.mg_flux().sum(0)                     # [R, G] region-integrated, a = (1, 1)
            pc = lr.mg_control()
            em = dtm.emission(lr.dk, pc, lr.off, lr.region_mat, lr.n_sub, lr.nF)
            c = lr.tables.collide(pc, lr.off, lr.region_mat, which=('el', 'ne', 'fp'))
            T3s, T3f = em['el'], em['fp'] / k_field
            T4s, T4f = c['el'] + c['ne'] - Fs, c['fp'] / k_field - Ff
            T34s = T3s + np.repeat(T4s / lr.n_sub, lr.n_sub, axis=1)
            T34f = T3f + np.repeat(T4f / lr.n_sub, lr.n_sub, axis=1)
            # multigroup update of the same flux, per region-integrated units
            # (choose the scaling that reproduced the construction)
            ph = phib / lr.V[:, None] if best[2] == 'phiRR' else phib
            s, f = CMG(ph, k_field)
            # group totals of the builder's K_band phi~ for comparison with C_MG
            gof = lr.fine_group if hasattr(lr, 'fine_group') else None
            row = dict(rays=n,
                       T3=float(np.abs(T3s).sum() + np.abs(T3f).sum()),
                       T4=float(np.abs(T4s).sum() + np.abs(T4f).sum()),
                       T34_combined=float(np.abs(T34s).sum() + np.abs(T34f).sum()),
                       T4_net=float(T4s.sum() + T4f.sum()),
                       D_MG_rel_s=float(np.abs(s - Qs).sum() / np.abs(Qs).sum()),
                       D_MG_rel_f=float(np.abs(f - Qf).sum() / np.abs(Qf).sum()),
                       T4_rel=float((np.abs(T4s).sum() + np.abs(T4f).sum()) / (np.abs(Fs).sum() + np.abs(Ff).sum())))
            rows.append(row)
            print(row, flush=True)
        res['rows'] = rows
    open(args.out, 'w').write(json.dumps(res, indent=1))
    print({k: v for k, v in res.items() if k != 'rows'})


if __name__ == '__main__':
    main()
