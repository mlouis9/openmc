"""A control-consistent field from the RESOLVE low order.

The residual's deterministic terms are T3 + T4 = lam K phi~ / 4 pi - b Q^F
for a fixed control phi~ (band-integrated region fluxes, flat in each band
in energy) and the frozen field Q^F, both tabulated on the data term's
sub-bins (the fine lift bins split n_sub = 4 ways). With a fixed control,
the field can be chosen as the control's own CE collision on the sub-bins,

    Q^F_s = (K_low + Delta K)_{el+ne} phi~,  Q^F_f = (K_low + Delta K)_fp phi~ / k,

so that T3 + T4 = (lam - b) K phi~ vanishes at matched amplitudes, and its
within-fine-bin shape (most of |T3|) with it. The control is the RESOLVE
lane flux of the RESOLVE field (a lane sweep of its emission at unit
amplitudes), decoded onto the bands; it is stored and used unchanged in the
run (stage8 --fixed-control). The field's lifts are written on the sub-bin
grid (one row per region).

    python resolve_cc.py --work W --resolve DIR --out OUT [--rays 4000]
"""
import argparse
import json
import pickle
import shutil
import time
from pathlib import Path

import h5py
import numpy as np

import band_field as bfm
import data_term as dtm
import resolve_lo as rlo

from mg import FINE  # fine lift bins per group (RMC_GROUPS)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--work', required=True)
    ap.add_argument('--resolve', required=True, help='RESOLVE build directory (resolve_build.py)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--rays', type=int, default=4000)
    ap.add_argument('--data-term', default='4_2_8')
    ap.add_argument('--p2', action='store_true',
                    help='with --p1: also the traceless second moment and its emission (q2 in q1_sub.npz)')
    ap.add_argument('--p1', action='store_true',
                    help='also write the control\'s current (control_J.npy, [3, R, bands]) and the '
                         'field\'s first-moment elastic emission of it (q1_sub.npz, [3, R, sub-bins], '
                         'region-integrated), both at the field\'s scale')
    ap.add_argument('--flux', default=None, metavar='NPZ',
                    help='take the control (and with --p1 its current) from a solution of snapfield/march.py, condensed onto the '
                         'bands, in place of the RESOLVE sweep; --flux-field names the field directory it was made with')
    ap.add_argument('--flux-field', default=None)
    ap.add_argument('--flux-xs', default=None, metavar='DIR',
                    help='neutron data directory: also take the scattering emission (and with --p1 its first moment) from the '
                         'solution, exact in energy, instead of the bands\' collision')
    ap.add_argument('--flux-isotropic', action='store_true', help='with --flux-xs: the isotropic part too, not only the moments')
    args = ap.parse_args()
    import openmc.lib.rmc as rmc
    import fine_lifts as fl
    import pipeline
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rd = Path(args.resolve)
    w, base, _ = fl.fine_lift_files(args.work, FINE)
    files = dict(base, field=rd / 'rmc_field.h5', lifts=rd / 'rmc_lifts.h5', volumes=rd / 'rmc_volumes.h5')
    bwork = bfm.band_work(base, 128, 16)
    D = pickle.load(open(bwork / f'data_term_{args.data_term}.pkl', 'rb'))
    dk, n_sub, sub = D['dk'], D['res']['n_sub'], np.asarray(D['sub'])
    res = {}
    with pipeline.ce_session(w.model, w.mesh, out / 'session'):
        rmc.field_load(files['field'], files['lifts'], files['volumes'])
        ctx = bfm.setup(rmc, base, 128, 16)
        T = bfm.load_tables(rmc, base, ctx, 128, 16, cache=bwork / 'tables.pkl', verbose=False)
        off = bfm.offsets(T)
        with h5py.File(files['volumes']) as f:
            V = f['V_A'][()]
        with open(rd / 'lo.pkl', 'rb') as fh:
            lo = pickle.load(fh)
        lo.load(rmc, slot=2)
        t0 = time.time()
        if args.p1:
            rmc.resolve_current_on(True, moment2=args.p2)
        ctl, _ = rlo.control(rmc, lo, files, V, off, n_rays=args.rays)
        res['t_control'] = time.time() - t0
        Jb, Q1, Q2 = None, None, None
        if args.flux:
            import sys
            sys.path.insert(0, str(Path(__file__).parent / 'snapfield'))
            import march
            old = ctl
            ctl, Jm = march.condense(args.flux, args.flux_field, T.grids, T.info, off, np.asarray(ctx['region_mat']))
            Po, Pn = (bfm.band_balance(T, c_, off, ctx['region_mat'])[0] for c_ in (old, ctl))
            d_ = ctl / Pn - old / Po
            print(f'  control from {args.flux}: L1 change against the RESOLVE control {np.abs(d_).sum() / np.abs(old / Po).sum():.3e}', flush=True)
        if args.p1:
            # the control's current, decoded onto the bands like the flux,
            # and its first-moment elastic emission into the fine bins (the
            # band field's elastic table with each outgoing bin weighted by
            # the stationary-target lab cosine; gates/p1_field_lab.py)
            J = rmc.resolve_current(8 if args.p2 else None)
            rmc.resolve_current_on(False)
            Rr = ctl.shape[0]
            Jb = np.stack([lo.band_flux(J[c].reshape(Rr, -1), off) for c in range(3)])
            if args.flux:
                Jb = Jm
            Mb = (np.stack([lo.band_flux(J[3 + c].reshape(Rr, -1), off) for c in range(5)])
                  if args.p2 else None)
            import importlib.util as _iu
            _sp = _iu.spec_from_file_location('p1lab', str(Path(__file__).parent / 'gates' / 'p1_field_lab.py'))
            _m = _iu.module_from_spec(_sp)
            _sp.loader.exec_module(_m)
            K1 = _m.k1_tables(rmc, T, T.mats, T.grids, T.info, T.fine)
            Q1 = np.zeros((3, Rr, T.nF))
            for r_ in range(Rr):
                mi_ = ctx['region_mat'][r_]
                if mi_ < 0:
                    continue
                for g_ in range(T.G):
                    Kg = K1.get((mi_, g_))
                    if Kg is None:
                        continue
                    Q1[:, r_, :] += (Kg.T @ Jb[:, r_, off[g_]:off[g_] + Kg.shape[0]].T).T
            Q2 = None
            if args.p2:
                K2 = _m.k1_tables(rmc, T, T.mats, T.grids, T.info, T.fine, order=2)
                Q2 = np.zeros((5, Rr, T.nF))
                for r_ in range(Rr):
                    mi_ = ctx['region_mat'][r_]
                    if mi_ < 0:
                        continue
                    for g_ in range(T.G):
                        Kg = K2.get((mi_, g_))
                        if Kg is None:
                            continue
                        Q2[:, r_, :] += (Kg.T @ Mb[:, r_, off[g_]:off[g_] + Kg.shape[0]].T).T
            res['t_p1'] = time.time() - t0 - res['t_control']
        rm = ctx['region_mat']
        nF = T.nF
        SM = None
        if args.flux and args.flux_xs:
            # the emission itself from the solution, exact in energy: the bands remain only as the evaluator's control, and
            # T3 + T4 is then the difference of the bands' collision and the field, not zero
            # (the moments are point functions of the field, exact on any bins: the lift bins, not the sub-bins, keep them small)
            sol, mx = march.Solution(args.flux, args.flux_field), march.library(args.flux_xs)[1]
            SM = sol.emission(mx, np.asarray(T.fine))
            if Q1 is not None:
                # the moments; in the fuel below 100 keV the evaluator's own cone table holds the directional part
                low = np.sqrt(np.maximum(T.fine[:-1], 1e-5) * T.fine[1:]) < 1e5
                import openmc.lib
                fuel = np.array([m >= 0 and any(n.startswith('U') for n in openmc.lib.materials[T.mats[m]].nuclides) for m in rm])
                SM[np.ix_(np.arange(1, 9), np.flatnonzero(fuel), np.flatnonzero(low))] = 0.0
                Q1, Q2 = SM[1:4], SM[4:9]
        c = T.collide(ctl, off, rm, which=('el', 'ne', 'fp'))
        em = dtm.emission(dk, ctl, off, rm, n_sub, nF)
        rep = lambda x: np.repeat(x / n_sub, n_sub, axis=1)
        s_sub = rep(c['el'] + c['ne']) + em['el']           # region-integrated, per sub-bin
        fp_sub = rep(c['fp']) + em['fp']
        if SM is not None and args.flux_isotropic:
            S0 = SM[0] if n_sub == 1 else sol.emission(mx, sub)[0]
            print(f'  emission of the solution: total {S0.sum():.5f} against the bands {s_sub.sum():.5f}, '
                  f'L1 difference {np.abs(S0 - s_sub).sum():.4f}', flush=True)
            s_sub = S0
        P, Ln = bfm.band_balance(T, ctl, off, rm)
        k = P / Ln
        res.update(k=k, P=P, L=Ln, s_neg=float(np.minimum(s_sub, 0).sum() / np.abs(s_sub).sum()),
                   f_neg=float(np.minimum(fp_sub, 0).sum() / np.abs(fp_sub).sum()))
        # flux on the sub-bins: flat per lethargy within each band (B maps
        # bands to fine bins by lethargy share), spread flat into sub-bins
        phi_fine = np.zeros((len(V), nF))
        for g in range(T.G):
            L = T.B[g].shape[0]
            phi_fine += (T.B[g].T @ ctl[:, off[g]:off[g] + L].T).T
        phi_sub = rep(phi_fine)
        edges = np.array(rmc.field_groups())
        rmc.field_free()
    # write: field (Q per group), lifts on the sub grid, volumes
    gof = bfm.group_of_fine(sub, edges)
    G = edges.size - 1
    dE = np.diff(sub)
    s = s_sub / V[:, None]
    qf = fp_sub / k / V[:, None]
    ph = phi_sub / V[:, None]
    Qs = np.stack([np.bincount(gof, weights=row, minlength=G) for row in s])
    Qf = np.stack([np.bincount(gof, weights=row, minlength=G) for row in qf])
    Ph = np.stack([np.bincount(gof, weights=row, minlength=G) for row in ph])

    def lift(x, X):
        x = np.maximum(x, 0.0)
        h = x / np.maximum(X[:, gof], 1e-300) / dE[None, :]
        for g in range(G):
            sel = gof == g
            mean = np.where(X[:, g] > 0, 1.0 / (edges[g + 1] - max(edges[g], sub[0])), 0.0)
            h[:, sel] = np.maximum(h[:, sel], 1e-9 * mean[:, None])
            mass = (h[:, sel] * dE[sel]).sum(axis=1)
            h[:, sel] /= np.where(mass > 0, mass, 1.0)[:, None]
        return h

    hs, hf, hp = lift(s, Qs), lift(qf, Qf), lift(ph, Ph)
    shutil.copy(files['field'], out / 'rmc_field.h5')
    with h5py.File(out / 'rmc_field.h5', 'r+') as ff:
        for key, arr in (('Q_s', Qs), ('Q_f', Qf), ('phi', Ph)):
            ds = ff['regions'][key]
            ds[...] = arr.reshape(ds.shape)
        ff.attrs['k_mg'] = float(k)
    with h5py.File(files['lifts']) as lf:
        base_ids = lf['material_ids'][()]
        rows_old = lf['region_rows'][()]
        mids = base_ids[rows_old]
    R = s.shape[0]
    with h5py.File(out / 'rmc_lifts.h5', 'w') as lf:
        lf.attrs['version'] = 1
        lf['fine_edges'] = sub
        lf['group_edges'] = edges
        lf['material_ids'] = mids.astype(np.int32)
        for key, h in (('h_s', hs), ('h_f', hf), ('h_phi', hp)):
            lf[key] = h.ravel()
        lf['region_rows'] = np.arange(R, dtype=np.int32)
    shutil.copy(files['volumes'], out / 'rmc_volumes.h5')
    with h5py.File(out / 'rmc_volumes.h5', 'r+') as vf:
        vf.attrs['scale'] = (1.0 / k) / float(np.sum(V[:, None] * Qf))
    # the control at the loaded field's scale (1/P), so that the field is
    # exactly the control's collision: T3 + T4 = (lam - b) K phi~
    np.save(out / 'control.npy', ctl / P)
    if Jb is not None:
        np.save(out / 'control_J.npy', Jb / P)
        extra_ = {} if Q2 is None else dict(q2=Q2 / P if SM is not None else np.repeat(Q2 / P / n_sub, n_sub, axis=2))
        np.savez(out / 'q1_sub.npz', q1=Q1 / P if SM is not None else np.repeat(Q1 / P / n_sub, n_sub, axis=2),
                 sub=sub if SM is None else np.asarray(T.fine), **extra_)
        if args.p2:
            np.save(out / 'control_M.npy', Mb / P)
    # the field's emission per sub-bin at unit amplitude, region-integrated
    np.savez(out / 'F_sub.npz', s=s_sub, f=fp_sub / k)
    (out / 'cc.json').write_text(json.dumps(res, indent=1))
    print(json.dumps(res), flush=True)


if __name__ == '__main__':
    main()
