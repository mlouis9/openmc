"""How much of T2 a tabulated angular control could remove: the control
phi~ = phi_k g_k / 4pi * A(region, group, sigma bin, direction bin), with A
the mean of psi_b / phi-bar over a pilot of long-ray sites (direction bin by
the cosine between the ray direction and the radial direction from the pin
axis, sigma bin by the band's fuel cross section). Reports, on independent
repetitions, the T2 weight sum |w2| with the flat control and with the
table (the term that books the table back is not counted).

    python angular_pilot.py WORK [PILOT] [TEST] [N_DIR] [N_SIG]
"""
import json
import sys

import h5py
import numpy as np

import band_field as bfm
import cancellation as canc
import fine_lifts as fl
import long_ray as lrm
import pipeline


def main():
    work = sys.argv[1]
    P = int(sys.argv[2]) if len(sys.argv) > 2 else 30
    T = int(sys.argv[3]) if len(sys.argv) > 3 else 10
    ND = int(sys.argv[4]) if len(sys.argv) > 4 else 8
    NS = int(sys.argv[5]) if len(sys.argv) > 5 else 6
    import openmc.lib
    import openmc.lib.rmc as rmc
    w, files0, _ = fl.fine_lift_files(work, bfm.FINE)
    files = bfm.band_files(files0, 128, 16)
    with h5py.File(files['field']) as f:
        k = float(f.attrs['k_mg'])
    d = bfm.band_work(files0, 128, 16)
    with pipeline.ce_session(w.model, w.mesh, d / 'session_angular'):
        rmc.field_load(files['field'], files['lifts'], files['volumes'])
        ctx = bfm.setup(rmc, files, 128, 16)
        rep = canc.Representation(rmc, files, w.mesh)
        lr = lrm.LongRayResidual(rmc, rep, files, files0, ctx, 128, 16)
        off = lr.off
        NL = off[-1]
        lane_g = np.zeros(NL, np.int64)
        for g in range(len(off) - 1):
            lane_g[off[g]:off[g + 1]] = g
        # band fuel cross section per lane
        fuel = next(mi for mi in lr.tables.mats if lr.tables.nf.get((mi, 0)) or
                    any(lr.tables.nf.get((mi, g)) for g in range(lr.tables.G)))
        Dl = np.zeros(NL)
        for g in range(lr.tables.G):
            info = ctx['info'][(fuel, g)]
            e = np.asarray(ctx['grids'][g])
            Em = np.sqrt(e[:-1] * e[1:])
            wu = np.diff(np.log(e))
            st = rmc.xs(lr.tables.mats[fuel], Em)[0]
            D = np.bincount(info['band'], weights=wu * st, minlength=info['mass'].size) / info['mass']
            Dl[off[g]:off[g] + D.size] = D
        lD = np.log10(np.maximum(Dl, 1e-6))
        sig_edges = {}
        for g in range(lr.tables.G):
            x = lD[off[g]:off[g + 1]]
            sig_edges[g] = np.quantile(x, np.linspace(0, 1, NS + 1)[1:-1])
        sbin = np.zeros(NL, np.int64)
        for g in range(lr.tables.G):
            sbin[off[g]:off[g + 1]] = np.searchsorted(sig_edges[g], lD[off[g]:off[g + 1]])
        R = len(lr.V)
        G = lr.tables.G

        def sites(seed):
            pts, _ = rmc.long_ray_residual(lr.n_rays, lr.K, lr.n_sites, lr.e_edges, lr.e_cdf,
                                           phi_cv=lr.Phi_F / lr.V[:, None], k=k, seed=seed)
            sel = (pts['w2'] != 0.0) & (np.abs(pts['pb'] - pts['rf']) > 0)
            fac = pts['w2'][sel] / (pts['pb'][sel] - pts['rf'][sel])
            r = pts['r'][sel]
            rad = r[:, :2] / np.maximum(np.linalg.norm(r[:, :2], axis=1)[:, None], 1e-12)
            c = np.einsum('na,na->n', pts['ui'][sel][:, :2], rad)
            db = np.clip(((c + 1) * 0.5 * ND).astype(int), 0, ND - 1)
            ln = pts['lane'][sel]
            reg = pts['region'][sel]
            cell = ((reg * G + lane_g[ln]) * NS + sbin[ln]) * ND + db
            return dict(fac=fac, pb=pts['pb'][sel], rf=pts['rf'][sel], cell=cell, w1=pts['w1'][sel],
                        w2=pts['w2'][sel], tag=pts['tag'][sel])

        ncell = R * G * NS * ND
        num, den = np.zeros(ncell), np.zeros(ncell)
        for i in range(P):
            s = sites(100 + 7919 * i)
            a = np.abs(s['fac'])
            num += np.bincount(s['cell'], weights=a * s['pb'], minlength=ncell)
            den += np.bincount(s['cell'], weights=a * s['rf'], minlength=ncell)
        A = np.where(den > 0, num / np.where(den > 0, den, 1), 1.0)
        rows = []
        for i in range(T):
            s = sites(900001 + 7919 * i)
            w2a = s['fac'] * (s['pb'] - s['rf'] * A[s['cell']])
            row = {}
            for ti, t in enumerate('sf'):
                m = s['tag'] == ti
                row[f'{t}_T2_flat'] = float(np.abs(s['w2'][m]).sum())
                row[f'{t}_T2_table'] = float(np.abs(w2a[m]).sum())
            rows.append(row)
            print(json.dumps(row), flush=True)
        res = {kk: float(np.mean([r[kk] for r in rows])) for kk in rows[0]}
        res.update(pilot=P, test=T, n_dir=ND, n_sig=NS, cells=int(ncell), filled=int((den > 0).sum()),
                   A_spread=float(np.std(A[den > 0])))
        print('RESULT', json.dumps(res), flush=True)
        open(f'/home/claude/vwork/bandruns/angular_pilot_{ND}_{NS}.json', 'w').write(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
