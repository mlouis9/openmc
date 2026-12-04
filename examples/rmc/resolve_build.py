"""Build the RESOLVE low order (resolve_lo) for the stage8 workspace: lane
library, attenuation gate, lane-space eigenvalue solve, and the field files.

    python resolve_build.py --work W --mg-lifts L --out DIR [--bm g:b:m ...]
"""
import argparse
import json
import pickle
import time
from pathlib import Path

import h5py
import numpy as np

import band_field as bfm
import resolve_lo as rlo

from mg import FINE  # fine lift bins per group (RMC_GROUPS)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--work', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--mg-lifts', required=True)
    ap.add_argument('--bands', default='128x16')
    ap.add_argument('--bm', nargs='*', default=[], help='per group g:b:m (default b=6, m=4)')
    ap.add_argument('--b', type=int, default=6)
    ap.add_argument('--m', type=int, default=4)
    ap.add_argument('--iterations', type=int, default=40)
    ap.add_argument('--rays', type=int, default=100)
    ap.add_argument('--average', type=int, default=20)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--no-solve', action='store_true')
    args = ap.parse_args()
    import openmc.lib.rmc as rmc
    import pipeline
    import fine_lifts as fl
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    w, files, k_mg = fl.fine_lift_files(args.work, FINE)
    files = dict(files, lifts=Path(args.mg_lifts))
    nb, nl = map(int, args.bands.split('x'))
    res = dict(args=vars(args))
    with pipeline.ce_session(w.model, w.mesh, out / 'session'):
        rmc.field_load(files['field'], files['lifts'], files['volumes'])
        G = len(rmc.field_groups()) - 1
        b = {g: args.b for g in range(G)}
        m = {g: args.m for g in range(G)}
        for spec in args.bm:
            g, bb, mm = map(int, spec.split(':'))
            b[g], m[g] = bb, mm
        t0 = time.time()
        ctx = bfm.setup(rmc, files, nb, nl)
        with h5py.File(files['lifts']) as f:
            fine = f['fine_edges'][()]
        lo = rlo.ResolveLO(rmc, ctx, fine, b, m)
        res['t_library'] = time.time() - t0
        res['L'] = {int(g): int(v) for g, v in lo.L.items()}
        lo.load(rmc, slot=2)
        # attenuation gate: the field's flux lift of a fuel and a graphite
        # region, attenuated through fuel and graphite, lanes against CE and
        # against the bands (flat per lethargy in each band) and one group
        gate = {}
        ells = [0.0, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0]
        regs = {mi: int(np.flatnonzero(ctx['region_mat'] == mi)[0]) for mi in ctx['mats']}
        for g in range(G):
            e = ctx['grids'][g]
            Em = np.sqrt(e[:-1] * e[1:])
            wl = np.diff(np.log(e))
            band = ctx['info'][(0, g)]['band']
            mass = ctx['info'][(0, g)]['mass']
            for ms in ctx['mats']:
                spec = rmc.field_shape(np.full(Em.size, regs[ms]), Em, 'phi') * Em
                if spec.sum() <= 0:
                    continue
                for mp in ctx['mats']:
                    sig = rmc.xs_total(ctx['mats'][mp], Em)
                    lane = rlo.attenuation_error(lo, rmc, g, mp, ells, spec)
                    Db = np.bincount(band, weights=wl * sig, minlength=mass.size) / mass
                    sb = np.bincount(band, weights=wl * spec, minlength=mass.size) / mass
                    s1 = np.sum(wl * spec * sig) / np.sum(wl * spec)
                    bandv, onev = [], []
                    for l in ells:
                        ex = spec * np.exp(-l * sig)
                        ap_b = sb[band] * np.exp(-l * Db[band])
                        ap_1 = spec * np.exp(-l * s1)
                        nrm = np.sum(wl * spec)
                        bandv.append(float(np.sum(wl * np.abs(ex - ap_b)) / nrm))
                        onev.append(float(np.sum(wl * np.abs(ex - ap_1)) / nrm))
                    gate[f'{g}_{ms}_{mp}'] = dict(lanes=lane, bands=bandv, one_group=onev)
        res['gate'] = dict(ells=ells, err=gate)
        print(json.dumps({k: [round(x, 4) for x in v['lanes']] for k, v in gate.items() if k.startswith(('5_', '6_'))}), flush=True)
        if not args.no_solve:
            with h5py.File(files['volumes']) as f:
                V = f['V_A'][()]
            class _T:
                pass
            t = _T()
            t.fine = lo.fine
            e0 = bfm.initial_emission(rmc, files, t, ctx['region_mat'])
            e0 *= 1.0 / np.sum(V[:, None] * e0)
            t1 = time.time()
            Phi, hist = rlo.low_order(rmc, lo, V, e0, k_mg, args.iterations, args.rays, args.average,
                                      seed=args.seed)
            res['t_solve'] = time.time() - t1
            P, Ln = rlo.balance(lo, Phi)
            k = P / Ln
            new, neg = rlo.write_field(files, out, lo, Phi, k, V)
            np.save(out / 'Phi.npy', Phi)
            res.update(k=k, P=P, L=Ln, k_mg=k_mg, hist=hist, negative=neg,
                       files={kk: str(v) for kk, v in new.items()})
            print(f'RESOLVE field: k {k:.5f} (MG field {k_mg:.5f}), negative emission {neg}', flush=True)
        lo.U = None
        with open(out / 'lo.pkl', 'wb') as fh:
            pickle.dump(lo, fh)
        rmc.field_free()
    (out / 'build.json').write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
