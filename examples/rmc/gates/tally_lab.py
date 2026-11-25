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
        (MG flux times the band split), whose expectation is deterministic.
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
        lr.set_mg_split(np.load(args.split)['sweep10'].astype(float), files, match=True)
        R = len(lr.V)
        fuel = np.flatnonzero(lr.region_mat == 0)
        rows = dict(MG=[], CE=[], CEB=[], CEC=[])
        T = []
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
            tl = getattr(lr, '_last_tallies', None)
            if tl is None:
                raise RuntimeError('no lane tallies in lr.info')
            reg = tl['region']
            for key, val in (('CE', tl['fce']), ('CEB', tl['fce'] - tl['fb']), ('CEC', tl['fce'] - tl['fr'])):
                rows[key].append(np.bincount(reg, weights=val, minlength=R))
            print(rep, 't %.1f' % T[-1], flush=True)
        res = dict(R=args.R, stride=args.stride, t=float(np.mean(T[1:])))
        ref = np.array(rows['CE']).mean(0)[fuel]
        for key, v in rows.items():
            v = np.array(v)[:, fuel]
            rel = v.std(0, ddof=1) / np.abs(ref)
            res[key] = dict(rel_sd_rms=float(np.sqrt(np.mean(rel ** 2))), mean_over_CE=float(v.mean() / ref.mean()))
        print(json.dumps(res, indent=1))
        open(args.out, 'w').write(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
