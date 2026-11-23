"""Field loss L (and production X) of a band field, precomputed once with
forward rays (rmc.field_first_flight_rates), for stage8.py --field-constants.

    RMC_BAND_VARIANT=precise python band_constants.py --work W --band 128x16 \\
        --calls 80 --rays 400000 --out constants.json
"""
import argparse, hashlib, json, math, time
from pathlib import Path
import numpy as np
import fine_lifts as fl, pipeline, band_field as bfm


def call_seed(label, i):
    h = hashlib.sha256(f'{label}/{i}'.encode()).digest()
    return int.from_bytes(h[:8], 'little') >> 1


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--work', required=True)
    ap.add_argument('--band', default='128x16')
    ap.add_argument('--calls', type=int, default=80)
    ap.add_argument('--rays', type=int, default=400_000)
    ap.add_argument('--label', default='A')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    w, files0, _ = fl.fine_lift_files(args.work, bfm.FINE)
    b, m = map(int, args.band.split('x'))
    files = bfm.band_files(files0, b, m)
    import openmc.lib.rmc as rmc
    out = dict(label=args.label, rays=args.rays)
    with pipeline.ce_session(w.model, w.mesh, Path(args.out).parent / f'session_{args.label}'):
        rmc.field_load(files['field'], files['lifts'], files['volumes'])
        t0 = time.perf_counter()
        v = []
        for i in range(args.calls):
            X, L, _, _ = rmc.field_first_flight_rates(args.rays, 1, seed=call_seed(args.label, i))
            v.append(np.concatenate([np.atleast_1d(X), np.atleast_1d(L)]))
        v = np.array(v)
        n = v.shape[1] // 2
        out['X'], out['L'] = v[:, :n].mean(0).tolist(), v[:, n:].mean(0).tolist()
        out['X_se'] = (v[:, :n].std(0, ddof=1) / math.sqrt(len(v))).tolist()
        out['L_se'] = (v[:, n:].std(0, ddof=1) / math.sqrt(len(v))).tolist()
        out['time'] = time.perf_counter() - t0
        print(json.dumps({k: out[k] for k in ('X', 'L', 'X_se', 'L_se', 'time')}), flush=True)
    Path(args.out).write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
