"""Offline benchmark of the two-collision group kernel on a dumped generation
(stage8 RMC_X2_DUMP): time, timer breakdown, and the sums for comparison.

    python gates/x2_bench.py WORK DUMP.npz OUT.npz [--reps 1]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('work')
    ap.add_argument('dump')
    ap.add_argument('out')
    ap.add_argument('--mg-lifts', default='/home/claude/vwork/lab/relift/lifts_sweep10.h5')
    ap.add_argument('--sub', type=int, default=0, help='use only the first SUB candidates')
    ap.add_argument('--fast-pin', type=float, nargs=10, default=None,
                    help='x0 x1 y0 y1 z0 z1 cx cy R n: the fast single-pin tracer (as stage8)')
    args = ap.parse_args()
    import ctypes
    import openmc.lib.rmc as rmc
    import fine_lifts as fl, pipeline
    w, files, _ = fl.fine_lift_files(args.work, [200, 200, 200, 200, 200, 4000, 800, 200])
    files['lifts'] = args.mg_lifts
    d = dict(np.load(args.dump))
    n = len(d['E2']) if args.sub <= 0 else min(args.sub, len(d['E2']))
    coff = d['coff'][:n + 1]
    cmem = d['cmem'][:coff[-1]]
    with pipeline.ce_session(w.model, w.mesh, Path(files['work']) / 'x2_bench'):
        rmc.field_load(files['field'], files['lifts'], files['volumes'])
        if args.fast_pin:
            fp_ = args.fast_pin
            rmc.fast_pin_setup(fp_[:6], fp_[6:9], (int(fp_[9]), int(fp_[9])))
        if len(d['yl']):
            rmc.two_collision_set_labels(d['yl'][:n])
        tt = np.zeros(4)
        st = np.zeros(8, dtype=np.int64)
        rmc._dll.openmc_rmc_two_collision_times(tt.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), 1)
        rmc._dll.openmc_rmc_two_collision_stats(st.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)), 1)
        t0 = time.perf_counter()
        num, den = rmc.two_collision_sums_g(d['y'][:n], d['E2'][:n], d['u2'][:n], d['nuc1'][:n], d['nuc2'][:n],
                                            d['regc'][:n], coff, cmem,
                                            dict(r=d['rr'], u=d['ru'], E=d['rE'], w=d['rw']),
                                            float(d['s_max']), float(d['d_max']), float(d['E_min']))
        t = time.perf_counter() - t0
        rmc._dll.openmc_rmc_two_collision_times(tt.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), 1)
        rmc._dll.openmc_rmc_two_collision_stats(st.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)), 1)
        rmc.two_collision_set_labels(None)
    w_ = d['w'][:n]
    ok = den > 0
    after = np.where(ok, np.abs(w_) * num / np.where(ok, den, 1), w_)
    print(f'candidates {n}, pairs {coff[-1]}, time {t:.3f} s, timers {np.round(tt, 3)}, stats {st}')
    print(f'W before {np.abs(w_).sum():.4f} after {np.abs(after).sum():.4f}')
    np.savez(args.out, num=num, den=den, t=t, tt=tt, st=st)


if __name__ == '__main__':
    main()
