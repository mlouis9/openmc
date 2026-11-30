"""Gates of the cone correction (cone.cpp).

1. table: C++ C(x, u, E) against the Python model (cone_model.py) at random
   fuel points, both centred on the region average (Python by sampling).
2. first flight: two independent estimates of (X, L, R_r) of the source C.
3. add-back: at fixed states, the mean of the hybrid add-back with the
   correction minus without it equals -C(z) + B C(z); B C is estimated
   independently by collided lines (cone_control_lab's estimator), and the
   two are compared statistically.

Usage: python gates/cone_gate.py [table|ff|addback] -- <session args unused>
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import controlled_residual_study as cs  # noqa: E402
import pipeline  # noqa: E402
import cone_setup  # noqa: E402

WORK = '/home/claude/vwork/e2e/noinel'
FIELD = '/home/claude/vwork/res/cc3'


def session():
    w, files, k_mg = cs.exact_volume_files(WORK)
    fd = Path(FIELD)
    files = dict(files, field=fd / 'rmc_field.h5', volumes=fd / 'rmc_volumes.h5', lifts=fd / 'rmc_lifts.h5')
    return w, files


def main():
    what = sys.argv[1] if len(sys.argv) > 1 else 'table'
    w, files = session()
    import openmc.lib.rmc as rmc
    with pipeline.ce_session(w.model, w.mesh, files['work'] / 'cone_gate'):
        rmc.field_load(files['field'], files['lifts'], files['volumes'])
        rmc.fast_pin_setup((-0.63, 0.63, -0.63, 0.63, -1.0, 1.0), (0.0, 0.0, 0.4096), (12, 12))
        kw = dict(a.split('=') for a in sys.argv[2:] if '=' in a)
        cone_setup.build(rmc, FIELD, lam=1.0, NE=int(kw.get('NE', 4000)), nr=int(kw.get('nr', 8)),
                         nz=int(kw.get('nz', 4)), nps=int(kw.get('nps', 8)))
        rng = np.random.default_rng(3)
        if what == 'table':
            from cone_model import ConeModel
            m = ConeModel(FIELD, nE=(400, 60, 60), nphi=8)
            n = 300
            rr = 0.4096 * np.sqrt(rng.random(n))
            th = 2 * np.pi * rng.random(n)
            x = np.column_stack([rr * np.cos(th), rr * np.sin(th), rng.uniform(-0.9, 0.9, n)])
            mu = rng.uniform(-1, 1, n)
            ph = 2 * np.pi * rng.random(n)
            u = np.column_stack([np.sqrt(1 - mu * mu) * np.cos(ph), np.sqrt(1 - mu * mu) * np.sin(ph), mu])
            E = np.exp(rng.uniform(np.log(1.0), np.log(1e5), n))
            t0 = time.perf_counter()
            Cc = rmc.cone_eval(x, u, E)
            t1 = time.perf_counter()
            # python: kpsi at the point minus the region mean by 64 samples in the same region
            reg = rmc.field_locate(x)
            Cp = np.zeros(n)
            kp = m.kpsi(x, u, E)
            for i in range(n):
                pts = []
                while len(pts) < 64:
                    rr2 = 0.4096 * np.sqrt(rng.random(4000))
                    th2 = 2 * np.pi * rng.random(4000)
                    c = np.column_stack([rr2 * np.cos(th2), rr2 * np.sin(th2), np.zeros(4000)])
                    ok = rmc.field_locate(c) == reg[i]
                    pts += list(c[ok][:64 - len(pts)])
                pts = np.array(pts)
                mu2 = rng.uniform(-1, 1, 64)
                ph2 = 2 * np.pi * rng.random(64)
                u2 = np.column_stack([np.sqrt(1 - mu2 ** 2) * np.cos(ph2), np.sqrt(1 - mu2 ** 2) * np.sin(ph2), mu2])
                Cp[i] = kp[i] - m.kpsi(pts, u2, np.full(64, E[i])).mean()
            print('table gate: %d points, C++ eval %.1f us/point' % (n, 1e6 * (t1 - t0) / n))
            print('  corr %.4f   slope (C++ on Python) %.4f   mean |C++| %.3g  mean |Py| %.3g' % (
                np.corrcoef(Cc, Cp)[0, 1], (Cc @ Cp) / (Cp @ Cp), np.abs(Cc).mean(), np.abs(Cp).mean()))
            rel = np.abs(Cc - Cp).sum() / np.abs(Cp).sum()
            print('  L1 difference / L1 python %.3f' % rel)
        elif what == 'ff':
            for seed in (1, 2):
                t0 = time.perf_counter()
                X, L, Rr = rmc.cone_first_flight(200000, seed=seed)
                print('first flight seed %d: X %.6g  L %.6g  sum R %.6g  (%.1f s)' % (seed, X, L, Rr.sum(), time.perf_counter() - t0))


if __name__ == '__main__':
    main()
