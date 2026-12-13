"""Gate for the lane line (patch 0099): the line integral I_LO(x, Omega, E) of the
lane adjoint source, averaged over uniform positions in a region and isotropic
directions at a fine bin j, must equal the stored emission importance u[r, j]
(both are T^T of the same source, the second by the sweep's own estimator).

    python gates/lane_line_check.py --work ... --mg-lifts ... --resolve DIR --adj u_resolve.npz

Reports the global scale c with mean(I) = c u, its spread over (region, bin)
cells, the relative within-cell spread of I (what a flat u cannot follow) and
the time per line."""
import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def setup(a):
    import openmc.lib.rmc as rmc
    lo = pickle.load(open(Path(a.resolve) / 'lo.pkl', 'rb'))
    lo.load(rmc, slot=2)
    ln = np.load(a.adj.replace('.npz', '_lanes.npz'))
    rmc.lane_line_set(2, ln['phid'], ln['off'], ln['fine'], ln['gof'], ln['P'], scale=1.0,
                      tau_rr=a.tau_rr, rr_p=0.5)
    return rmc, lo, ln


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--work', required=True)
    ap.add_argument('--mg-lifts', required=True)
    ap.add_argument('--resolve', required=True)
    ap.add_argument('--adj', required=True)
    ap.add_argument('--cells', type=int, default=60)
    ap.add_argument('--per-cell', type=int, default=400)
    ap.add_argument('--tau-rr', type=float, default=4.0)
    ap.add_argument('--out', default=None)
    ap.add_argument('--raw-rays', type=int, default=0)
    a = ap.parse_args()
    import openmc.lib.rmc as rmc
    import pipeline
    import fine_lifts as fl
    from mg import FINE
    w, files, _ = fl.fine_lift_files(a.work, FINE)
    files = dict(files, lifts=Path(a.mg_lifts))
    d = np.load(a.adj)
    u = d['u']
    fine = d['fine']
    with pipeline.ce_session(w.model, w.mesh, Path(a.adj).parent / 'lane_check_session'):
        rmc.field_load(files['field'], files['lifts'], files['volumes'])
        rmc.fast_pin_setup((-1.5, 1.5, -1.5, 1.5, -1.0, 1.0), (0.0, 0.0, 0.4096), (28, 28))
        rmc_, lo, ln = setup(a)
        if a.raw_rays > 0:
            # the sweep's own transpose of the same source, without the iteration's
            # coarse corrections: u_raw = P T^T phid / V
            import h5py
            with h5py.File(files['volumes']) as f_:
                Vv = f_['V_A'][()]
            q0 = np.zeros_like(ln['phid'])
            _, Pa, _ = rmc.resolve_sweep_tandem(a.raw_rays, q0, ln['phid'][None], seed=99, slot=2)
            ur = np.zeros_like(u)
            for mi in lo.mats:
                rs = np.flatnonzero(lo.region_mat == mi)
                for g in range(lo.G):
                    ur[rs] += Pa[0][rs, lo.off[g]:lo.off[g + 1]] @ lo.P[(mi, g)].T
            u_iter = u
            u = ur / Vv[:, None]
            print('u_raw vs u_iter, rel diff by group:', flush=True)
            gof = ln['gof']
            for g in range(lo.G):
                m_ = gof == g
                print(f'   g {g}: mean u_iter {u_iter[:, m_].mean():+.4e}  mean u_raw {u[:, m_].mean():+.4e}  '
                      f'rms diff / rms {np.sqrt(((u[:, m_] - u_iter[:, m_]) ** 2).mean() / (u_iter[:, m_] ** 2).mean()):.3f}',
                      flush=True)
        rng = np.random.default_rng(11)
        X = np.column_stack([rng.uniform(-1.5, 1.5, 3_000_000), rng.uniform(-1.5, 1.5, 3_000_000),
                             rng.uniform(-1.0, 1.0, 3_000_000)])
        reg = rmc.field_locate(X)
        cnt = np.bincount(reg[reg >= 0], minlength=u.shape[0])
        ok_r = np.flatnonzero(cnt >= a.per_cell)
        # cells (region, bin) with |u| well above zero, spread over energy
        cells = []
        for _ in range(a.cells):
            r = int(rng.choice(ok_r))
            js = np.flatnonzero(np.abs(u[r]) > 1e-3 * np.abs(u[r]).max())
            cells.append((r, int(rng.choice(js))))
        rows, tl, nl = [], 0.0, 0
        for r, j in cells:
            pts = X[reg == r][:a.per_cell]
            mu = rng.uniform(-1, 1, len(pts))
            ph = rng.uniform(0, 2 * np.pi, len(pts))
            s = np.sqrt(1 - mu ** 2)
            dirs = np.column_stack([s * np.cos(ph), s * np.sin(ph), mu])
            E = np.exp(rng.uniform(np.log(max(fine[j], 1e-5)), np.log(fine[j + 1]), len(pts)))
            t0 = time.perf_counter()
            I = rmc.vr_trace_u(pts, dirs, E)
            tl += time.perf_counter() - t0
            nl += len(pts)
            rows.append(dict(r=r, j=j, E=float(fine[j]), u=float(u[r, j]), mean=float(I.mean()),
                             se=float(I.std(ddof=1) / np.sqrt(len(I))), sd=float(I.std(ddof=1)),
                             mat=int(lo.region_mat[r])))
        uu = np.array([x['u'] for x in rows])
        mm = np.array([x['mean'] for x in rows])
        se = np.array([x['se'] for x in rows])
        c = float((mm * uu / se ** 2).sum() / (uu ** 2 / se ** 2).sum())
        z = (mm - c * uu) / se
        out = dict(scale=c, chi2_per_cell=float((z ** 2).mean()), z_max=float(np.abs(z).max()),
                   rel_within_sd=float(np.median([x['sd'] / max(abs(x['mean']), 1e-300) for x in rows])),
                   t_per_line_us=1e6 * tl / nl, cells=rows)
        print(json.dumps({k: v for k, v in out.items() if k != 'cells'}, indent=1))
        for x in rows[:20]:
            print(f"  r {x['r']:4d} mat {x['mat']} E {x['E']:.3e}  u {x['u']:+.4e}  I/c {x['mean'] / c:+.4e} "
                  f"+- {x['se'] / abs(c):.1e}  sd/mean {x['sd'] / max(abs(x['mean']), 1e-300):.2f}")
        if a.out:
            Path(a.out).write_text(json.dumps(out, indent=1))
        rmc.field_free()


if __name__ == '__main__':
    main()
