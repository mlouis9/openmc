"""Analog CE power iteration with the martingale (Bellman) control of the
collision estimates (FlightPropagator::bellman). Every generation scores both
the raw analog collision estimate and the controlled one from the same
histories, so the per-generation variances compare directly.

Usage: python gates/bellman_lab.py OUT.json [options]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import controlled_residual_study as cs  # noqa: E402
import pipeline  # noqa: E402


def tables(S, C, mat_of_region, min_count):
    """Value table sum / count, with the material mean of the bin where a
    cell has fewer than min_count visits."""
    R, NE, Q = S.shape
    V = np.zeros_like(S)
    ok = C >= min_count
    V[ok] = S[ok] / C[ok, None]
    for m in np.unique(mat_of_region):
        rr = mat_of_region == m
        Sm, Cm = S[rr].sum(0), C[rr].sum(0)
        Vm = np.where(Cm[:, None] > 0, Sm / np.maximum(Cm, 1)[:, None], 0.0)
        bad = rr[:, None] & ~ok
        V[bad] = np.broadcast_to(Vm, (R, NE, Q))[bad]
    return V


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--work', default='/home/claude/vwork/e2e/noinel')
    ap.add_argument('--field', default='/home/claude/vwork/res/cc3')
    ap.add_argument('--N', type=int, default=20000)
    ap.add_argument('--gens', type=int, default=60)
    ap.add_argument('--control-from', type=int, default=10)
    ap.add_argument('--learn-until', type=int, default=10**9)
    ap.add_argument('--active-from', type=int, default=20)
    ap.add_argument('--per-decade', type=float, default=20.0)
    ap.add_argument('--tau-max', type=float, default=6.0)
    ap.add_argument('--m', type=int, default=4)
    ap.add_argument('--min-count', type=float, default=20.0)
    ap.add_argument('--k0', type=float, default=0.7113)
    ap.add_argument('--seed', type=int, default=1234)
    ap.add_argument('--systematic', action='store_true')
    ap.add_argument('--save-tables', default=None)
    ap.add_argument('--zero-tables', action='store_true', help='Vf = U = 0: the flight control is the expected-value estimator')
    ap.add_argument('--Q1', action='store_true', help='one quantity: total production (k)')
    ap.add_argument('--gate', type=float, nargs=2, default=None)
    ap.add_argument('--dir', action='store_true', help='direction-resolved pre-flight values')
    ap.add_argument('--dump', action='store_true', help='per-history shape-noise diagnostics')
    ap.add_argument('--smooth', default=None, help='coarse: shape factors on 8 field groups times the fine total')
    ap.add_argument('--load-tables', default=None)
    ap.add_argument('--bank-file', default=None, help='npz of a converged source (r, u, E)')
    args = ap.parse_args()

    w, files, k_mg = cs.exact_volume_files(args.work)
    fd = Path(args.field)
    files = dict(files, field=fd / 'rmc_field.h5', volumes=fd / 'rmc_volumes.h5', lifts=fd / 'rmc_lifts.h5')
    with h5py.File(files['field']) as f:
        mat = f['regions/material_id'][()]
    R = mat.size
    fuel = np.flatnonzero(mat == 1)
    Q = 1 if args.Q1 else fuel.size
    region_q = -np.ones(R, np.int32)
    region_q[fuel] = 0 if args.Q1 else np.arange(Q)
    lo, hi = np.log10(1e-5), np.log10(2e7)
    NE = int(round((hi - lo) * args.per_decade))
    edges = np.logspace(lo, hi, NE + 1)

    import openmc.lib.rmc as rmc
    workdir = files['work'] / 'bellman_lab'
    with pipeline.ce_session(w.model, w.mesh, workdir):
        rmc.field_load(files['field'], files['lifts'], files['volumes'])
        rmc.fast_pin_setup((-0.63, 0.63, -0.63, 0.63, -1.0, 1.0), (0.0, 0.0, 0.4096), (12, 12))
        if args.gate or args.dir:
            rmc.bellman_gate(*(args.gate or (0.0, 1e300)), dir_mode=args.dir)
        if args.systematic:
            rmc.set_flight_systematic(True)
        rng = np.random.default_rng(args.seed)
        n0 = args.N
        rr_ = 0.4096 * np.sqrt(rng.random(n0))
        th = 2 * np.pi * rng.random(n0)
        r0 = np.c_[rr_ * np.cos(th), rr_ * np.sin(th), rng.uniform(-0.9, 0.9, n0)]
        mu = rng.uniform(-1, 1, n0)
        ph = 2 * np.pi * rng.random(n0)
        u0 = np.c_[np.sqrt(1 - mu ** 2) * np.cos(ph), np.sqrt(1 - mu ** 2) * np.sin(ph), mu]
        bank = rmc.Bank(r0, u0, np.full(n0, 2e6), np.ones(n0), np.ones(n0, np.int32))
        Sf = np.zeros((R, NE, Q))
        Su = np.zeros((R, NE, Q))
        Cf = np.zeros((R, NE))
        Cu = np.zeros((R, NE))
        Vf = U = None
        if args.load_tables:
            z = np.load(args.load_tables)
            Sf, Su, Cf, Cu = z['Sf'], z['Su'], z['Cf'], z['Cu']
            Vf = tables(Sf, Cf, mat, args.min_count)
            U = tables(Su, Cu, mat, args.min_count)
            if args.smooth:
                ge = np.array([1e-5, 5.8e-2, 1.4e-1, 2.8e-1, 6.25e-1, 4.0, 5.53e3, 8.21e5, 2.1e7])
                gi = np.clip(np.searchsorted(ge, np.sqrt(edges[:-1] * edges[1:])) - 1, 0, 7)
                def smooth_(S_, C_):
                    Vt = tables(S_.sum(2, keepdims=True), C_, mat, args.min_count)   # fine total
                    Sg = np.stack([S_[:, gi == g].sum(1) for g in range(8)], 1)      # [R, 8, Q]
                    Cg = np.stack([C_[:, gi == g].sum(1) for g in range(8)], 1)
                    tot = Sg.sum(2, keepdims=True)
                    sh = np.where(tot > 0, Sg / np.where(tot > 0, tot, 1), 1.0 / Q)  # shape over q
                    if args.smooth == 'global':
                        sh = np.broadcast_to(sh.sum((0, 1), keepdims=True) / sh.sum(), sh.shape)
                    return Vt * sh[:, gi, :]
                Vf, U = smooth_(Sf, Cf), smooth_(Su, Cu)
            if args.zero_tables:
                Vf, U = np.zeros_like(Vf), np.zeros_like(U)
        if args.bank_file:
            z = np.load(args.bank_file)
            bank.free()
            bank = rmc.Bank(z['r'], z['u'], z['E'], np.ones(len(z['E'])), np.ones(len(z['E']), np.int32))
        rows = []
        for g in range(args.gens):
            control = Vf is not None
            learn = g < args.learn_until
            out = rmc.Bank()
            if args.dump:
                hr, hc = np.zeros((args.N, Q)), np.zeros((args.N, Q))
                rmc.bellman_dump(hr, hc)
            rmc.prof_reset()
            t0 = time.perf_counter()
            res = rmc.bellman(bank, args.N, args.k0, args.seed * 1000003 + g, out, edges, region_q, Q,
                              Vf=Vf, U=U, tau_max=args.tau_max, m_extra=args.m, control=control, learn=learn)
            dt = time.perf_counter() - t0
            prof = dict(t=rmc.prof_get()[0])
            if learn:
                Sf += res['sum_f']
                Su += res['sum_u']
                Cf += res['cnt_f']
                Cu += res['cnt_u']
            N = args.N
            kst = res['kst']
            row = dict(gen=g, control=control, time=dt,
                       k_raw=kst[0] / N, k_ctl=kst[2] / N,
                       vh_raw=kst[1] / N - (kst[0] / N) ** 2, vh_ctl=kst[3] / N - (kst[2] / N) ** 2,
                       seg=kst[4] / N, vh_src=kst[6] / N - (kst[5] / N) ** 2, raw=(res['raw'] / N).tolist(), ctl=(res['ctl'] / N).tolist(),
                       stats=res['stats'].tolist(), prof=[float(x) for x in prof['t'][:12]])
            if args.dump:
                rmc.bellman_dump()
                for nm_, H in (('raw', hr), ('ctl', hc)):
                    m_ = H.mean(0)
                    tot = H.sum(1)
                    rho = m_ / m_.sum()
                    infl = (H - np.outer(tot, rho)) / m_.sum()   # shape influence per history
                    rel = infl.std(0) / rho
                    row['shape_h_' + nm_] = float(np.sqrt(np.mean(rel ** 2)))
                    row['fsr_h_' + nm_] = float(np.sqrt(np.mean((H.std(0) / m_) ** 2)))
                print('   shape per-history rel sd: raw %.3f ctl %.3f | per-FSR raw %.3f ctl %.3f' % (
                    row['shape_h_raw'], row['shape_h_ctl'], row['fsr_h_raw'], row['fsr_h_ctl']), flush=True)
            rows.append(row)
            print('   source-term sd %.3f' % np.sqrt(max(row['vh_src'], 0)))
            print('gen %3d %s k_raw %.5f k_ctl %.5f  sdh_raw %.3f sdh_ctl %.3f  seg/h %.0f  bank %d  %.1f s  [tr %.1f ex %.1f lr %.1f]'
                  % (g, 'C' if control else '-', row['k_raw'], row['k_ctl'], np.sqrt(row['vh_raw']),
                     np.sqrt(max(row['vh_ctl'], 0)), row['seg'], len(out), dt, prof['t'][8], prof['t'][9], prof['t'][10]),
                  flush=True)
            if g + 1 >= args.control_from and learn and g + 1 < args.gens:
                Vf = tables(Sf, Cf, mat, args.min_count)
                U = tables(Su, Cu, mat, args.min_count)
            bank.free()
            bank = out
        if args.save_tables:
            ba = bank.arrays()
            np.savez(args.save_tables, Sf=Sf, Su=Su, Cf=Cf, Cu=Cu, r=ba['r'], u=ba['u'], E=ba['E'])
        act = [r for r in rows if r['gen'] >= args.active_from and r['control']]
        summ = {}
        if len(act) > 2:
            for key in ('raw', 'ctl'):
                Y = np.array([r[key] for r in act])
                m_ = Y.mean(0)
                summ['pin_' + key] = 100 * float(np.sqrt(np.mean((Y.std(0, ddof=1) / m_) ** 2)))
                kk = Y.sum(1)
                summ['k_' + key] = float(kk.mean())
                summ['ksd_' + key] = 1e5 * float(kk.std(ddof=1))
            summ['t'] = float(np.mean([r['time'] for r in act]))
            summ['vh_ratio'] = float(np.mean([r['vh_raw'] for r in act]) / np.mean([r['vh_ctl'] for r in act]))
            print(json.dumps(summ))
        Path(args.out).write_text(json.dumps(dict(args=vars(args), summary=summ, rows=rows)))


if __name__ == '__main__':
    main()
