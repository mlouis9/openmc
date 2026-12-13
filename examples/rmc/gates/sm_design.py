"""Design comparison of g30 runs with the second-moment accounting (patch 0096).

    python gates/sm_design.py ANALOG_SUMMARY.json RUN1.json [RUN2.json ...] [--out table.json]

For each run: the measured asymptotic relative variance of the pin shape per generation
(batch means with 10 and 20 batches, and Sokal tau without the clamp at 1), the active time
per generation with and without the bank control's expected pass, the pin FOM against the
analog reference (asymptotic, active time on both sides), the white budget of
gates/sm_budget.py, and the bank control: the controlled series
u_n - P (M(C_n) - E^[M(C_n) | bank_n]) / S with table a (coefficient 1, exact since the
control has conditional mean zero), its asymptotic variance, the z-score of its mean, and its
FOM charged with one table's expected pass."""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sm_budget as sb  # noqa: E402
from noise import tau_int  # noqa: E402


def asym(u):
    n, Q = u.shape
    out = {}
    for nb in (10, 20):
        k = n // nb
        bm = u[:k * nb].reshape(nb, k, Q).mean(1)
        out[f'bm{nb}'] = float(np.mean(bm.var(0, ddof=1)) * k)
        # standard error of the pin-averaged estimate from the spread of the batches' pin-averaged
        # squared deviations (keeps the correlation between pins)
        e = k * ((bm - bm.mean(0)) ** 2).mean(1)
        out[f'se{nb}'] = float(e.std(ddof=1) * np.sqrt(nb) / (nb - 1))
    out['sokal'] = float(np.mean(u.var(0, ddof=1) * np.array([tau_int(u[:, j]) for j in range(Q)])))
    out['per_gen'] = float(np.mean(u.var(0, ddof=1)))
    out['best'] = 0.5 * (out['bm10'] + out['bm20'])
    out['se'] = 0.5 * (out['se10'] + out['se20'])
    return out


def analyze(path, ana):
    rows, q = sb.load(path)
    xa, Y, info = sb.components(rows, q)
    two = all('all_b' in r['sm']['bank'] for r in rows if r.get('sm'))
    xb = sb.components(rows, q, '_b')[0] if two else None
    b = sb.budget(xa, Y, 8, info.pop('iid', None), xb)
    n, Q = Y.shape
    S = Y.sum(0) / Y.sum()
    P = (np.eye(Q) - np.outer(S, np.ones(Q))) / Y.sum(1).mean()
    Sg = Y / Y.sum(1, keepdims=True)
    u = Sg / Sg.mean(0) - 1.0
    a = asym(u)
    sm_rows = [r for r in rows if r.get('sm')][info['align_offset']:info['align_offset'] + n]
    t_gen = float(np.mean([r['time'] for r in sm_rows]))
    t_exp = float(np.mean([(r['sm'].get('children_exp') or {}).get('time', 0.0) for r in sm_rows]))
    t_plain = t_gen - t_exp
    res = dict(name=os.path.basename(path), n=n, t_gen=t_gen, t_exp_two_tables=t_exp, t_plain=t_plain,
               var=a, budget=dict(white=b['white'], amplitude=b['amplitude_channel'], bellman=b['bellman_slope']),
               W_abs=float(np.mean([r['W_abs'] for r in sm_rows])))
    relvar_a, ta = ana['pinA2'], ana['ta_alone']
    res['fom'] = relvar_a * ta / (a['best'] * t_plain)
    res['fom_sokal'] = relvar_a * ta / (a['sokal'] * t_plain)
    # bank control with table a (and its cross-table budget estimate with b)
    if all((r['sm'].get('children_exp') or {}).get('all') is not None for r in sm_rows):
        Ma = np.array([r['sm']['children']['all'] for r in sm_rows])
        Ea = np.array([r['sm']['children_exp']['all'] for r in sm_rows])
        c = ((Ma - Ea) @ P.T) / S
        uc = u - c
        ac = asym(uc)
        z = c.mean(0) / (c.std(0, ddof=1) / np.sqrt(n))
        t_one = t_plain + 0.5 * t_exp
        res['control'] = dict(var=ac, z_rms=float(np.sqrt(np.mean(z ** 2))),
                              var_ratio=ac['best'] / a['best'], t_one_table=t_one,
                              fom=relvar_a * ta / (ac['best'] * t_one),
                              fom_gain=(a['best'] * t_plain) / (ac['best'] * t_one))
        if two:
            Mb = np.array([r['sm']['children']['all_b'] for r in sm_rows])
            Eb = np.array([r['sm']['children_exp']['all_b'] for r in sm_rows])
            cb = ((Mb - Eb) @ P.T) / S
            fa = (xa['flight'] @ P.T) / S
            fb = (xb['flight'] @ P.T) / S
            # cross-table variance of the flight increment before and after the control
            cvv = lambda x_, y_: float(np.mean([np.cov(x_[:, j], y_[:, j])[0, 1] for j in range(Q)]))
            res['control']['flight_var'] = cvv(fa, fb)
            res['control']['flight_var_after'] = cvv(fa - c, fb - cb)
        # full flight control: B_n + M(C_n) - E^[B_n + M(C_n) | bank_n]
        if all((r['sm'].get('children_exp') or {}).get('tally') is not None for r in sm_rows):
            Bt = np.array([r['sm']['flight_tally'] for r in sm_rows])
            Et = np.array([r['sm']['children_exp']['tally'] for r in sm_rows])
            c2 = ((Bt + Ma - Et - Ea) @ P.T) / S
            uc2 = u - c2
            ac2 = asym(uc2)
            z2 = c2.mean(0) / (c2.std(0, ddof=1) / np.sqrt(n))
            t_one = t_plain + 0.5 * t_exp
            res['control_full'] = dict(var=ac2, z_rms=float(np.sqrt(np.mean(z2 ** 2))),
                                       var_ratio=ac2['best'] / a['best'], t_one_table=t_one,
                                       fom=relvar_a * ta / (ac2['best'] * t_one),
                                       fom_gain=(a['best'] * t_plain) / (ac2['best'] * t_one))
            if two:
                c2b = ((Bt + Mb - Et - Eb) @ P.T) / S
                res['control_full']['flight_var_after'] = cvv(fa - c2, fb - c2b)
    # eigenvalue: batch means of the balance k over the active generations
    kb = np.array([r['k_balance'] for r in sm_rows if r.get('k_balance')])
    rep = json.load(open(path))['replicas'][0] if path.endswith('.json') and os.path.exists(path) else {}
    cb_ = rep.get('const_balance', {})
    res['k_final'] = cb_.get('k_final')
    res['sigma_c_pcm'] = cb_.get('sigma_c')
    if len(kb) >= 20:
        nb = 10
        kk = kb[:(len(kb) // nb) * nb].reshape(nb, -1).mean(1)
        res['k_gen_mean'] = float(kb.mean())
        res['k_gen_bm_se'] = float(kk.std(ddof=1) / np.sqrt(nb))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('analog')
    ap.add_argument('runs', nargs='+')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    ana = json.load(open(a.analog))
    out = []
    for p in a.runs:
        r = analyze(p, ana)
        out.append(r)
        w = r['budget']['white']['components']
        line = (f"{r['name']:12s} var {r['var']['best']:.3e} (sokal {r['var']['sokal']:.3e}) t {r['t_plain']:5.2f}s "
                f"FOM/analog {r['fom']:.2f}+-{r['fom']*r['var']['se']/r['var']['best']:.2f}  | D {w['rays']:.2e} add {w['inj:addback']:.2e} fl {w['flight']:.2e} "
                f"comb {w['comb']:.2e} white {r['budget']['white']['total_same_gen']:.2e} bell {r['budget']['bellman']:+.3f}")
        if 'control' in r:
            cc = r['control']
            line += (f"\n{'':12s} control: var {cc['var']['best']:.3e} ratio {cc['var_ratio']:.3f} z_rms {cc['z_rms']:.2f} "
                     f"t {cc['t_one_table']:.2f}s FOM/analog {cc['fom']:.2f} gain {cc['fom_gain']:.2f}"
                     + (f"  flight {cc['flight_var']:.2e} -> {cc['flight_var_after']:.2e}" if 'flight_var' in cc else ''))
        if 'control_full' in r:
            cf = r['control_full']
            line += (f"\n{'':12s} full flight control: var {cf['var']['best']:.3e} ratio {cf['var_ratio']:.3f} z_rms {cf['z_rms']:.2f} "
                     f"FOM/analog {cf['fom']:.2f} gain {cf['fom_gain']:.2f}"
                     + (f"  flight -> {cf['flight_var_after']:.2e}" if 'flight_var_after' in cf else ''))
        print(line, flush=True)
    if a.out:
        json.dump(out, open(a.out, 'w'), indent=1, default=float)


if __name__ == '__main__':
    main()
