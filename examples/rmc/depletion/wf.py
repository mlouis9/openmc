"""Cost decomposition and FOM waterfall of the twin runs of one lattice:
python wf.py LAT [SEEDS]  -> LAT/wf.json"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dana  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def precompute_times(lat):
    """Stage durations of build_node.sh (first completed pass of each stage)."""
    T = [l.split() for l in open(f'{HERE}/{lat}/lat/times.txt') if l.strip()]
    out, prev = {}, None
    # restarts re-log stages; take each stage's duration from its own pass
    for name, t in T:
        t = int(t)
        if name == 'start':
            prev = t
            continue
        if name not in out and prev is not None:
            out[name] = (t - prev) * dana.speed_factor(t)
        prev = t
    return out


def main(lat, seeds=None):
    if seeds:
        os.environ['DANA_SEEDS'] = seeds
    res, runs, A, _ = dana.analyze(lat)
    C = [dana.costs(r) for r in runs]
    n = len(C)
    g = lambda k: float(np.mean([c[k] for c in C]))
    # per-generation components (mean over the whole run from the C++ profile)
    comp = {}
    for c, r in zip(C, runs):
        ng = c['n_inactive'] + c['n_active']
        p = c.get('prof', {})
        tot = (c['t_inactive'] + c['t_active']) / ng
        lr_ = p.get('long_rays', 0.0) / ng
        ab_ = p.get('addback', 0.0) / ng
        fl_ = p.get('flights', 0.0) / ng
        x2_ = p.get('x2_sums', 0.0) / ng
        d = dict(total=tot, long_rays=lr_, addback=ab_, flights=fl_, x2=x2_,
                 other=tot - lr_ - ab_ - fl_ - x2_,
                 residual_twin=c['gen_residual_twin'] * c['n_active'] / ng
                 + 0.0, )
        for k, v in d.items():
            comp.setdefault(k, []).append(v)
    comp = {k: float(np.mean(v)) for k, v in comp.items()}
    # the twin's share of the residual (its long rays and add-back): from the
    # rows' residual times (node part = total residual - twin part)
    tw_frac = g('gen_residual_twin') / max(g('gen_residual_node'), 1e-9)
    setup = dict(cone_table=g('cone_table'), shape_importance=g('shape_importance'),
                 const_node=g('const_node'), const_twin=g('const_twin'), resp_tables=g('resp_tables'))
    # setup costs are paid by the first run on a field only: report the maximum
    setup = {k: float(max(c[k] for c in C)) for k in setup}
    sp_ = f'{HERE}/{lat}/lat/setup_times.json'
    if os.path.exists(sp_):
        # first-use times recorded from the logs of runs that a restart cut
        sfx = dana.speed_factor(os.path.getmtime(sp_)) if lat == 'g126' else 1.0   # g126's were logged after the 9 Dec restart
        for k, v in json.load(open(sp_)).items():
            if setup.get(k, 0.0) == 0.0:
                setup[k] = float(v) * sfx
    pre = precompute_times(lat)
    et_ = f'/home/claude/vwork/e2e/{lat}_node/e2e_times.json'
    if os.path.exists(et_):
        # stage A from its own stage timers (restarts left idle gaps in times.txt)
        pre['A'] = float(json.load(open(et_)).get('total', pre.get('A', 0.0))) * dana.speed_factor(os.path.getmtime(et_))
    out = dict(lat=lat, n_runs=n, per_gen=comp, twin_residual_share=tw_frac, setup=setup, precompute=pre,
               n_inactive=C[0]['n_inactive'], n_active=float(np.mean([c['n_active'] for c in C])),
               t_active=g('t_active'), t_inactive=g('t_inactive'), analog=res.get('analog'))
    # FOM waterfall per QOI (between-seed variance where there are >= 3 seeds)
    wf = {}
    t_gen = comp['total']
    for key in ('k', 'pin_nf', 'reg:U235:f', 'reg:Pu239:f', 'reg:U238:a', 'reg:Xe135:a', 'reg:Gd155:a',
                'reg:Gd157:a', 'sig1g:U235:f', 'sig1g:U238:a', 'sig1g:Pu239:f', 'sig1g:Xe135:a'):
        if key not in res['qoi']:
            continue
        for nm in 'rtd':
            e = res['qoi'][key][nm]
            if 'analog_fom' not in e:
                continue
            e2 = e.get('e2_best', e['e2_within'])
            use_b = e2 != e['e2_within']
            c = e2 * out['t_active']                         # e^2 T of the active part
            fa = e['analog_fom']
            ratio = lambda cost_per_gen: fa ** -1 / (c * cost_per_gen / t_gen) if c > 0 else np.nan
            steps = []
            cum = comp['flights']
            steps.append(('ceiling (bank flights only)', 1.0 / (c * cum / t_gen) / fa))
            cum += comp['long_rays'] + comp['addback']
            steps.append(('+ residual: long rays and add-back (node and twin)', 1.0 / (c * cum / t_gen) / fa))
            cum += comp['x2']
            steps.append(('+ two-collision reweighting', 1.0 / (c * cum / t_gen) / fa))
            cum = t_gen
            steps.append(('+ tallies, pairing, comb, Python (= asymptotic)', 1.0 / c / fa))
            T_run = out['t_active'] + out['t_inactive']
            steps.append((f"+ {out['n_inactive']} inactive generations", 1.0 / (c * T_run / out['t_active']) / fa))
            T_set = T_run + sum(setup.values())
            steps.append(('+ per-field setup (cone table, constants, importance)',
                          1.0 / (c * T_set / out['t_active']) / fa))
            T_pre = T_set + sum(pre.values())
            steps.append(('+ node precompute (field, lifts, RESOLVE, step tables)',
                          1.0 / (c * T_pre / out['t_active']) / fa))
            wf[f'{key}|{nm}'] = dict(steps=steps, e2=e2, between=use_b)
    out['waterfall'] = wf
    json.dump(out, open(f'{HERE}/{lat}/wf.json', 'w'), indent=1, default=float)
    print(json.dumps({k: v for k, v in out.items() if k != 'waterfall'}, indent=1, default=float))
    for k in ('pin_nf|r', 'pin_nf|d', 'k|d', 'sig1g:U235:f|r', 'sig1g:U235:f|d'):
        if k in wf:
            print(k, ' -> '.join(f'{v:.3g}' for _, v in wf[k]['steps']))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
