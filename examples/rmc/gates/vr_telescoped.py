"""The variational estimator in telescoped form (patch 0099): y + c with
c_n = M(B_{n+1}) - M(B_n) - (bank increments), so that over a run it is the plain
estimator less the bank's increments in u-units plus a boundary term
(M(B_N) - M(B_0)) / N. The boundary term vanishes as 1/N in the run's mean but
inflates batch means of y + c at short batches by about 2 Var(M) / b; the
telescoped series y - increments has the same long-run variance without it.

    python gates/vr_telescoped.py RUN.json [--r0 lane|mg] [--lane]"""
import argparse
import sys

import numpy as np

sys.path.insert(0, '/home/claude/ommc/examples/rmc/gates')
from vr_analyze import asym, load  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run')
    ap.add_argument('--r0', default='mg', choices=['mg', 'lane'])
    a = ap.parse_args()
    r = load(a.run)
    q = r['ray_qoi']
    N = q['n_active']
    rows = [x for x in r['rows'] if x.get('vr') and x['vr'].get('pass')][-N:]
    V = [x['vr'] for x in rows]
    f = np.array([v['f'] for v in V])
    fm = f.mean()
    Lk, Dk = ('Ll_gen', 'Dl_gen') if a.r0 == 'lane' else ('L_gen', 'D_gen')
    L, D, B = (np.array(q[k]).sum(1) * f for k in (Lk, Dk, 'B_gen'))
    T = np.array([v['pass']['T_c'] for v in V])
    g = lambda k: np.array([v[k]['all'] for v in V])
    inj, ch, can, sca, com, bank = g('inj'), g('children'), g('cancelled'), g('scaled'), g('combed'), g('bank')
    E = np.array([v['pass']['E_u'] for v in V])
    M = np.array([v['pass']['M_bank'] for v in V])
    inc = (ch - E) + (can - inj - ch) + (sca - can) + (com - sca)
    out = {}
    for nm, y in (('plain (EV tally)', L + D + B), ('plain (pass)', L + D + T), ('variational y + c', L + D + T + inj + E - M),
                  ('telescoped y - increments', L + D + T - inc)):
        R = y.sum() / f.sum()
        z = (y - R * f) / fm / R
        out[nm] = (R, asym(z))
    R = out['plain (pass)'][0]
    for nm, (R_, s) in out.items():
        print(f'{nm:28s} R {R_:.6f}  var {s["best"] * 1e5:7.3f} +- {s["se"] * 1e5:6.3f}  per gen {s["per_gen"] * 1e5:7.3f}  tau {s["tau"]:5.2f}')
    for nm, x in (('children realized - expected', ch - E), ('comb', com - sca), ('scale', sca - can),
                  ('cancel', can - inj - ch), ('boundary M_N - M_0 over N', np.array([(M[-1] - M[0]) / N]))):
        if x.size > 1:
            s = asym(x / fm / R)
            print(f'  increment {nm:30s} var {s["best"] * 1e5:7.3f}  per gen {s["per_gen"] * 1e5:7.3f}')
        else:
            print(f'  {nm:40s} {x[0] / fm / R:+.3e} relative')


if __name__ == '__main__':
    main()
