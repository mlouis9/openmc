"""Run-to-run spread of the plain and variational estimates over independent
replicas (patch 0100). For every replica: R from the plain estimator (lane low
part, bank EV tally), the variational estimator y + c (flat u, pass), and its
telescoped form y - increments, each with its batch-means predicted standard
deviation; then the sample standard deviation over the replicas, the paired
differences and the deviation from analog.

    python gates/rep_spread.py RUN1.json RUN2.json ... [--analog DIR]"""
import argparse
import glob
import json
import sys

import numpy as np

sys.path.insert(0, '/home/claude/ommc/examples/rmc/gates')
from vr_analyze import asym, load  # noqa: E402


def one(path):
    r = load(path)
    q = r['ray_qoi']
    N = q['n_active']
    rows = [x for x in r['rows'] if x.get('vr') and x['vr'].get('pass')][-N:]
    V = [x['vr'] for x in rows]
    f = np.array([v['f'] for v in V])
    fm = f.mean()
    L, D, B = (np.array(q[k]).sum(1) * f for k in ('Ll_gen', 'Dl_gen', 'B_gen'))
    T = np.array([v['pass']['T_c'] for v in V])
    g = lambda k: np.array([v[k]['all'] for v in V])
    inj, ch, can, sca, com = g('inj'), g('children'), g('cancelled'), g('scaled'), g('combed')
    E = np.array([v['pass']['E_u'] for v in V])
    M = np.array([v['pass']['M_bank'] for v in V])
    inc = (ch - E) + (can - inj - ch) + (sca - can) + (com - sca)
    out = {}
    for nm, y in (('plain', L + D + B), ('plain_pass', L + D + T), ('variational', L + D + T + inj + E - M),
                  ('telescoped', L + D + T - inc)):
        R = y.sum() / f.sum()
        s = asym((y - R * f) / fm / R)
        out[nm] = dict(R=float(R), sd_pred=float(np.sqrt(s['best'] / N)), tau=s['tau'])
    out['t'] = float(np.mean([x['time'] for x in r['rows'][-N:]]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', nargs='+')
    ap.add_argument('--analog', default='/home/claude/vwork/g30/anau238')
    a = ap.parse_args()
    res = [one(p) for p in a.runs]
    an = sorted(glob.glob(a.analog + '/ref_*.json'))
    RA = np.array([json.load(open(x))['R'] for x in an])
    Ra, sa = RA.mean(), RA.std(ddof=1) / np.sqrt(len(RA))
    print(f'analog R {Ra:.6f} +- {sa:.6f} ({len(RA)} replicas)')
    for nm in ('plain', 'plain_pass', 'variational', 'telescoped'):
        Rs = np.array([x[nm]['R'] for x in res])
        sp = np.array([x[nm]['sd_pred'] for x in res]) * Rs
        print(f'{nm:12s} mean {Rs.mean():.6f}  sample sd {Rs.std(ddof=1):.2e}  rms batch-means sd {np.sqrt(np.mean(sp ** 2)):.2e}'
              f'  mean - analog {(Rs.mean() - Ra) / np.sqrt(sa ** 2 + Rs.var(ddof=1) / len(Rs)):+.2f} sigma')
    d = np.array([x['variational']['R'] - x['plain']['R'] for x in res])
    print('paired variational - plain: mean %.2e, sd %.2e' % (d.mean(), d.std(ddof=1)))
    for i, x in enumerate(res):
        print(i, {k: round(v['R'], 6) for k, v in x.items() if isinstance(v, dict)}, round(x['t'], 1))


if __name__ == '__main__':
    main()
