"""Plain ray-QOI estimators of a run with the RESOLVE-lane low part (patch 0099): the
response with R_0 from the multigroup lifts (L + D) and from the lanes (L_l + D_l),
their asymptotic variances per generation and terms, the allocation and the FOM
against the analog replicas.

    python gates/ql_plain.py RUN.json [--snap] [--analog DIR]"""
import os
import argparse
import glob
import json
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vr_analyze import asym, load  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run')
    ap.add_argument('--snap', action='store_true')
    ap.add_argument('--analog', default='/home/claude/vwork/g30/anau238')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    if a.snap:
        q = json.load(open(a.run + '.qoi.json'))
        rows = [json.loads(x) for x in open(a.run + '.rows.jsonl')]
    else:
        r = load(a.run)
        q, rows = r['ray_qoi'], r['rows']
    F = np.array(q['F_gen'])
    N = len(F)
    L, D, B = (np.array(q[k]).sum(1) * F for k in ('L_gen', 'D_gen', 'B_gen'))
    Ll, Dl = (np.array(q[k]).sum(1)[-N:] * F for k in ('Ll_gen', 'Dl_gen'))
    fm = F.mean()
    out = dict(run=a.run, n_active=N)
    for nm, y in (('mg', L + D + B), ('lane', Ll + Dl + B)):
        R = y.sum() / F.sum()
        out[nm] = dict(R=float(R), var=asym((y - R * F) / fm / R))
    Rr = out['lane']['R']
    out['terms'] = {k: asym(v / fm / Rr) for k, v in (('D (MG lifts)', D), ('D_l (lanes)', Dl), ('bank B', B),
                                                       ('L - R f', L - Rr * F), ('L_l - R f', Ll - Rr * F))}
    out['means'] = {k: float(v.sum() / F.sum()) for k, v in (('L', L), ('D', D), ('Ll', Ll), ('Dl', Dl), ('B', B))}
    t = np.array([x['time'] for x in rows[-N:]])
    out['t_gen'] = float(t.mean())
    out['K_mean'] = float(np.mean(q['K_hist']))
    al = q.get('alloc') or []
    if al:
        out['alloc_last'] = al[-1]
        out['share_D_var'] = float(np.mean([x['var_share_D'] for x in al[-20:]]))
        out['share_D_cost'] = float(np.mean([x['cost_share_D'] for x in al[-20:]]))
    an = sorted(glob.glob(a.analog + '/ref_*.json'))
    if an:
        RA = np.array([json.load(open(x))['R'] for x in an])
        TA = np.array([json.load(open(x))['time_active'] for x in an])
        relvar, tA = RA.var(ddof=1) / RA.mean() ** 2, TA.mean()
        out['analog'] = dict(R=float(RA.mean()), R_se=float(RA.std(ddof=1) / np.sqrt(len(RA))),
                             relvar=float(relvar), t_active=float(tA))
        for nm in ('mg', 'lane'):
            e = out[nm]
            e['fom_vs_analog'] = float(relvar * tA / (e['var']['best'] * out['t_gen']))
            e['dev_sigma'] = float((e['R'] - RA.mean()) / np.sqrt(RA.var(ddof=1) / len(RA) +
                                                                   e['var']['best'] / N * e['R'] ** 2))
    js = json.dumps(out, indent=1)
    if a.out:
        open(a.out, 'w').write(js)
    print(js)


if __name__ == '__main__':
    main()
