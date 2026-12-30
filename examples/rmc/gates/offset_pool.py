"""Pooled comparison of the depletion responses with analog over every independent set of replicas.

    python3 gates/offset_pool.py --rmc RC.npz [RC.npz ...] --analog DIR GLOB [--analog DIR GLOB ...]

RC.npz: gates/gcl_responses.py's packs (R_ctl [replica, region, response], labels). Analog: JSON files with resp_mesh.
Whole-fuel values. Each side is pooled by inverse variance over its sets, with the sets' chi2, so that a single
unlucky reference does not decide."""
import argparse
import glob
import json

import numpy as np

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--rmc', nargs='+', required=True)
ap.add_argument('--analog', nargs=2, action='append', required=True, metavar=('DIR', 'GLOB'))
a = ap.parse_args()
R, A = {}, {}
for p in a.rmc:
    try:
        d = np.load(p, allow_pickle=True)
    except OSError:
        print(f'missing {p}')
        continue
    for i, l in enumerate(d['labels']):
        R.setdefault(str(l), []).append(d['R_ctl'][:, :, i].sum(1))
for dr, gl in a.analog:
    rows = [json.load(open(f)) for f in sorted(glob.glob(f'{dr}/{gl}'))]
    rows = [r for r in rows if r.get('resp_mesh')]
    print(f'analog {dr}/{gl}: {len(rows)} replicas')
    for l in (rows[0]['resp_mesh'] if rows else []):
        A.setdefault(l, []).append(np.array([np.sum(r['resp_mesh'][l]) for r in rows]))


def pool(sets):
    m = np.array([s.mean() for s in sets]); e = np.array([s.std(ddof=1) / np.sqrt(len(s)) for s in sets])
    w = 1 / e ** 2; M = (w * m).sum() / w.sum()
    return M, w.sum() ** -0.5, (((m - M) / e) ** 2).sum(), len(sets)


print(f'{"response":16s} {"RMC":>12s} {"+-%":>7s} {"chi2/sets":>10s} {"analog":>12s} {"+-%":>7s} {"chi2/sets":>10s} {"difference":>11s} {"+-%":>7s} {"sd":>6s}')
for l in R:
    if l not in A:
        continue
    r, er, cr, nr = pool(R[l]); m, ea, ca, na = pool(A[l])
    d, e = r / m - 1, np.hypot(er, ea) / m
    print(f'{l:16s} {r:12.6g} {100 * er / r:7.4f} {cr:6.1f}/{nr:<3d} {m:12.6g} {100 * ea / m:7.4f} {ca:6.1f}/{na:<3d} {100 * d:+10.4f}% {100 * e:7.4f} {d / e:+6.1f}')
