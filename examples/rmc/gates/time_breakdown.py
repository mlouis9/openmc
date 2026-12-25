"""Where a generation's time goes, from replica JSONs (rows: time_residual, time_flights, time_cancel and the long
rays' cost dictionary).

    python gates/time_breakdown.py 'TQ/c16cc*.json' [more globs]

Prints, per glob, the mean seconds per active generation of each stage and its share of the total, so that the
fixed part of the round-14 cost model (t0 about 5.5 s: bank flights, cancellation, comb, first-flight constants)
can be split and the cheap reductions (bank size, cancellation group) priced."""
import glob
import json
import sys
import numpy as np


def load(p):
    d = json.load(open(p))
    if isinstance(d, list):
        return d[0]
    for k in ('replicas', 'results'):
        if k in d:
            return d[k][0]
    return d


for pat in sys.argv[1:]:
    fs = sorted(glob.glob(pat))
    if not fs:
        print(pat, 'no files'); continue
    acc = {}
    n = 0
    for f in fs[:12]:
        r = load(f)
        rows = r['rows']
        act = rows[-480:] if len(rows) > 480 else rows[len(rows) // 5:]
        for x in act:
            n += 1
            for k in ('time', 'time_residual', 'time_flights', 'time_cancel'):
                if k in x:
                    acc[k] = acc.get(k, 0.0) + float(x[k])
            lr = (x.get('cancel') or {}).get('long_ray') or {}
            for k, v in (lr.get('cost') or {}).items():
                acc['residual.' + k] = acc.get('residual.' + k, 0.0) + float(v)
            ex = (x.get('cancel') or {}).get('exact2') or {}
            if 'time' in ex:
                acc['cancel.exact2'] = acc.get('cancel.exact2', 0.0) + float(ex['time'])
    tot = acc.get('time', sum(acc.get(k, 0) for k in ('time_residual', 'time_flights', 'time_cancel')))
    print(f'{pat}: {len(fs[:12])} replicas, {n} generations; s per generation (share of the total)')
    for k in sorted(acc):
        print(f'  {k:24s} {acc[k] / n:8.3f}  ({acc[k] / max(tot, 1e-300):6.3f})')
