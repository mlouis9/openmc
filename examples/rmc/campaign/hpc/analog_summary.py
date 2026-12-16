"""Per-pin replica statistics of the analog supercells (analog_supercell.py output).

    python analog_summary.py DIR

For every n: replicas, mean k, per-pin relative variance of fuel capture, U-238 (n,gamma) and
fission per neutron produced (mean over pins), the same for the whole supercell, run time, and the
per-pin figure of merit 1/(relvar * time) relative to n = 1. The last column is the whole-fuel
RMC FOM ratio (against analog) at which RMC's per-pin rates would break even if RMC's pin-wise
variance were entirely common-mode (as the pincell regional rates are), i.e. the analog per-pin
variance growth with n."""
import glob
import json
import sys

import numpy as np

rows = {}
for p in glob.glob(f'{sys.argv[1]}/an_n*_s*.json'):
    d = json.load(open(p))
    rows.setdefault(d['n'], []).append(d)
base = None
print(' n  reps     k       capture/pin  u238/pin   fission/pin  capture/total   time(s)  FOM/pin vs n=1   var growth')
for n in sorted(rows):
    R = rows[n]
    c = np.array([r['capture'] for r in R])
    u = np.array([r['u238_ng'] for r in R])
    f = np.array([r['fission'] for r in R])
    rv = lambda a: (a.var(0, ddof=1) / a.mean(0) ** 2).mean()
    tot = c.sum(1)
    t = np.mean([r['time'] for r in R])
    vc, vu, vf, vt = rv(c), rv(u), rv(f), tot.var(ddof=1) / tot.mean() ** 2
    fom = 1 / (vu * t)
    if base is None:
        base = (fom, vu)
    print(f'{n:2d} {len(R):5d}  {np.mean([r["k"] for r in R]):.5f}   {vc:.3e}   {vu:.3e}   {vf:.3e}   {vt:.3e}   '
          f'{t:8.0f}   {fom / base[0]:8.3f}        {vu / base[1]:6.2f}')
