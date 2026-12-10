"""Ring decomposition of the regional rates: python rings.py LAT N_RINGS [SEEDS] -> LAT/rings.json
Fuel regions grouped into equal-area rings by the radius of their mesh cell's
centre (clipped to the pin); per ring and state the rate per unit volume of
each response, RMC (mean over seeds, per-run variance with the between-seed
check) against analog, and the figure-of-merit ratio of the ring rates."""
import json
import os
import sys

import h5py
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dana  # noqa: E402

lat, nr = sys.argv[1], int(sys.argv[2])
if len(sys.argv) > 3:
    os.environ['DANA_SEEDS'] = sys.argv[3]
MN = 28 if lat == 'gd' else 12
P, R = 1.26, 0.4096
res, runs, A, (idx, mb) = dana.analyze(lat)
with h5py.File(f'{dana.HERE}/{lat}/lat/cc/rmc_field.h5') as f:
    vol = f['regions/volume_rr'][()][idx]
ix, iy = mb % MN, mb // MN
h = P / MN
xc, yc = -P / 2 + (ix + 0.5) * h, -P / 2 + (iy + 0.5) * h
rad = np.minimum(np.hypot(xc, yc), R)
edges = R * np.sqrt(np.arange(nr + 1) / nr)
ring = np.clip(np.searchsorted(edges, rad, side='right') - 1, 0, nr - 1)
labels = runs[0]['r']['labels']
keys = [l for l in ('U235:f', 'U238:a', 'Pu239:f', 'Pu239:a', 'Pu240:a', 'Xe135:a', 'Sm149:a', 'Gd155:a', 'Gd157:a')
        if l in labels]
M = np.zeros((len(idx), nr))
M[np.arange(len(idx)), ring] = 1.0
Vr = vol @ M
out = dict(lat=lat, edges=edges.tolist(), volume=Vr.tolist(), n_regions=np.bincount(ring, minlength=nr).tolist(),
           rings={})
T_R = np.array([r['time_gen'].sum() for r in runs])
TA = res['analog']['t_active']
for lab in keys:
    j = labels.index(lab)
    d = {}
    for tag, st in (('r', 'node'), ('t', 'step')):
        # RMC: ring rate per unit volume over fuel nu-fission, per generation
        Q, V = [], []
        for r in runs:
            num = r[tag]['X'][:, :, j] @ M
            den = r[tag]['Y'].sum(1)
            q = num.sum(0) / den.sum()
            z = (num - q * den[:, None]) / den.mean()
            n = len(z)
            tau = np.mean([max(1.0, dana.tau_int(z[:, k])) for k in range(nr)])
            Q.append(q / Vr)
            V.append(z.var(0, ddof=1) * tau / n / Vr ** 2)
        Q, V = np.array(Q), np.array(V)
        a = A[st]
        qa = (a[1][:, :, j] @ M) / a[0].sum(1)[:, None] / Vr
        va = qa.var(0, ddof=1)
        rm = Q.mean(0)
        fr = 1.0 / (V.mean(0) / rm ** 2 * T_R.mean())
        fa = 1.0 / (va / rm ** 2 * TA)
        d[st] = dict(rmc=rm.tolist(), rmc_rel=(np.sqrt(V.mean(0)) / rm).tolist(),
                     between_rel=(Q.std(0, ddof=1) / rm).tolist() if len(Q) > 1 else None,
                     analog=qa.mean(0).tolist(), analog_rel=(np.sqrt(va) / rm).tolist(),
                     z=((rm - qa.mean(0)) / np.sqrt(V.mean(0) / len(Q) + va / len(qa))).tolist(),
                     fom_ratio=(fr / fa).tolist())
    # step - node per ring (one twin run against two analog runs)
    Qd, Vd = [], []
    for r in runs:
        zz, qq = [], []
        for tag in ('r', 't'):
            num = r[tag]['X'][:, :, j] @ M
            den = r[tag]['Y'].sum(1)
            q = num.sum(0) / den.sum()
            zz.append((num - q * den[:, None]) / den.mean())
            qq.append(q / Vr)
        z = zz[1] - zz[0]
        n = len(z)
        tau = np.mean([max(1.0, dana.tau_int(z[:, k])) for k in range(nr)])
        Qd.append(qq[1] - qq[0])
        Vd.append(z.var(0, ddof=1) * tau / n / Vr ** 2)
    Qd, Vd = np.array(Qd), np.array(Vd)
    an = (A['node'][1][:, :, j] @ M) / A['node'][0].sum(1)[:, None] / Vr
    as_ = (A['step'][1][:, :, j] @ M) / A['step'][0].sum(1)[:, None] / Vr
    ref = np.array(d['node']['rmc'])
    va = an.var(0, ddof=1) + as_.var(0, ddof=1)
    fr = 1.0 / (Vd.mean(0) / ref ** 2 * T_R.mean())
    fa = 1.0 / (va / ref ** 2 * 2 * TA)
    d['diff'] = dict(rmc=Qd.mean(0).tolist(), analog=(as_.mean(0) - an.mean(0)).tolist(),
                     rmc_rel=(np.sqrt(Vd.mean(0)) / ref).tolist(), analog_rel=(np.sqrt(va) / ref).tolist(),
                     z=((Qd.mean(0) - (as_.mean(0) - an.mean(0))) /
                        np.sqrt(Vd.mean(0) / len(Qd) + an.var(0, ddof=1) / len(an) + as_.var(0, ddof=1) / len(as_))).tolist(),
                     fom_ratio=(fr / fa).tolist())
    out['rings'][lab] = d
json.dump(out, open(f'{dana.HERE}/{lat}/rings.json', 'w'), indent=1)
print('ring edges', np.round(edges, 4), 'regions per ring', out['n_regions'])
for lab, d in out['rings'].items():
    e = d['diff']
    print(f"{lab:8s} diff: rel change rmc " + ' '.join(f'{100 * x / y:+.2f}%' for x, y in zip(e['rmc'], d['node']['rmc']))
          + ' analog ' + ' '.join(f'{100 * x / y:+.2f}%' for x, y in zip(e['analog'], d['node']['rmc']))
          + ' | z ' + ' '.join(f'{x:+.1f}' for x in e['z']) + ' | fom ' + ' '.join(f'{x:.1f}' for x in e['fom_ratio']))
    for st in ('node', 'step'):
        e = d[st]
        print(f"{lab:8s} {st}: rmc/analog-1 (%) " + ' '.join(f'{100 * (x / y - 1):+.2f}' for x, y in zip(e['rmc'], e['analog']))
              + ' | z ' + ' '.join(f'{x:+.1f}' for x in e['z']) + ' | shape ' +
              ' '.join(f'{x / e["rmc"][-1]:.3f}' for x in e['rmc']) + ' | fom ' + ' '.join(f'{x:.2f}' for x in e['fom_ratio']))
