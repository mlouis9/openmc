"""Per-region U-238 capture FOM of production RMC against analog (round 9).

Analog: replicas an_n1m_s*.json from campaign/hpc/analog_supercells.sh 1 ... --mesh (U-238 (n,gamma)
per neutron produced, by fuel bin of the 28 x 28 source-region mesh; production's fuel regions are
the same bins). RMC: HPC packs hpc_<CONFIG>.npz (summarize.py), regional R_r = sum_n F_n (B+L+D)_{n,r}
/ sum_n F_n per replica.

For each set, per region: relative variance per generation (replica variance x active generations /
mean^2), seconds per generation, FOM = 1 / (relvar x t). Reported: the whole-fuel values, the median
per-region relvar and its ratio to the whole (56 = independent regions at the median capture share),
the mean inter-region correlation, and the per-region FOM of each RMC set against analog, pairing
regions by rank of capture share (regions of similar share sit at similar radii) and also by median.

With --law LAW.npz (an iid pack of the same field as all the PACKs) each region is also controlled with the
whole-fuel exact injection control Z (gates/hpc_control.py): per region, the optimal coefficient on Z fitted
across replicas, controlled relvar = relvar (1 - corr(R_r, Z)^2) (a diagnostic: the coefficient's fit is not
held out). ANALOG_GLOB selects the analog files (default an_n1m_s*.json).

    python gates/region_compare.py ANALOG_DIR PACK.npz [PACK.npz ...] [--law LAW.npz]
"""
import glob
import json
import os
import sys

import numpy as np


def summary(name, Rr, Rw, T, t):
    keep = Rr.mean(0) > 1e-3 * Rr.mean(0).max()
    Rr = Rr[:, keep]
    rv = Rr.var(0, ddof=1) / Rr.mean(0) ** 2 * T
    rvt = Rw.var(ddof=1) / Rw.mean() ** 2 * T
    share = Rr.mean(0) / Rr.mean(0).sum()
    c = np.corrcoef(Rr.T)
    off = c[~np.eye(len(c), dtype=bool)].mean()
    print(f'{name:14s} n {len(Rw):3d}  regions {keep.sum():3d}  whole relvar/gen {rvt:.3e}  t/gen {t:7.2f} s  '
          f'per-region median {np.median(rv):.3e} (x{np.median(rv) / rvt:5.1f} the whole)  corr {off:+.2f}')
    return dict(share=share, rv=rv, rvt=rvt, t=t)


args = sys.argv[1:]
law = None
if '--law' in args:
    i = args.index('--law'); law = args[i + 1]; del args[i:i + 2]
if law:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import hpc_control as hc  # noqa: E402
    import impulse_control as ic  # noqa: E402
    import openloop_model as om  # noqa: E402
    MODEL = om.fit(hc.runs_of(law)[0])
A = sorted(glob.glob(os.path.join(args[0], os.environ.get('ANALOG_GLOB', 'an_n1m_s*.json'))))
rows = [json.load(open(p)) for p in A]
Ta = rows[0]['batches'] - rows[0]['inactive']
Rr = np.array([r['u238_ng_mesh'] for r in rows])
Rw = np.array([sum(r['u238_ng']) for r in rows])
ta = np.mean([r['time_active'] for r in rows]) / Ta
sets = {'analog': summary('analog', Rr, Rw, Ta, ta)}
for p in args[1:]:
    d = np.load(p, allow_pickle=True)
    F = d['F_gen']
    X = d['B_gen'] + d['Ll_gen'] + d['Dl_gen']
    T = F.shape[1]
    t = float(np.nanmean(d['t_gen'][:, -T:]))
    nm = os.path.basename(p)[4:-4]
    Rr_ = (X * F[:, :, None]).sum(1) / F.sum(1)[:, None]
    sets[nm] = summary(nm, Rr_, d['R'], T, t)
    if law:
        runs = hc.runs_of(p)[0]
        g = ic.impulse(MODEL, T=len(runs[0]['B']))
        Z = np.array([(g * ic.innovations(r, MODEL)['inj']).sum() for r in runs])
        keep = Rr_.mean(0) > 1e-3 * Rr_.mean(0).max()
        c = np.array([np.corrcoef(Rr_[:, j], Z)[0, 1] for j in np.where(keep)[0]])
        cw = np.corrcoef(d['R'], Z)[0, 1]
        s_ = dict(sets[nm]); s_['rv'] = s_['rv'] * (1 - c ** 2); s_['rvt'] = s_['rvt'] * (1 - cw ** 2)
        sets[nm + '+ctl'] = s_
        print(f'{"":14s} with the whole-fuel control: whole ratio {1 - cw ** 2:.3f}, per-region ratio median '
              f'{np.median(1 - c ** 2):.3f} [{np.quantile(1 - c ** 2, 0.1):.2f}, {np.quantile(1 - c ** 2, 0.9):.2f}]')
an = sets['analog']
fa = 1 / (an['rv'] * an['t'])
oa = np.argsort(an['share'])
print(f"\nFOM against analog            whole fuel   per region: median   by share rank: median  [10%, 90%]")
for nm, s in sets.items():
    if nm == 'analog':
        continue
    fr = 1 / (s['rv'] * s['t'])
    k = min(len(fr), len(fa))
    os_ = np.argsort(s['share'])
    ratio = fr[os_][-k:] / fa[oa][-k:]
    print(f"{nm:28s} {(an['rvt'] * an['t']) / (s['rvt'] * s['t']):10.3f} {np.median(fr) / np.median(fa):18.3f} "
          f"{np.median(ratio):20.3f}  [{np.quantile(ratio, 0.1):.2f}, {np.quantile(ratio, 0.9):.2f}]")
