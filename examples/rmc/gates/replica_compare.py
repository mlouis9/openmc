"""Replica comparison of ray-QOI configurations (patch 0104).

    python gates/replica_compare.py NAME=RUN1.json,RUN2.json,... [NAME2=...] [--analog DIR]

For each configuration: the plain lane estimator of every replica (gates/ql_plain.py), the
mean against analog, the replica sample variance converted to a per-generation relative
variance (times the active generations), its 95% interval from the chi-square law, the mean
of the replicas' own batch-means estimates, the cost per generation, and the FOM against
analog with its interval. Two configurations are compared by the F ratio of their sample
variances with its 95% interval."""
import argparse
import json
import subprocess
import sys

import numpy as np
from scipy import stats

ap = argparse.ArgumentParser()
ap.add_argument('configs', nargs='+')
ap.add_argument('--analog', default=None)
a = ap.parse_args()


def ql(path):
    cmd = [sys.executable, '/home/claude/ommc/examples/rmc/gates/ql_plain.py', path]
    if a.analog:
        cmd += ['--analog', a.analog]
    t = subprocess.run(cmd, capture_output=True, text=True).stdout
    return json.loads(t[t.index('{'):])


res = {}
for c in a.configs:
    name, files = c.split('=', 1)
    rows = [ql(f) for f in files.split(',')]
    R = np.array([r['lane']['R'] for r in rows])
    n = len(R)
    N = np.mean([r.get('n_active', 120) for r in rows])
    tg = np.mean([r['t_gen'] for r in rows])
    an = rows[0]['analog']
    v = R.var(ddof=1) / R.mean() ** 2 * N
    lo, hi = v * (n - 1) / stats.chi2.ppf(0.975, n - 1), v * (n - 1) / stats.chi2.ppf(0.025, n - 1)
    fom = an['relvar'] * an['t_active'] / (v * tg)
    se_mean = R.std(ddof=1) / np.sqrt(n)
    res[name] = dict(n=n, R=R.tolist(), mean=R.mean(), se_mean=se_mean,
                     dev_sigma=(R.mean() - an['R']) / np.hypot(se_mean, an['R_se']), var_gen=v, var_lo=lo, var_hi=hi,
                     bm_mean=float(np.mean([r['lane']['var']['best'] for r in rows])),
                     bm_se=float(np.std([r['lane']['var']['best'] for r in rows], ddof=1) / np.sqrt(n)), t_gen=tg, fom=fom,
                     fom_lo=an['relvar'] * an['t_active'] / (hi * tg), fom_hi=an['relvar'] * an['t_active'] / (lo * tg))
    r = res[name]
    print(f'{name:10s} n={n} mean {r["mean"]:.6f} +- {se_mean:.1e} ({r["dev_sigma"]:+.2f} sigma vs analog) '
          f'var/gen {v:.3g} [{lo:.3g}, {hi:.3g}] bm {r["bm_mean"]:.3g} +- {r["bm_se"]:.2g} t_gen {tg:.1f} '
          f'FOM {fom:.3f} [{r["fom_lo"]:.3f}, {r["fom_hi"]:.3f}]')
names = list(res)
for i in range(len(names)):
    for j in range(i + 1, len(names)):
        x, y = res[names[i]], res[names[j]]
        F = x['var_gen'] / y['var_gen']
        d1, d2 = x['n'] - 1, y['n'] - 1
        b = x['bm_mean'] / y['bm_mean']
        bse = b * np.hypot(x['bm_se'] / x['bm_mean'], y['bm_se'] / y['bm_mean'])
        print(f'{names[i]} / {names[j]}: replica variance ratio {F:.2f} [{F / stats.f.ppf(0.975, d1, d2):.2f}, '
              f'{F / stats.f.ppf(0.025, d1, d2):.2f}]; pooled batch-means ratio {b:.2f} +- {bse:.2f}')
json.dump(res, open('/tmp/replica_compare.json', 'w'), indent=1)
