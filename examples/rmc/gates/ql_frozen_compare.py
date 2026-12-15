"""Program S1: replicas with the frozen QOI-lane flux against the same replicas'
accumulated lane flux (paired: the lane low part is a tally only, so both
estimators share every particle of a run).

    python gates/ql_frozen_compare.py RUN1.json RUN2.json ... [--frozen QL.npz]

Per replica: R_frozen = sum(L_l^frozen + D_l + B) / sum f and R_acc with the
run's own accumulated lane flux. Reported: the replica variances per generation
(relative, times the active generations) with chi-square intervals, their ratio
(paired, with a bootstrap interval over replicas), the run-level lane offset of
the accumulated estimator (R_acc - R_frozen), the frozen file's own relative
error (common to every run that shares it, from batches of its generations),
and the FOM against the analog constants (guide 10e)."""
import os
import argparse
import json
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vr_analyze import load  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('runs', nargs='+')
ap.add_argument('--frozen', default=None)
ap.add_argument('--analog-R', type=float, default=0.351184)
ap.add_argument('--analog-R-se', type=float, default=6.9e-5)
ap.add_argument('--analog-relvar', type=float, default=6.13e-7)
ap.add_argument('--analog-t', type=float, default=160.0)
ap.add_argument('--out', default=None)
a = ap.parse_args()

rows = []
for path in a.runs:
    r = load(path)
    q = r['ray_qoi']
    assert q.get('ql_frozen'), f'{path}: not a --ql-frozen run'
    F = np.array(q['F_gen'])
    N = len(F)
    B = np.array(q['B_gen']).sum(1) * F
    Dl = np.array(q['Dl_gen']).sum(1)[-N:] * F
    Lf = np.array(q['Ll_gen']).sum(1)[-N:] * F
    La = np.array(q['Ll_acc_gen']).sum(1)[-N:] * F
    t = np.array([x['time'] for x in r['rows'][-N:]])
    rows.append(dict(run=path, N=N, R_frozen=float((Lf + Dl + B).sum() / F.sum()),
                     R_acc=float((La + Dl + B).sum() / F.sum()), t_gen=float(t.mean()),
                     Ll_frozen=float(Lf.sum() / F.sum()), Ll_acc=float(La.sum() / F.sum())))
n = len(rows)
N = np.mean([x['N'] for x in rows])
tg = np.mean([x['t_gen'] for x in rows])
out = dict(n=n, N_active=N, t_gen=tg, rows=rows)
for nm in ('R_frozen', 'R_acc'):
    R = np.array([x[nm] for x in rows])
    v = R.var(ddof=1) / R.mean() ** 2 * N
    lo, hi = v * (n - 1) / stats.chi2.ppf(0.975, n - 1), v * (n - 1) / stats.chi2.ppf(0.025, n - 1)
    fom = a.analog_relvar * a.analog_t / (v * tg)
    out[nm] = dict(mean=float(R.mean()), se=float(R.std(ddof=1) / np.sqrt(n)), var_gen=float(v), var_lo=float(lo),
                   var_hi=float(hi), fom=float(fom), fom_lo=float(a.analog_relvar * a.analog_t / (hi * tg)),
                   fom_hi=float(a.analog_relvar * a.analog_t / (lo * tg)),
                   dev_sigma=float((R.mean() - a.analog_R) / np.hypot(R.std(ddof=1) / np.sqrt(n), a.analog_R_se)))
Rf = np.array([x['R_frozen'] for x in rows])
Ra = np.array([x['R_acc'] for x in rows])
rng = np.random.default_rng(1)
bs = []
for _ in range(4000):
    i = rng.integers(0, n, n)
    if np.unique(i).size > 1:
        bs.append(Rf[i].var(ddof=1) / Ra[i].var(ddof=1))
out['ratio_frozen_over_acc'] = float(Rf.var(ddof=1) / Ra.var(ddof=1)) if n > 1 else None
out['ratio_bootstrap_95'] = [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))] if bs else None
off = (Ra - Rf) / Rf.mean()
out['lane_offset_rel_sd'] = float(off.std(ddof=1))
out['corr_offset_with_R_frozen'] = float(np.corrcoef(off, Rf)[0, 1]) if n > 2 else None
if a.frozen:
    d = np.load(a.frozen)
    if 'V' in d.files:
        SI, Lg, V, reg = d['SI_gen'], d['len_gen'], d['V'], np.asarray(d['regions']).reshape(-1)
        g = SI.shape[0]
        nb = 20
        m = (g // nb) * nb

        def lane_L(SIs, Ls):
            Ls = np.where(Ls > 0, Ls, np.inf)
            return float((4.0 * np.pi * V[None, :] * SIs / Ls[None, :])[:, reg].sum())

        tot = lane_L(SI.sum(0), Lg.sum(0))
        bl = np.array([lane_L(SI[b:b + m // nb].sum(0), Lg[b:b + m // nb].sum(0)) for b in range(0, m, m // nb)])
        out['frozen'] = dict(gens=int(g), L_unit=tot, rel_se=float(bl.std(ddof=1) / np.sqrt(nb) / bl.mean()),
                             build_time=float(d['time']))
js = json.dumps(out, indent=1)
if a.out:
    open(a.out, 'w').write(js)
for nm in ('R_frozen', 'R_acc'):
    e = out[nm]
    print(f'{nm:9s} mean {e["mean"]:.6f} +- {e["se"]:.1e} ({e["dev_sigma"]:+.2f} sigma vs analog) var/gen {e["var_gen"]:.3g} '
          f'[{e["var_lo"]:.3g}, {e["var_hi"]:.3g}] FOM {e["fom"]:.3f} [{e["fom_lo"]:.3f}, {e["fom_hi"]:.3f}]')
print(f'ratio frozen/acc {out["ratio_frozen_over_acc"]} bootstrap {out["ratio_bootstrap_95"]}; '
      f'lane offset sd {out["lane_offset_rel_sd"]:.2e} of R; t_gen {tg:.1f} s, n {n}, N {N:.0f}')
if 'frozen' in out:
    print(f'frozen file: {out["frozen"]}')
