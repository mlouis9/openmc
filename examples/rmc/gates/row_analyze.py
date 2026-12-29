"""Lattice scaling study, residual Monte Carlo half (round 22): replicas of rows of n pins (stage8.py --row n,
row.py) against the analog rows (gates/lattice_analyze.py).

    python gates/row_analyze.py TQ_DIR [--analog DIR] [--configs row1 row16 row16r ...]

Every run of configuration <cfg> is TQ_DIR/<cfg>c<i>.json. Per pin p and generation n the rate (U-238 capture per
neutron produced, per-pin units) is

    y_n,p = sum_fuel (Ll + Dl)_n + Bpin_n,p          (Ll, Dl: the QOI lanes' low and difference parts with the cone
                                                     and P1 first flights, shared by every pin; Bpin = n B_p plus the
                                                     bank parts not tallied per pin)

and the run's estimate R_p = sum_n y_n,p F_n / sum_n F_n, with no outside information (no geometric control lanes
and no whole-fuel control: both would act on the shared part alike). Per configuration:

  bias     (mean over replicas and pins of R_p) / (the pin cell's mean, row1) - 1, with its standard error
  spread   the pins' replica-mean spread against what the replicas' noise explains (chi^2 per degree of freedom):
           a tilt or a pin-dependent bias of the row shows here
  v_rep    the run estimate's relative variance per pin from the replicas (pooled over pins), times the active time
  v_naive  the same from each run's generation series as if generations were independent
  infl     v_rep / v_naive: what the bank's inter-generation correlation in the row does to a pin's rate
  DR       lag-2 / lag-1 autocovariance of the first cosine mode of the pins' bank parts (as for analog)
  FOM/pin  1 / (relvar of R_p x t_pin) with t_pin = the active time per pin (all of the time over n: the
           shared field's work counted once for the row) and, conservatively, t_pin* = the field's part undivided
           plus the bank's part over n (as if every pin needed its own field, as distinct pins would)
  vs analog: the ratio to analog's FOM per pin at the same n (lattice_analyze.py's definition and units:
           relative variance x active time per pin)
"""
import argparse
import glob
import json
import os
import re
from collections import defaultdict

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('tq')
ap.add_argument('--analog', default=None, help='directory of the analog rows (lat_n<N>_s<seed>.json)')
ap.add_argument('--configs', nargs='*', default=None)
ap.add_argument('--pin-ref', default='row1', help='configuration of the single pin (the reference for the bias)')
a = ap.parse_args()


def load(path):
    j = json.load(open(path))
    rep = j['replicas'][0]
    q = rep.get('ray_qoi')
    if not q or 'F_gen' not in q:
        return None
    F = np.array(q['F_gen'], float)
    N = len(F)
    Ll = np.array(q['Ll_gen'], float).sum(1)
    Dl = np.array(q['Dl_gen'], float).sum(1)
    M = min(N, len(Ll), len(Dl))
    F, shared = F[-M:], (Ll[-M:] + Dl[-M:])
    if 'B_pin_whole_gen' in q:
        Bp = np.array(q['B_pin_whole_gen'], float)[-M:]
    else:
        Bp = np.array(q['B_gen'], float).sum(1)[-M:, None]
    rows = rep['rows']
    act = rows[-M:]
    t_tot = float(sum(r['time'] for r in act))
    t_bank = float(sum(r.get('time_flights', 0.0) + r.get('time_cancel', 0.0) for r in act))
    return dict(F=F, shared=shared, Bp=Bp, y=shared[:, None] + Bp, t=t_tot, t_bank=t_bank,
                k=float(np.mean([r['k'] for r in act])),
                rb=[r.get('row', {}).get('rebalance') for r in act])


def first_mode_dr(Bp):
    n = Bp.shape[1]
    if n < 2:
        return np.nan
    cw = np.cos(np.pi * (np.arange(n) + 0.5) / n)
    x = (Bp * cw).sum(1)
    x = x - x.mean()
    c1, c2 = (x[1:] * x[:-1]).mean(), (x[2:] * x[:-2]).mean()
    return float(c2 / c1) if c1 > 0 else np.nan


runs = defaultdict(list)
for p in glob.glob(os.path.join(a.tq, 'row*c*.json')):
    m = re.match(r'(row\d+r?z?x?(?:B[bhij]+)?)c(\d+)\.json$', os.path.basename(p))
    if not m or (a.configs and m.group(1) not in a.configs):
        continue
    try:
        d = load(p)
    except Exception as e:
        print(f'skip {p}: {e!r}')
        continue
    if d is not None:
        runs[m.group(1)].append(d)

analog = {}
if a.analog:
    for p in glob.glob(os.path.join(a.analog, 'lat_n*_s*.json')):
        n = int(re.search(r'lat_n(\d+)_s', os.path.basename(p)).group(1))
        analog.setdefault(n, []).append(json.load(open(p)))


def analog_fom(n):
    rs = analog.get(n)
    if not rs:
        return None
    F = [np.array(r['F_batch']) for r in rs]
    C = [np.array(r['C_batch']) for r in rs]
    T = min(f.shape[0] for f in F)
    R = np.array([c[:T].sum(0) / f[:T].sum() for f, c in zip(F, C)])
    v = float(np.mean(R.var(0, ddof=1) / R.mean(0) ** 2))        # pooled over pins
    t = float(np.mean([r['time_active'] for r in rs]))
    return 1.0 / (v * t / n)


ref = None
if a.pin_ref in runs:
    ref = float(np.mean([(r['y'][:, 0] * r['F']).sum() / r['F'].sum() for r in runs[a.pin_ref]]))
key = lambda c: (int(re.search(r'\d+', c).group()), c)
print(f"{'config':>8s} {'reps':>4s} {'n':>4s} {'gens':>5s} {'bias%':>8s} {'+-':>6s} {'chi2/dof':>8s} {'DR':>6s} "
      f"{'v_rep':>9s} {'v_naive':>9s} {'infl':>6s} {'t/gen':>7s} {'FOM/pin':>9s} {'FOM*/pin':>9s} {'vs analog':>9s} "
      f"{'vs analog*':>10s}")
for cfg in sorted(runs, key=key):
    rs = runs[cfg]
    n = rs[0]['Bp'].shape[1]
    M = min(len(r['F']) for r in rs)
    R = np.array([(r['y'][-M:] * r['F'][-M:, None]).sum(0) / r['F'][-M:].sum() for r in rs])   # [rep, pin]
    mu = R.mean()
    relvar = float(np.mean(R.var(0, ddof=1))) / mu ** 2 if len(rs) > 1 else np.nan   # per pin, pooled
    # naive: generation series as independent
    vn = np.mean([np.mean(r['y'][-M:].var(0, ddof=1)) / mu ** 2 / M for r in rs])
    infl = relvar / vn
    t = float(np.mean([r['t'] for r in rs]))
    tb = float(np.mean([r['t_bank'] for r in rs]))
    fom = 1.0 / (relvar * t / n)
    fom_c = 1.0 / (relvar * ((t - tb) + tb / n))
    # pins' spread of replica means against the replicas' noise
    pm = R.mean(0)
    chi = float(((pm - pm.mean()) ** 2).sum() / (np.mean(R.var(0, ddof=1)) / len(rs)) / max(n - 1, 1)) if n > 1 else np.nan
    se = float(R.mean(1).std(ddof=1) / np.sqrt(len(rs))) if len(rs) > 1 else np.nan
    bias = (mu / ref - 1) * 100 if ref else np.nan
    dr = float(np.nanmedian([first_mode_dr(r['Bp'][-M:]) for r in rs]))
    af = analog_fom(n)
    print(f"{cfg:>8s} {len(rs):4d} {n:4d} {M:5d} {bias:8.3f} {100 * se / mu:6.3f} {chi:8.2f} {dr:6.3f} "
          f"{relvar * t:9.3e} {vn * t:9.3e} {infl:6.2f} {t / M:7.1f} {fom:9.3g} {fom_c:9.3g} "
          f"{(fom / af if af else np.nan):9.3f} {(fom_c / af if af else np.nan):10.3f}")
    rb = [x for r in rs for x in r['rb'] if x]
    if rb:
        print(f"         rebalance: mean shift {np.mean([x['rel_shift'] for x in rb]):.4f} of |W|, "
              f"max alpha {max(x['alpha_max'] for x in rb):.3f}, clipped cells {sum(x['clipped'] for x in rb)}")
if analog:
    print('analog FOM per pin: ' + ', '.join(f'n={n}: {analog_fom(n):.4g}' for n in sorted(analog)))
