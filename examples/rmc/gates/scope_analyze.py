"""Round 23 (scoping campaign): one table for any set of RMC configurations against an analog reference.

    python gates/scope_analyze.py TQ_DIR TAG [TAG ...] --analog DIR [--analog-glob 'an_n1m_s*.json'] [--law]

TAG selects the runs TQ_DIR/<TAG>c<i>.json (campaign/hpc/scope_runs.sh names them <lattice>[R][x]_<config>). Per
configuration, with no outside information (no control lanes, no whole-fuel control):

  W_I       the injection's absolute weight per neutron produced (before any null addition), and W_I,eff with it
  W_B       the population's absolute weight after cancellation, per neutron produced; m = W_B / W_I,eff and the
            removed fraction it implies for alternate-generation reweighting, f = 2 / (m + 1)
  t/gen     active seconds per generation
  whole     U-238 capture of the whole fuel: relative variance per generation (replica variance x generations),
            its bank part's share (the B term's own replica variance), FOM / analog, and the mean's offset from
            analog in standard errors and per cent
  region    the same per region, median over regions (FOM / analog as the ratio of the median relvar x time, the
            regions paired by rank of capture share as in region_compare.py)
  k         the run's k (const-balance k_final where logged) against analog's

With --law: the variance law over the configurations that carry a null injection (and the base, eta 0): least
squares of log V on log W_I,eff for the whole fuel, the median region and the bank part, i.e. the exponent p of
V ~ W^p. The null addition has the injection's own phase-space shape, so p measures how the bank's noise grows with
injected weight of that shape; whether a lower weight from a better field follows the same law is the
extrapolation the decision rests on, and the report says so.
"""
import argparse
import glob
import json
import os
import re

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('tq')
ap.add_argument('tags', nargs='+')
ap.add_argument('--analog', required=True)
ap.add_argument('--analog-glob', default='an_n1m_s*.json')
ap.add_argument('--law', action='store_true')
a = ap.parse_args()


def load_rmc(p):
    j = json.load(open(p))
    rep = j['replicas'][0]
    q = rep.get('ray_qoi')
    if not q or 'F_gen' not in q:
        return None
    F = np.array(q['F_gen'], float)
    T = len(F)
    B = np.array(q['B_gen'], float)[-T:]
    Ll = np.array(q['Ll_gen'], float)
    Dl = np.array(q['Dl_gen'], float)
    M = min(T, len(Ll), len(Dl), len(B))
    F, B, Ll, Dl = F[-M:], B[-M:], Ll[-M:], Dl[-M:]
    X = B + Ll + Dl                                           # [gen, region] per neutron produced
    rows = rep['rows'][-M:]
    f = np.array([r['f'] for r in rows], float)
    eta = float(np.mean([r.get('null', {}).get('eta', 0.0) for r in rows]))
    WI = np.array([r.get('W_inj', np.nan) for r in rows], float) / f
    WB = np.array([r['W_abs'] for r in rows], float) / f
    cb = rep.get('const_balance') or {}
    k = cb.get('k_final', float(np.mean([r['k'] for r in rows])))
    return dict(Rr=(X * F[:, None]).sum(0) / F.sum(), Rw=float((X.sum(1) * F).sum() / F.sum()),
                Bw=float((B.sum(1) * F).sum() / F.sum()), T=M, t=float(sum(r['time'] for r in rows)),
                WI=float(np.nanmean(WI)), WIe=float(np.nanmean(WI)) * (1 + 2 * eta), WB=float(np.mean(WB)),
                eta=eta, k=float(k))


A = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(a.analog, a.analog_glob)))]
if not A:
    raise SystemExit(f'no analog files {a.analog_glob} in {a.analog}')
aRr = np.array([r['u238_ng_mesh'] for r in A])
aRw = np.array([sum(r['u238_ng']) for r in A])
aT = A[0]['batches'] - A[0]['inactive']
at = float(np.mean([r['time_active'] for r in A]))
keep = aRr.mean(0) > 1e-3 * aRr.mean(0).max()
a_rv = np.sort(aRr[:, keep].var(0, ddof=1) / aRr[:, keep].mean(0) ** 2)    # per run, sorted
a_rvw = aRw.var(ddof=1) / aRw.mean() ** 2
ak = np.array([r['k'] for r in A])
print(f'analog: {len(A)} replicas ({a.analog_glob}), {aT} active batches, {at:.0f} s active; whole relvar per run '
      f'{a_rvw:.3e}, k {ak.mean():.5f} +- {1e5 * ak.std(ddof=1) / np.sqrt(len(ak)):.1f} pcm')
hdr = (f"{'config':22s} {'reps':>4s} {'gens':>4s} {'W_I':>6s} {'W_I,eff':>7s} {'W_B':>6s} {'m':>5s} {'f':>5s} "
       f"{'t/gen':>6s} | {'whole rv/gen':>12s} {'bank%':>5s} {'FOM/an':>6s} {'off sd':>6s} {'off %':>6s} | "
       f"{'region rv/gen':>13s} {'FOM/an':>6s} | {'dk pcm':>7s}")
print(hdr)
law = []
for tag in a.tags:
    runs = []
    for p in sorted(glob.glob(os.path.join(a.tq, f'{tag}c*.json'))):
        if not re.match(re.escape(tag) + r'c\d+\.json$', os.path.basename(p)):
            continue
        try:
            d = load_rmc(p)
        except Exception as e:
            print(f'  skip {p}: {e!r}')
            continue
        if d is not None:
            runs.append(d)
    if runs:
        # runs shorter than the configuration's majority (a smoke run) would truncate every series
        Tm = int(np.median([r['T'] for r in runs]))
        short = [r for r in runs if r['T'] < Tm]
        if short:
            print(f'  {tag}: dropped {len(short)} run(s) shorter than {Tm} generations')
        runs = [r for r in runs if r['T'] >= Tm]
    if len(runs) < 2:
        print(f'{tag:22s} {len(runs):4d} runs: too few')
        continue
    T = min(r['T'] for r in runs)
    t = float(np.mean([r['t'] for r in runs]))
    Rw = np.array([r['Rw'] for r in runs])
    Bw = np.array([r['Bw'] for r in runs])
    Rr = np.array([r['Rr'] for r in runs])
    kp = Rr.mean(0) > 1e-3 * Rr.mean(0).max()
    rv_r = np.sort(Rr[:, kp].var(0, ddof=1) / Rr[:, kp].mean(0) ** 2)
    rvw = Rw.var(ddof=1) / Rw.mean() ** 2
    bank_share = Bw.var(ddof=1) / Rw.var(ddof=1)
    fom_w = (a_rvw * at) / (rvw * t)
    fom_r = (np.median(a_rv) * at) / (np.median(rv_r) * t)
    se = np.sqrt(Rw.var(ddof=1) / len(Rw) + aRw.var(ddof=1) / len(aRw))
    off = Rw.mean() - aRw.mean()
    k = np.array([r['k'] for r in runs])
    m = np.mean([r['WB'] for r in runs]) / np.mean([r['WIe'] for r in runs])
    WI, WIe = np.mean([r['WI'] for r in runs]), np.mean([r['WIe'] for r in runs])
    print(f"{tag:22s} {len(runs):4d} {T:4d} {WI:6.3f} {WIe:7.3f} {np.mean([r['WB'] for r in runs]):6.2f} {m:5.2f} "
          f"{2 / (m + 1):5.3f} {t / T:6.1f} | {rvw * T:12.3e} {100 * bank_share:5.0f} {fom_w:6.2f} {off / se:+6.2f} "
          f"{100 * off / aRw.mean():+6.2f} | {np.median(rv_r) * T:13.3e} {fom_r:6.2f} | {1e5 * (k.mean() - ak.mean()):+7.1f}")
    print(f"{'':22s} k: RMC {k.mean():.5f} +- {1e5 * k.std(ddof=1) / np.sqrt(len(k)):.1f} pcm (replica spread "
          f"{1e5 * k.std(ddof=1):.1f}), analog {ak.mean():.5f} +- {1e5 * ak.std(ddof=1) / np.sqrt(len(ak)):.1f}; "
          f"difference {(k.mean() - ak.mean()) / np.sqrt(k.var(ddof=1) / len(k) + ak.var(ddof=1) / len(ak)):+.2f} sd")
    law.append(dict(tag=tag, eta=float(np.mean([r['eta'] for r in runs])), W=WIe, vw=rvw * T, vr=np.median(rv_r) * T,
                    vb=Bw.var(ddof=1) / Rw.mean() ** 2 * T, n=len(runs)))
if a.law:
    L = [x for x in law if x['eta'] >= 0]
    if len(L) >= 3:
        W = np.log([x['W'] for x in L])
        print('\nvariance law over the null-injection ladder, V ~ W_I,eff^p (W_I,eff = (1 + 2 eta) W_I):')
        for key, name in (('vw', 'whole fuel'), ('vr', 'median region'), ('vb', 'bank part (whole)')):
            y = np.log([x[key] for x in L])
            # replica-variance estimates carry relative noise sqrt(2/(n-1)); weight the fit accordingly
            wts = np.array([(x['n'] - 1) / 2 for x in L])
            Xd = np.c_[np.ones_like(W), W]
            cov = np.linalg.inv(Xd.T @ (wts[:, None] * Xd))
            beta = cov @ Xd.T @ (wts * y)
            print(f'  {name:18s} p = {beta[1]:.2f} +- {np.sqrt(cov[1, 1]):.2f}   '
                  + '  '.join(f"eta {x['eta']:.2f}: {x[key]:.3e}" for x in L))
        print('  extrapolation to a field with W_I x 0.34 (the collision-consistent ceiling): variance x '
              + ', '.join(f'{0.34 ** pp:.2f} (p={pp})' for pp in (1.0, 1.5, 2.0)))
