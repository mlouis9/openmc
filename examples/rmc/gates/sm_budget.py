"""Second-moment budget of the production pin-shape estimator (patch 0095).

    python gates/sm_budget.py RUN[.json] [--lags 8] [--out budget.json]

Reads the per-generation importance sums diag['sm'] written by a run with
--sm-importance (driver.generation) and the pin tally's per-generation parts
L_n, D_n, B_n. With M(X) = sum_i w_i g(z_i) the population's deflated future
regional tally (sm_importance.py) and P = (I - S 1^T) / Ybar the linearized
shape map, every generation's contribution to the shape splits into

    amplitude  P L_n                     the field's low-order part at amplitude a_n
    rays       P D_n                     the rays' difference term (with the cone's constants)
    inj:c      P M(injection, class c)   add-back, ray sites, placed tables, other
    flight     P [B_n + M(children) - M(bank)]
    cancel     P [M(after reweighting) - M(injection) - M(children)]
    scale      P [M(after normalization) - M(after reweighting)]
    comb       P [M(combed) - M(after normalization)]

whose sum is P [L_n + D_n + B_n] + P [M(bank_{n+1}) - M(bank_n)], so that the
run's shape is the sum of the components exactly, up to the boundary term of
the first and last banks. If g were the exact importance, the components
would be martingale differences, uncorrelated across generations and across
the steps of a generation, and the asymptotic variance of the shape (the
per-generation variance times the integrated autocorrelation time) would be
the sum of their variances. The script reports, per component and averaged
over the pins in relative units: its variance, its covariances with the
other components of the same generation, and the sum of its covariances at
lags 1..L with every component (the part of the asymptotic variance that the
orthogonality misses), and it compares the total with the asymptotic variance
measured directly from the pin tally (Sokal tau, as gates/pin_fom.py)."""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(1, '/home/claude/vwork/r9')
from noise import tau_int  # noqa: E402

COMP = ['amplitude', 'rays', 'inj:addback', 'inj:rays', 'inj:placed', 'inj:other',
        'flight', 'cancel', 'scale', 'comb']


def load(path):
    base = path[:-5] if path.endswith('.json') else path
    if os.path.exists(base + '.json'):
        r = json.load(open(base + '.json'))['replicas'][0]
        return r['rows'], r['ray_qoi']
    rows = [json.loads(l) for l in open(base + '.rows.jsonl')]
    return rows, json.load(open(base + '.qoi.json'))


def vec(d, key):
    return np.asarray(d[key], float)


def components(rows, q, sfx=''):
    F = np.asarray(q['F_gen'], float)
    L = np.asarray(q['L_gen'], float) * F[:, None]
    D = np.asarray(q['D_gen'], float) * F[:, None]
    B = np.asarray(q['B_gen'], float) * F[:, None]
    sm_rows = [r for r in rows if r.get('sm')]
    tally = np.array([vec(r['sm'], 'flight_tally') for r in sm_rows])
    # align the pin tally's active generations with the rows by the bank tally itself
    n = len(F)
    best, off = np.inf, None
    for o in range(len(sm_rows) - n + 1):
        e = np.abs(tally[o:o + n] - B).max() / max(np.abs(B).max(), 1e-300)
        if e < best:
            best, off = e, o
    rows_a = sm_rows[off:off + n]
    x = {c: np.zeros_like(B) for c in COMP}
    chk = np.zeros(n)
    for i, r in enumerate(rows_a):
        s = r['sm']
        inj, bank, ch = s['inj'], s['bank'], s['children']
        x['amplitude'][i] = L[i]
        x['rays'][i] = D[i]
        A_ = 'all' + sfx
        for c in ('addback', 'rays', 'placed', 'other'):
            x['inj:' + c][i] = vec(inj, c + sfx) if (c + sfx) in inj else 0.0
        x['flight'][i] = B[i] + vec(ch, A_) - vec(bank, A_)
        x['cancel'][i] = vec(s['cancelled'], A_) - vec(inj, A_) - vec(ch, A_)
        x['scale'][i] = vec(s['scaled'], A_) - vec(s['cancelled'], A_)
        x['comb'][i] = vec(s['combed'], A_) - vec(s['scaled'], A_)
        if i + 1 < n:
            nb = vec(rows_a[i + 1]['sm']['bank'], A_)
            chk[i] = np.abs(nb - vec(s['combed'], A_)).max() / max(np.abs(nb).max(), 1e-300)
    iid = {}
    for c in ('addback', 'rays', 'placed', 'other'):
        if all((c + '_iid2' + sfx) in r['sm']['inj'] for r in rows_a):
            iid['inj:' + c] = np.array([vec(r['sm']['inj'], c + '_iid2' + sfx) for r in rows_a])
    x['_bank'] = np.array([vec(r['sm']['bank'], 'all' + sfx) for r in rows_a])
    x['_d'] = np.array([r['a_s'] - r['b_s'] for r in rows_a])
    return x, L + D + B, dict(align_offset=off, align_err=float(best), bank_chain_err=float(chk.max()), iid=iid)


GROUPS = {'injection': ['inj:addback', 'inj:rays', 'inj:placed', 'inj:other'],
          'bank step (flight + cancel + scale)': ['flight', 'cancel', 'scale'],
          'flight + cancel': ['flight', 'cancel']}


def budget(x, Y, lags=8, iid=None, xb=None):
    n, Q = Y.shape
    S = Y.sum(0) / Y.sum()
    Ybar = Y.sum(1).mean()
    P = (np.eye(Q) - np.outer(S, np.ones(Q))) / Ybar
    rel = {c: (x[c] @ P.T) / S for c in COMP}                     # relative shape units
    # with two independent half-tables, covariances are taken between the increments booked
    # with table a and those booked with table b, which removes the tables' own noise
    relb = rel if xb is None else {c: (xb[c] @ P.T) / S for c in COMP}
    u = (Y / Y.sum(1, keepdims=True)) / (Y / Y.sum(1, keepdims=True)).mean(0) - 1.0
    # measured asymptotic variance per pin: per-generation variance times Sokal tau
    tau = np.array([max(1.0, tau_int(u[:, j])) for j in range(Q)])
    v_meas = u.var(0, ddof=1) * tau
    nb = 10 if n >= 50 else max(2, n // 5)
    bm = u[: (n // nb) * nb].reshape(nb, -1, Q).mean(1)
    v_bm = bm.var(0, ddof=1) * (n // nb)
    Z = sum(rel[c] for c in COMP)
    Zb = sum(relb[c] for c in COMP)
    def cv(a_, b_):
        return 0.5 * (np.cov(a_[0], b_[1])[0, 1] + np.cov(a_[1], b_[0])[0, 1])
    # same-generation covariance matrix of the components, averaged over pins
    C0 = np.zeros((len(COMP), len(COMP)))
    for a, ca in enumerate(COMP):
        for b, cb in enumerate(COMP):
            C0[a, b] = np.mean([cv((rel[ca][:, j], relb[ca][:, j]), (rel[cb][:, j], relb[cb][:, j])) for j in range(Q)])
    # cross-generation covariances: sum over lags 1..L of Cov(c_n, Z_{n+l}) + Cov(Z_n, c_{n+l})
    def lagcov(a, b, l):
        # a, b: (table a, table b) pairs; covariance of a at n with b at n + l, across tables
        if l >= n - 2:
            return 0.0
        return np.mean([0.5 * (np.cov(a[0][:-l, j], b[1][l:, j])[0, 1] + np.cov(a[1][:-l, j], b[0][l:, j])[0, 1])
                        for j in range(Q)])
    lag = {c: float(sum(lagcov((rel[c], relb[c]), (Z, Zb), l) + lagcov((Z, Zb), (rel[c], relb[c]), l)
                        for l in range(1, lags + 1)) / 2.0) for c in COMP}
    tauZ = np.array([tau_int(Z[:, j]) for j in range(Q)])
    total_same = float(np.mean([cv((Z[:, j], Zb[:, j]), (Z[:, j], Zb[:, j])) for j in range(Q)]))
    out = dict(n=n, Q=Q, mean_measured=float(v_meas.mean()), mean_batch_means=float(v_bm.mean()),
               tau_pins=float(tau.mean()), s_per_gen=float(np.sqrt(u.var(0, ddof=1).mean())),
               total_same_gen=total_same, two_tables=xb is not None, total_lags=float(sum(lag.values())),
               tau_of_increments=float(tauZ.mean()),
               telescoping=float(np.abs((Z - u).mean(0)).max()),
               components={c: dict(var=float(C0[a, a]), cov_same_gen=float(C0[a].sum() - C0[a, a]),
                                   lags=lag[c], mean=float(np.mean(np.abs(rel[c].mean(0)))))
                           for a, c in enumerate(COMP)},
               C0=C0.tolist(), comp=COMP)
    # Bellman slope: regression of the flight increment (table b) on the bank's importance
    # (table a), in relative shape units; 0 for the exact importance, -1 if none of the
    # bank's predicted future is realized
    Mb_a = (x['_bank'] @ P.T) / S
    sl = [np.cov(Mb_a[:, j], relb['flight'][:, j])[0, 1] / max(Mb_a[:, j].var(ddof=1), 1e-300) for j in range(Q)]
    out['bellman_slope'] = float(np.median(sl))
    # amplitude channel: the part of every component linear in d_n = a_n - b_n (the residual
    # carries (a - b) times the field's emission, and d_{n+1} is set by generation n's
    # normalization); coefficients fitted on table a, applied to both tables
    d = x['_d']
    dc = d - d.mean()
    rho = float(np.corrcoef(d[:-1], d[1:])[0, 1])
    cs = np.cumsum(dc)
    beta = {c: np.array([np.polyfit(d, rel[c][:, j], 1)[0] for j in range(Q)]) for c in COMP}
    betab = {c: np.array([np.polyfit(d, relb[c][:, j], 1)[0] for j in range(Q)]) for c in COMP}
    E_a = {c: rel[c] - np.outer(dc, beta[c]) for c in COMP}
    E_b = {c: relb[c] - np.outer(dc, betab[c]) for c in COMP}
    W_a, W_b = sum(E_a.values()), sum(E_b.values())
    wt = float(np.mean([cv((W_a[:, j], W_b[:, j]), (W_a[:, j], W_b[:, j])) for j in range(Q)]))
    wl = [float(lagcov((W_a, W_b), (W_a, W_b), l)) for l in range(1, lags + 1)]
    out['white'] = dict(total_same_gen=wt, lag_covs=wl, asymptotic=wt + 2 * sum(wl),
                        components={c: float(np.mean([cv((E_a[c][:, j], E_b[c][:, j]), (E_a[c][:, j], E_b[c][:, j]))
                                                      for j in range(Q)])) for c in COMP})
    ba, bb = sum(beta.values()), sum(betab.values())
    out['amplitude_channel'] = dict(per_gen=float(np.mean(ba * bb) * dc.var(ddof=1)), rho1=rho,
                                    partial_sum_max=float(np.abs(cs).max()), random_walk_scale=float(d.std() * np.sqrt(n)))
    out['groups'] = {g: float(sum(C0[COMP.index(a), COMP.index(b)] for a in cs for b in cs)) for g, cs in GROUPS.items()}
    if iid:
        # independent-draw prediction of each injection class: sum of squared per-particle
        # contributions (table S, Ybar) less the square of the class total over its count
        out['iid'] = {c: dict(between_gen=float(C0[COMP.index(c), COMP.index(c)]),
                              iid=float(np.mean(v.mean(0))))
                      for c, v in iid.items()}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run')
    ap.add_argument('--lags', type=int, default=8)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    rows, q = load(a.run)
    x, Y, info = components(rows, q)
    two = all('all_b' in r['sm']['bank'] for r in rows if r.get('sm'))
    xb = components(rows, q, '_b')[0] if two else None
    b = budget(x, Y, a.lags, info.pop('iid', None), xb)
    b.update(info)
    print(f"{os.path.basename(a.run)}: n {b['n']} gens, Q {b['Q']} pins, {'two half-tables' if two else 'one table'}, alignment error {info['align_err']:.1e}, "
          f"bank chain error {info['bank_chain_err']:.1e}")
    print(f"  measured asymptotic relative variance per generation (pins' mean): {b['mean_measured']:.4g} "
          f"(Sokal tau {b['tau_pins']:.2f}), batch means {b['mean_batch_means']:.4g}")
    tot = b['total_same_gen'] + 2 * b['total_lags']
    print(f"  budget: sum of components within the generation {b['total_same_gen']:.4g}, across generations "
          f"{2 * b['total_lags']:+.4g}, total {tot:.4g} (tau of the increments {b['tau_of_increments']:.2f})")
    print(f"  {'component':14s} {'variance':>11s} {'share':>7s} {'cov same gen':>13s} {'lags':>11s} {'|mean|':>9s}")
    for c in COMP:
        d = b['components'][c]
        print(f"  {c:14s} {d['var']:11.4g} {d['var'] / max(b['total_same_gen'], 1e-300):7.3f} "
              f"{d['cov_same_gen']:13.4g} {2 * d['lags']:11.4g} {d['mean']:9.3g}")
    w_ = b['white']
    am = b['amplitude_channel']
    print(f"  amplitude channel d = a - b: per-generation variance {am['per_gen']:.4g}, lag-1 autocorrelation {am['rho1']:+.3f}, "
          f"largest partial sum {am['partial_sum_max']:.3g} against {am['random_walk_scale']:.3g} for a random walk")
    print(f"  WHITE BUDGET (amplitude channel removed): per generation {w_['total_same_gen']:.4g}, lags 1..L "
          + ' '.join(f'{v_:+.1e}' for v_ in w_['lag_covs']) + f", asymptotic {w_['asymptotic']:.4g}")
    for c_, v_ in w_['components'].items():
        if abs(v_) > 1e-3 * abs(w_['total_same_gen']):
            print(f"     {c_:14s} {v_:11.4g}  share {v_ / w_['total_same_gen']:6.3f}")
    print(f"  Bellman slope of the flight increment on the bank's importance (median over pins): {b['bellman_slope']:+.3f}")
    for g, v in b['groups'].items():
        print(f"  group {g:38s} variance {v:11.4g} share {v / max(b['total_same_gen'], 1e-300):7.3f}")
    for c, d in b.get('iid', {}).items():
        print(f"  {c:14s} between generations {d['between_gen']:.4g}, independent-draw prediction {d['iid']:.4g}, "
              f"ratio {d['between_gen'] / max(d['iid'], 1e-300):.3f}")
    if a.out:
        json.dump(b, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
