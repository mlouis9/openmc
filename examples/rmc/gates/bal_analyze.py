"""Round 25: exact balancing and the smaller-residual oracle against production.

    python3 gates/bal_analyze.py --base A.npz [B.npz ...] -- TEST.npz [TEST.npz ...]

All files are hpc_<cfg>GF.npz hand-offs (summarize.py, then gcl_control.py). For U-238 capture per neutron produced:
relative variance of the run's value across replicas times the active generations, whole fuel and median region,
with the bank's and the difference term's shares; the ratio to the pooled production base (90% bootstrap interval);
seconds per generation; the figure of merit against plain analog; the shift of the mean against the base (not for
an oracle, whose mean is biased by construction). The predictions were written before the runs (29 December) from
the variance budget of gates/value_lab.py; an entry passes if its interval overlaps the predicted one."""
import argparse
import re

import numpy as np

# plain analog, one pin, 20000 histories per generation (an_n1ml12): relative variance per generation x seconds
ANALOG = dict(whole=1.747e-4 * 2.33, region=None)
# predicted variance ratio to production, whole fuel (low, high): low if the part of the base's variance that the
# budget does not account for scales with the coarse content, high if it does not
PRED = {'b': (0.84, 0.90), 'bh': (0.70, 0.82), 'bhi': (0.43, 0.62), 'bhj': (0.38, 0.58),
        'n_r30': (0.17, 0.27), 'n_r60': (0.43, 0.50), 'bhi_r30': (0.15, 0.21), 'bhi_r30_Z3_B30': (0.17, 0.26),
        'bh_B30': (0.75, 0.95), 'bhi_Z6_B50': (0.55, 0.80), 'bh_q': (0.66, 0.82),
        # round 26, the snapshot lanes: the difference term's 0.17 of production's variance removed (29 December)
        'n_s': (0.79, 0.87), 'bh_s': (0.53, 0.68), 'bhi_r30_Z3_B30_s': (0.03, 0.10)}


def load(p):
    d = np.load(p, allow_pickle=True)
    F = d['F_gen'].astype(float)
    T = F.shape[1]
    parts = {k: (d[k].astype(float) * F[:, :, None]).sum(1) / F.sum(1)[:, None] for k in ('B_gen', 'Dl_gen', 'Ll_gen')}
    kn = d['k'].astype(float) if 'k' in d.files else np.full((len(F), 1), np.nan)
    # the difference term's draws are independent between generations, so its variance is read within the runs
    vD = (d['Dl_gen'].astype(float).sum(2)).var(1, ddof=1).mean()
    return dict(vD=vD, R=sum(parts.values()), B=parts['B_gen'], D=parts['Dl_gen'], T=T, n=len(F),
                t=float(np.nanmean(d['t_gen'][:, -T:])) if 't_gen' in d.files else np.nan,
                k=kn.reshape(len(F), -1)[:, -T:].mean(1))


def rv(x, m, T):
    return x.var(0, ddof=1) / m ** 2 * T


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--base', nargs='+', required=True)
    ap.add_argument('tests', nargs='+')
    a = ap.parse_args()
    base = [load(p) for p in a.base]
    # pooled base: variances about each set's own mean
    T = base[0]['T']
    n = sum(b['n'] - 1 for b in base)
    m = np.mean(np.concatenate([b['R'] for b in base]), 0)
    M = m.sum()
    pool = lambda f: sum((b['n'] - 1) * f(b) for b in base) / n
    vW = pool(lambda b: rv(b['R'].sum(1), M, b['T']))
    vR = pool(lambda b: rv(b['R'], m, b['T']))
    t0 = np.mean([b['t'] for b in base])
    rng = np.random.default_rng(5)
    res = np.concatenate([(b['R'].sum(1) - b['R'].sum(1).mean()) * np.sqrt(b['T']) for b in base]) / M
    bootb = np.array([(res[rng.integers(0, len(res), len(res))] ** 2).mean() for _ in range(4000)])
    kb = np.concatenate([b['k'] for b in base])
    print(f'base: {len(res)} replicas, whole {vW:.3e}, median region {np.median(vR):.3e} per generation; bank part '
          f'{pool(lambda b: rv(b["B"].sum(1), M, b["T"])):.2e}, difference term {pool(lambda b: b["vD"]) / M ** 2:.2e} (within runs); '
          f'{t0:.1f} s; FOM whole {ANALOG["whole"] / (vW * t0):.2f} x analog')
    print(f'{"config":22s} {"n":>3s} {"whole":>9s} {"ratio":>6s} {"90% interval":>14s} {"predicted":>12s} {"":4s} {"bank":>8s} '
          f'{"diff":>8s} {"region ratio":>12s} {"s/gen":>6s} {"whole FOM":>9s} {"region gain":>11s} {"shift":>12s} {"k, pcm":>12s}')
    for p in a.tests:
        c = re.sub(r'^.*hpc_(c25_)?', '', p).replace('GF.npz', '')
        try:
            x = load(p)
        except Exception as e:
            print(f'{c:22s} not readable: {e}')
            continue
        w = x['R'].sum(1)
        v = rv(w, M, x['T'])
        r = (w - w.mean()) * np.sqrt(x['T']) / M
        bt = np.array([r[rng.integers(0, len(r), len(r))].var(ddof=1) for _ in range(4000)])
        lo, hi = np.percentile(bt / bootb, [5, 95])
        vr = np.median(rv(x['R'], m, x['T']) / vR)
        q = PRED.get(c)
        ok = '' if q is None else ('ok' if lo <= q[1] and hi >= q[0] else 'MISS')
        oracle = '_r' in c
        se = np.sqrt(w.var(ddof=1) / x['n'] + vW / T * M ** 2 / len(res))
        sh = 'oracle' if oracle else f'{100 * (w.mean() / M - 1):+.4f}% {(w.mean() - M) / se:+.1f}s'
        dk = 'oracle' if oracle else f'{1e5 * (x["k"].mean() - kb.mean()):+.1f}+-{1e5 * np.sqrt(x["k"].var(ddof=1) / x["n"] + kb.var(ddof=1) / len(kb)):.1f}'
        print(f'{c:22s} {x["n"]:3d} {v:9.2e} {v / vW:6.2f}  [{lo:5.2f},{hi:5.2f}] {"" if q is None else "%.2f - %.2f" % q:>12s} {ok:4s} '
              f'{rv(x["B"].sum(1), M, x["T"]):8.1e} {x["vD"] / M ** 2:8.2e} {vr:12.2f} {x["t"]:6.1f} '
              f'{ANALOG["whole"] / (v * x["t"]):9.2f} {t0 / (vr * x["t"]):10.2f}x {sh:>12s} {dk:>12s}')
    print('whole FOM: against plain analog at equal time, without the inactive generations and the precompute; region gain: '
          'over production (production is 2.15 x analog for the median region)')


if __name__ == '__main__':
    main()
