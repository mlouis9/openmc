"""Compact hand-off of HPC campaign replicas, and a replica-level report.

    python summarize.py TQ_DIR OUT_DIR [CONFIG ...]

For every configuration (default: all prefixes found as CONFIGc<i>.json in TQ_DIR) it writes
OUT_DIR/hpc_<CONFIG>.npz with, per finished replica (float32 where large):
  name, seed index, R (capture response, the capture_replicas.py definition:
  R = sum_n F_n (L_n + D_n + B_n) / sum_n F_n, raw = normalized x F), F_gen, B_gen, Ll_gen,
  Dl_gen (120 x 60), k, k_next, f, a_s, a_f, net weight sum_s + sum_f, W_abs, time per
  generation (all 150 generations), lane_I_gen and lane_length_gen (when logged), and the
  bank's signed and absolute weight per cell with the injection, children, scaled and combed
  signed sums and the cell log's scalars (when present).
It then prints, per configuration, the replica mean of R, the relative variance per active
generation with a 95% chi-square interval, the mean time per generation, the FOM against the
analog reference, and the variance and FOM ratios against the iid configuration with
bootstrap 90% intervals. The npz files are a few MB in total; send OUT_DIR back."""
import glob
import json
import os
import re
import sys

import numpy as np
from scipy import stats

AN_RELVAR, AN_T = 1.747e-4, 2.33   # analog reference: U-238 (n,gamma), 12 per node, round 10 (was all-nuclide capture, 6.13e-7 at 160 s, retired 18 Dec)


def load(path):
    d = json.load(open(path))
    if isinstance(d, list):
        return d[0]
    for k in ('replicas', 'results'):
        if k in d:
            return d[k][0]
    return d


def one(path):
    r = load(path)
    q = r['ray_qoi']
    F = np.array(q['F_gen'])
    N = len(F)
    g = lambda k: np.array(q[k])[-N:]
    B, L, D = g('B_gen'), g('Ll_gen'), g('Dl_gen')
    R = float(((B + L + D).sum(1) * F).sum() / F.sum())
    rows = r['rows']
    col = lambda k: np.array([x.get(k, np.nan) for x in rows], float)
    if rows and 'p1_inj' in rows[-1]:
        # gate P1: the injection's importance-table sums per QOI region and generation (round 21)
        J_ = len(rows[-1]['p1_inj'])
        p1_ = np.array([x.get('p1_inj') or [np.nan] * J_ for x in rows], float)
    out = dict(R=R, F_gen=F, B_gen=B.astype(np.float32), Ll_gen=L.astype(np.float32),
               Dl_gen=D.astype(np.float32), k=col('k'), k_next=col('k_next'), f=col('f'),
               a_s=col('a_s'), a_f=col('a_f'), netw=col('sum_s') + col('sum_f'), W_abs=col('W_abs'),
               t_gen=col('time'))
    if rows and 'p1_inj' in rows[-1]:
        out['p1_inj'] = p1_.astype(np.float32)
    if rows and 'cell_rebalance' in rows[-1]:
        # round 24: the coarse rebalance's diagnostics per generation (cellrebal.py)
        for k_ in ('rel_shift', 'alpha_max', 'resid', 'clipped', 'empty'):
            out['cr_' + k_] = np.array([(x.get('cell_rebalance') or {}).get(k_, np.nan) for x in rows], float)
    for k in ('lane_I_gen', 'lane_length_gen', 'Ll_acc_gen', 'gcl_I_gen', 'lane_V', 'gcl_mg_I_gen', 'resp_rx_I_gen'):
        if k in q:
            out[k] = np.array(q[k], np.float32)
    rs = q.get('resp')
    if rs:
        # the depletion responses (responses.py): per active generation and fuel region, normalized by F_n
        for k in ('L_gen', 'D_gen', 'B_gen'):
            out['resp_' + k] = np.array(rs[k], np.float32)
        out['resp_sig'] = np.array(rs['sig'], np.float32) if 'sig' in rs else np.zeros(0, np.float32)
        out['resp_F'] = np.array(rs['F_gen'], float)
        out['resp_labels'] = np.array([str(x) for x in rs['labels']])
    cpath = path[:-5] + '.cells.npz'
    if os.path.exists(cpath):
        c = np.load(cpath)
        out['cells_bank'] = c['bank'][:, :2].astype(np.float32)   # gens x (signed, abs) x cells
        for k in ('inj', 'children', 'scaled', 'combed'):          # signed sums per cell (control and model)
            out['cells_' + k] = c[k][:, 0].astype(np.float32)
        for k in ('n', 'k', 'a', 'f', 'k_next', 'b', 's_s', 's_f', 'P_B'):
            out['cells_' + k] = c[k]
    return out


def boot_ratio(x, y, nb=4000, seed=1):
    """bootstrap of var(y)/var(x) with independent resampling."""
    rng = np.random.default_rng(seed)
    a = rng.choice(x, (nb, len(x))).var(1, ddof=1)
    b = rng.choice(y, (nb, len(y))).var(1, ddof=1)
    ok = a > 0
    return np.percentile(b[ok] / a[ok], [5, 95])


def main():
    tq, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    found = sorted({re.match(r'(.+)c\d+$', os.path.basename(p)[:-5]).group(1)
                    for p in glob.glob(os.path.join(tq, '*c[0-9]*.json'))
                    if re.match(r'.+c\d+$', os.path.basename(p)[:-5])})
    cfgs = sys.argv[3:] or found
    summ = {}
    for cfg in cfgs:
        # only CONFIGc<i>.json (not .qoi.json or other configurations sharing the prefix)
        paths = [p for p in glob.glob(os.path.join(tq, f'{cfg}c[0-9]*.json'))
                 if re.fullmatch(rf'{re.escape(cfg)}c\d+\.json', os.path.basename(p))]
        paths.sort(key=lambda p: int(re.search(r'c(\d+)\.json$', p).group(1)))
        recs, names = [], []
        for p in paths:
            try:
                recs.append(one(p))
                names.append(os.path.basename(p)[:-5])
            except Exception as e:  # unfinished or damaged replica
                print(f'skip {p}: {e!r}'[:160])
        if not recs:
            continue
        pack = dict(name=np.array(names), idx=np.array([int(n.rsplit('c', 1)[1]) for n in names]))
        for k in recs[0]:
            if all(k in r for r in recs):
                try:
                    pack[k] = np.stack([np.asarray(r[k]) for r in recs])
                except ValueError:
                    pass
        np.savez_compressed(os.path.join(out, f'hpc_{cfg}.npz'), **pack)
        R = pack['R']
        N = pack['F_gen'].shape[1]
        n = len(R)
        v = R.var(ddof=1) / R.mean() ** 2 * N
        lo, hi = v * (n - 1) / stats.chi2.ppf([0.975, 0.025], n - 1)
        t = float(np.nanmean(pack['t_gen'][:, -N:]))
        summ[cfg] = dict(R=R, v=v, t=t, n=n, N=N)
        print(f'{cfg:8s} n {n:3d}  R {R.mean():.6f} +- {R.std(ddof=1) / np.sqrt(n):.1e}  '
              f'relvar/gen {v:.3e} [{lo:.2e}, {hi:.2e}]  t/gen {t:6.1f} s  '
              f'FOM/analog {AN_RELVAR * AN_T / (v * t):.3f}')
    if 'iid' in summ:
        a = summ['iid']
        for cfg, b in summ.items():
            if cfg == 'iid' or b['n'] < 3:
                continue
            # per-generation relative variance ratio; the two sets share R's mean to 1e-3, so
            # the ratio of replica variances (scaled by N) is the ratio of per-generation variances
            r = b['v'] / a['v']
            lo, hi = boot_ratio(a['R'] / a['R'].mean() * np.sqrt(a['N']), b['R'] / b['R'].mean() * np.sqrt(b['N']))
            print(f'{cfg:8s} / iid: variance ratio {r:.3f} [{lo:.3f}, {hi:.3f}] (90%), '
                  f'FOM ratio {a["v"] * a["t"] / (b["v"] * b["t"]):.3f}, '
                  f'mean shift {(b["R"].mean() - a["R"].mean()) / np.sqrt(b["R"].var(ddof=1) / b["n"] + a["R"].var(ddof=1) / a["n"]):+.2f} sigma')
    print(f'npz files in {out}:', ' '.join(sorted(os.listdir(out))))


if __name__ == '__main__':
    main()
