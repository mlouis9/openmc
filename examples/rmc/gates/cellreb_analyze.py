"""Round 24: the single pin's coarse rebalance (cellrebal.py) against production without it.

    python gates/cellreb_analyze.py --base A.npz [B.npz ...] --indep C.npz --table TABLE.npz TEST.npz [TEST.npz ...]

All files are hpc_<cfg>GF.npz hand-offs (summarize.py, then gcl_control.py). BASE: production replicas of the same
transport (c16c, c21p), pooled; INDEP: a baseline set that did not enter the table (the bias test); TABLE: the target
(gate/cell_table.py), for its error term. Per test configuration, for U-238 capture per neutron produced, per fuel
region and in the whole fuel (the sum of the 60 regions), with R_j = sum_n F_n y_nj / sum_n F_n:

  variance  relative variance of R_j across replicas per active generation, against the pooled base (median over
            regions; whole fuel with a bootstrap 90% interval)
  infl      the same over the generations-as-independent value (inter-generation correlation)
  FOM       1 / (variance ratio x time ratio): the FOM gain over production
  shift     test mean minus INDEP mean, in units of the difference's standard error including the table's error
            projected on the response (the regression of the bank tally on the bank's coarse content, fitted on BASE)
  rebal     mean |shift| / |W| moved per generation, largest |alpha|, clipped cells

The predictions stated before the run (28 December, from the regression of the bank tally on the incoming bank's
coarse content in 144 production replicas, the remainder's own correlation included) are printed beside."""
import argparse
import sys

import numpy as np

PRED = {'cells': (0.22, 0.80), 'tagE': (0.27, 0.82), 'tags': (0.60, 0.90)}    # (whole fuel, median region)


def load(p):
    d = np.load(p, allow_pickle=True)
    F = d['F_gen'].astype(float)
    y = sum(d[k].astype(float) for k in ('B_gen', 'Dl_gen', 'Ll_gen'))         # [rep, T, 60], per neutron produced
    R = (y * F[:, :, None]).sum(1) / F.sum(1)[:, None]
    T = F.shape[1]
    out = dict(F=F, y=y, R=R, T=T, t=float(np.nanmean(d['t_gen'][:, -T:])), d=d)
    for k in ('cr_rel_shift', 'cr_alpha_max', 'cr_clipped'):
        if k in d.files:
            out[k] = d[k][:, -T:].astype(float)
    return out


def relvar(R, T):
    return R.var(0, ddof=1) / R.mean(0) ** 2 * T


def naive(x):
    """per-generation relative variance x T over the run sum's relative variance: the generations-as-independent value"""
    F, y, T = x['F'], x['y'], x['T']
    lin = y * F[:, :, None] - (y * F[:, :, None]).sum((0, 1)) / F.sum() * F[:, :, None]
    mu = x['R'].mean(0)
    whole = lin.sum(2)
    v_reg = lin.var(1, ddof=1).mean(0) / (F.mean() * mu) ** 2
    v_wh = whole.var(1, ddof=1).mean() / (F.mean() * mu.sum()) ** 2
    return v_reg, v_wh


def boot(a, b, nb=4000, seed=7):
    rng = np.random.default_rng(seed)
    va = np.array([a[rng.integers(0, len(a), len(a))].var(ddof=1) for _ in range(nb)])
    vb = np.array([b[rng.integers(0, len(b), len(b))].var(ddof=1) for _ in range(nb)])
    return np.percentile(vb / va, [5, 95])


def coarse_sensitivity(base):
    """per-generation bank tally per unit coarse content of the incoming bank (regions and whole fuel), from BASE"""
    X, Y = [], []
    for x in base:
        d = x['d']
        T = x['T']
        m = d['cells_bank'][:, -T:, 0, :].astype(float)
        X.append(m.reshape(-1, m.shape[-1]))
        Y.append((d['B_gen'].astype(float) * x['F'][:, :, None]).reshape(-1, 60))
    X = np.concatenate(X)
    Y = np.concatenate(Y)
    Xc, Yc = X - X.mean(0), Y - Y.mean(0)
    K = Xc.shape[1]
    G = Xc.T @ Xc
    return np.linalg.solve(G + 1e-6 * np.trace(G) / K * np.eye(K), Xc.T @ Yc)     # [cells, 60]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', nargs='+', required=True)
    ap.add_argument('--indep', required=True)
    ap.add_argument('--table', required=True)
    ap.add_argument('--modes', nargs='*', default=None, help='rebalance mode per test file (cells, tagE, tags)')
    ap.add_argument('tests', nargs='+')
    a = ap.parse_args()
    base = [load(p) for p in a.base]
    ind = load(a.indep)
    T = min(x['T'] for x in base)
    Rb = np.concatenate([x['R'] for x in base])
    tb = np.mean([x['t'] for x in base])
    vb_reg, vb_wh = relvar(Rb, T), relvar(Rb.sum(1, keepdims=True), T)[0]
    nb_reg, nb_wh = zip(*[naive(x) for x in base])
    ib_reg = vb_reg / np.mean(nb_reg, 0)
    ib_wh = vb_wh / np.mean(nb_wh)
    C = coarse_sensitivity(base)
    tab = np.load(a.table)
    se = tab['se84']
    # the table's error, projected: a fixed offset of every generation's bank tally, times the active generations' F
    tab_reg = np.sqrt((se ** 2) @ (C ** 2))            # per generation and region (cells taken independent)
    tab_wh = np.sqrt((se ** 2) @ (C.sum(1) ** 2))
    Fbar = np.mean([x['F'].mean() for x in base])
    print(f'cell rebalance (round 24): base {len(Rb)} replicas ({", ".join(p.rsplit("/", 1)[-1] for p in a.base)}), '
          f'whole-fuel relvar/gen {vb_wh:.3e}, inflation {ib_wh:.2f}; median region {np.median(vb_reg):.3e}, '
          f'inflation {np.median(ib_reg):.2f}; t/gen {tb:.1f} s')
    print(f'  {"config":28s} {"n":>3s} {"t/gen":>6s} {"whole var":>10s} {"[90%]":>14s} {"pred":>5s} {"infl":>5s} '
          f'{"FOM":>5s} | {"region var":>10s} {"pred":>5s} {"infl":>5s} {"FOM":>5s} | {"shift wh":>8s} {"chi2 reg":>8s} '
          f'| {"moved":>6s} {"alpha":>5s} {"clip":>4s}')
    modes = a.modes or ['cells'] * len(a.tests)
    for p, md in zip(a.tests, modes):
        x = load(p)
        R = x['R']
        n = len(R)
        v_reg, v_wh = relvar(R, x['T']), relvar(R.sum(1, keepdims=True), x['T'])[0]
        nr, nw = naive(x)
        lo, hi = boot(Rb.sum(1) / Rb.sum(1).mean(), R.sum(1) / R.sum(1).mean())
        rw = v_wh / vb_wh
        rr = np.median(v_reg / vb_reg)
        tr = x['t'] / tb
        # bias test against the independent set, the table's error included (it is common to all test replicas)
        Ri = ind['R']
        d_wh = R.sum(1).mean() - Ri.sum(1).mean()
        s_wh = np.sqrt(R.sum(1).var(ddof=1) / n + Ri.sum(1).var(ddof=1) / len(Ri) + (tab_wh / Fbar) ** 2)
        d_reg = R.mean(0) - Ri.mean(0)
        s_reg = np.sqrt(R.var(0, ddof=1) / n + Ri.var(0, ddof=1) / len(Ri) + (tab_reg / Fbar) ** 2)
        pw, pr = PRED.get(md, (np.nan, np.nan))
        has = 'cr_rel_shift' in x
        mv = float(np.nanmean(x['cr_rel_shift'])) if has else np.nan
        al = float(np.nanmax(x['cr_alpha_max'])) if has else np.nan
        cl = float(np.nansum(x['cr_clipped'])) if has else np.nan
        print(f'  {p.rsplit("/", 1)[-1]:28s} {n:3d} {x["t"]:6.1f} {rw:10.3f} [{lo:5.2f}, {hi:5.2f}] {pw:5.2f} '
              f'{v_wh / nw:5.2f} {1 / (rw * tr):5.2f} | {rr:10.3f} {pr:5.2f} {np.median(v_reg / nr):5.2f} '
              f'{1 / (rr * tr):5.2f} | {d_wh / s_wh:+8.2f} {np.mean((d_reg / s_reg) ** 2):8.2f} '
              f'| {mv:6.4f} {al:5.3f} {int(cl) if np.isfinite(cl) else -1:4d}')
    print('  variance: test / base per active generation (whole fuel: the 60 regions summed; regions: median of the '
          'per-region ratios); FOM: over production at its time per generation; shift: test - independent set in '
          f'standard errors with the table term ({np.median(tab_reg / Fbar / (np.sqrt(vb_reg / T) * Rb.mean(0))):.3f} of one '
          'run\'s per-region sd, median)')
    print(f'  production\'s FOM against analog for the same tally (c16c, 108 replicas, round 17): whole fuel 0.99 '
          f'uncontrolled, median region 2.15; multiply by the FOM column')


if __name__ == '__main__':
    main()
