"""Injection impulse control (gates/impulse_control.py) on HPC hand-off packs (hpc_<CONFIG>.npz).

    python gates/hpc_control.py DIR CONFIG ... [--law CONFIG]

With --law, the model, injection law and impulse response come from all replicas of that other
configuration (an independent table, so the control is exact) instead of the 2-fold cross-fit.

Per configuration: 2-fold cross-fit (model and injection law from the other half of that
configuration's replicas), Z = sum_n g[n] . e_inj,n, reported as the controlled relative variance
per generation with beta = 1 and the ratio to the uncontrolled one. A final table compares every
configuration's controlled variance with iid's controlled variance."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import openloop_model as om  # noqa: E402
import impulse_control as ic  # noqa: E402


def runs_of(path):
    d = np.load(path)
    out = []
    for r in range(len(d['R'])):
        n = d['cells_n'][r].astype(int)
        f, kn = d['cells_f'][r], d['cells_k_next'][r]
        SF = np.cumsum(f[om.RESET:])
        loss = np.full(len(n), np.nan)
        loss[om.RESET:] = np.diff(np.concatenate([[0.0], SF / kn[om.RESET:]]))
        F = d['F_gen'][r]
        raw = lambda k: d[k][r].astype(float).sum(1) * F
        out.append(dict(n=n, m=d['cells_bank'][r][:, 0].astype(float), inj=d['cells_inj'][r].astype(float),
                        ch=d['cells_children'][r].astype(float), sc=d['cells_scaled'][r].astype(float),
                        cb=d['cells_combed'][r].astype(float), a=d['cells_a'][r], k=d['cells_k'][r], kn=kn,
                        f=f, b=d['cells_b'][r], PB=d['cells_P_B'][r], loss=loss, B=raw('B_gen'),
                        Ll=raw('Ll_gen'), D=raw('Dl_gen'), act0=int(np.flatnonzero(n == 30)[0])))
    return out, d['R'], d['t_gen'][:, 30:].mean()


def control(runs, R, seed=0, law=None):
    n = len(runs)
    T = len(runs[0]['B'])
    if law is not None:
        M = om.fit(law)
        g = ic.impulse(M, T=T)
        return np.array([(g * ic.innovations(r, M)['inj']).sum() for r in runs])
    idx = np.random.default_rng(seed).permutation(n)
    folds = [np.sort(idx[: n // 2]), np.sort(idx[n // 2:])]
    Z = np.zeros(n)
    for i, te in enumerate(folds):
        M = om.fit([runs[j] for j in folds[1 - i]])
        g = ic.impulse(M, T=T)
        for j in te:
            Z[j] = (g * ic.innovations(runs[j], M)['inj']).sum()
    return Z


def main():
    argv = sys.argv[1:]
    law = None
    if '--law' in argv:
        i = argv.index('--law')
        law = runs_of(os.path.join(argv[0], f'hpc_{argv[i + 1]}.npz'))[0]
        argv = argv[:i] + argv[i + 2:]
    d, cfgs = argv[0], argv[1:]
    res = {}
    for c in cfgs:
        runs, R, t = runs_of(os.path.join(d, f'hpc_{c}.npz'))
        Z = control(runs, R, law=law)
        Rc = R - Z
        N = len(runs[0]['B'])
        v0 = R.var(ddof=1) / R.mean() ** 2 * N
        v1 = Rc.var(ddof=1) / Rc.mean() ** 2 * N
        res[c] = dict(R=R, Rc=Rc, v0=v0, v1=v1, t=t)
        print(f'{c:7s} n {len(R)}  corr(R,Z) {np.corrcoef(R, Z)[0, 1]:+.2f}  relvar/gen {v0:.3e} -> {v1:.3e}'
              f'  ratio {v1 / v0:.3f}  mean shift {(Rc.mean() - R.mean()) / np.sqrt(R.var(ddof=1) / len(R)):+.2f} sd'
              f'  R_c {Rc.mean():.6f} +- {Rc.std(ddof=1) / np.sqrt(len(R)):.1e}', flush=True)
    if 'iid' in res:
        a = res['iid']
        rng = np.random.default_rng(5)
        print('\ncontrolled variance and FOM against uncontrolled iid / controlled iid (bootstrap 90%):')
        for c, b in res.items():
            bs = []
            for _ in range(3000):
                x = rng.choice(a['R'], len(a['R']))
                y = rng.choice(b['Rc'], len(b['Rc']))
                bs.append(y.var(ddof=1) / x.var(ddof=1))
            lo, hi = np.percentile(bs, [5, 95])
            print(f'{c:7s} vs iid: {b["v1"] / a["v0"]:.3f} [{lo:.3f}, {hi:.3f}]  FOM x{a["v0"] * a["t"] / (b["v1"] * b["t"]):.2f}'
                  f'  | vs controlled iid {b["v1"] / a["v1"]:.3f}')


if __name__ == '__main__':
    main()
