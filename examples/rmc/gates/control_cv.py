"""Cross-validated potential of coarse martingale controls for the capture score.

    python gates/control_cv.py RUN.qoi.json ... [--splits 200] [--horizon 40]

Each run needs its cell log (RUN.cells.npz, RMC_CELL_LOG). Coarse coordinates: the bank's signed weight
per (tag, energy band, fuel/moderator) cell, 24 numbers. Two innovations per generation n:

  injection  d_n = inj_n - K [1, a_s, a_f]     (inj: cell sums of the residual injection; its mean given
                                                the amplitudes is a field property, K fit on training runs,
                                                in production a frozen constant from independent samples)
  flights    e_n = children_n - A bank_n        (A: one-collision coarse transfer, fit on training runs;
                                                an exact control needs the per-particle expectation instead)

The importance u maps an innovation to the capture it causes over the next H generations (regression of
the forward sum of y on the innovation over training generations). The controlled run estimate subtracts
the F-weighted mean of u.d (and/or u'.e). Over random half splits of the replicas, the script reports the
test-replica variance of the run estimate, controlled over uncontrolled (median and 10-90% of splits).
The fits use training replicas only, so the test ratio is an honest offline estimate of what a frozen control
of that form would remove, up to the difference between a linear proxy and the exact conditional mean."""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cells  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('runs', nargs='+')
ap.add_argument('--splits', type=int, default=200)
ap.add_argument('--horizon', type=int, default=40)
ap.add_argument('--active', type=int, default=120)
a = ap.parse_args()
fuel = cells.R_EDGES[1:] <= 0.4096 + 1e-12


def red(x):
    x = x.reshape(2, cells.NE, cells.NR)
    return np.concatenate([x[:, :, fuel].sum(-1), x[:, :, ~fuel].sum(-1)], axis=-1).reshape(-1)


runs = []
for p in a.runs:
    q = json.load(open(p))
    q = q.get('ray_qoi', q)
    cl = np.load(p.replace('.qoi.json', '.cells.npz'))
    N = a.active
    F = np.array(q['F_gen'])[-N:]
    Nq = len(q['F_gen'])
    y = (np.array(q['B_gen']).sum(1) + np.array(q['Ll_gen']).sum(1)[-Nq:] + np.array(q['Dl_gen']).sum(1)[-Nq:])[-N:]
    A_ = np.array(cl['a'])[-N:]
    inj = np.array([red(x[0]) for x in cl['inj']])[-N:]
    bank = np.array([red(x[0]) for x in cl['bank']])[-N:]
    chi = np.array([red(x[0]) for x in cl['children']])[-N:]
    runs.append(dict(F=F, y=y, a=A_, inj=inj, bank=bank, chi=chi))
n = len(runs)
H = a.horizon


def fwd(y):
    c = np.concatenate([np.cumsum(y[::-1])[::-1], [0]])
    return np.array([c[i] - c[min(i + H, len(y))] for i in range(len(y))])


def fit(train):
    Za = np.vstack([np.c_[np.ones(len(r['a'])), r['a']] for r in train])
    I = np.vstack([r['inj'] for r in train])
    K = np.linalg.lstsq(Za, I, rcond=None)[0]                        # [3, 24]
    B = np.vstack([r['bank'] for r in train]); C = np.vstack([r['chi'] for r in train])
    A = np.linalg.solve(B.T @ B + 1e-6 * np.trace(B.T @ B) / 24 * np.eye(24), B.T @ C).T
    D, E, Fw = [], [], []
    for r in train:
        D.append(r['inj'] - np.c_[np.ones(len(r['a'])), r['a']] @ K)
        E.append(r['chi'] - r['bank'] @ A.T)
        Fw.append(fwd(r['y'] - r['y'].mean()))
    D, E, Fw = np.vstack(D), np.vstack(E), np.concatenate(Fw)
    lam = 1e-3
    ud = np.linalg.solve(D.T @ D + lam * np.trace(D.T @ D) / 24 * np.eye(24), D.T @ Fw)
    ue = np.linalg.solve(E.T @ E + lam * np.trace(E.T @ E) / 24 * np.eye(24), E.T @ Fw)
    DE = np.hstack([D, E])
    ude = np.linalg.solve(DE.T @ DE + lam * np.trace(DE.T @ DE) / 48 * np.eye(48), DE.T @ Fw)
    return K, A, ud, ue, ude


def est(r, K, A, ud, ue, ude):
    d = r['inj'] - np.c_[np.ones(len(r['a'])), r['a']] @ K
    e = r['chi'] - r['bank'] @ A.T
    w = r['F'] / r['F'].sum()
    base = w @ r['y']
    return np.array([base, base - w @ (d @ ud), base - w @ (e @ ue), base - w @ (np.hstack([d, e]) @ ude)])


rng = np.random.default_rng(7)
ratios = []
for s in range(a.splits):
    idx = rng.permutation(n); tr, te = idx[: n // 2], idx[n // 2:]
    pars = fit([runs[i] for i in tr])
    X = np.array([est(runs[i], *pars) for i in te])
    v = X.var(0, ddof=1)
    ratios.append(v[1:] / v[0])
ratios = np.array(ratios)
R = np.array([est(r, *fit(runs)) for r in runs])[:, 0]
print(f'replicas {n}, horizon {H}, uncontrolled var/gen {R.var(ddof=1) / R.mean() ** 2 * a.active:.3g}')
for j, lab in enumerate(['injection control', 'flight control (linear proxy)', 'both']):
    q = np.quantile(ratios[:, j], [0.1, 0.5, 0.9])
    print(f'  {lab:30s} test variance ratio median {q[1]:.2f}  [10%: {q[0]:.2f}, 90%: {q[2]:.2f}]')
