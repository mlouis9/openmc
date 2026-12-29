"""The frozen field's constants from independent sample blocks, and the k correction of runs that used an older file.

    python3 gates/const_merge.py OLD.json OUT.json BLOCK.json [BLOCK.json ...]

A run's eigenvalue is k = (a.X + Xc + P_B) / (a.L + Lc + A_B) with X, L the production and net loss of the field's
first-flight flux per source tag, common to every run that shares the constants file. Replacing them moves every such
run's k by dk = (a.dX - k a.dL) / loss, without a new run. OUT.json is OLD with the pooled X, L (old samples included)."""
import json
import sys

import numpy as np

old, out, blocks = sys.argv[1], sys.argv[2], sys.argv[3:]
d0 = json.load(open(old))
D = [json.load(open(b)) for b in blocks]
Xs, Ls = [np.array(d['X_s'], float) for d in D], [np.array(d['L_s'], float) for d in D]
print('block            samples   X_s        L_s        X_f        L_f')
for b, x, l in zip(blocks, Xs, Ls):
    print(f'{b.split("/")[-1]:16s} {len(x):6d}   {x[:, 0].mean():.6f}   {l[:, 0].mean():.6f}   {x[:, 1].mean():.6f}   {l[:, 1].mean():.6f}')
X, L = np.concatenate(Xs), np.concatenate(Ls)
se = lambda v: v.std(0, ddof=1) / np.sqrt(len(v))
a, k, loss = np.array([1.0, 0.99585]), 1.12674, 0.88741      # production's graphite pin cell (gates/balance_law.py)
dX, dL = X.mean(0) - np.array(d0['X']), L.mean(0) - np.array(d0['L'])
dk = (a @ dX - k * (a @ dL)) / loss
s_new = np.hypot(np.sqrt(((a * se(X)) ** 2).sum()), k * np.sqrt(((a * se(L)) ** 2).sum())) / loss
s_old = np.hypot(np.sqrt(((a * np.array(d0['X_se'])) ** 2).sum()), k * np.sqrt(((a * np.array(d0['L_se'])) ** 2).sum())) / loss
print(f'new samples {len(X)}: X {X.mean(0)} se {se(X)}\n                 L {L.mean(0)} se {se(L)}')
print(f'old file {d0["samples"]} samples: X {d0["X"]} L {d0["L"]}')
print(f'k of the runs that used the old file moves by {1e5 * dk:+.1f} pcm; the constants\' own standard error: '
      f'{1e5 * s_old:.1f} pcm (old file), {1e5 * s_new:.1f} pcm (new samples)')
X, L = np.concatenate([X, np.array(d0['X_s'], float)]), np.concatenate([L, np.array(d0['L_s'], float)])
d0.update(samples=len(X), X=X.mean(0).tolist(), L=L.mean(0).tolist(), X_se=se(X).tolist(), L_se=se(L).tolist(),
          X_s=X.tolist(), L_s=L.tolist())
json.dump(d0, open(out, 'w'))
