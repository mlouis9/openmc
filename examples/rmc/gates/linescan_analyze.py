"""Round 6 line scan: is the add-back evaluator's noise ordinary line noise?

Snapshot sets lines_16, lines_64, lines_256, lines_1024 (campaign/hpc/pod_snapshots.sh with
POD_FIXSTATES=1) evaluate the same states and design points with M backward lines each, twice
(R1, R2). Per material class and field group and per M:
    noise    : sum|R1 - R2| / sqrt 2 / sum|R_1024|     (one evaluation's mean absolute error)
    err      : sum|R_M - R_1024| / sum|R_1024|          (against the 1024-line mean, M < 1024)
    slope    : d log(noise) / d log(M)                  (-0.5 for ordinary line noise)
    kurt     : kurtosis of (R1 - R2) over the class's points (3 for Gaussian; heavy tails >> 3)
    python gates/linescan_analyze.py DIR      (DIR holds lines_<M>/pod_K.npz)
"""
import glob
import os
import sys

import numpy as np

D = sys.argv[1]
Ms = sorted(int(os.path.basename(p)[6:]) for p in glob.glob(os.path.join(D, 'lines_*')))


def load(M):
    out = {}
    for p in sorted(glob.glob(os.path.join(D, f'lines_{M}', 'pod_*.npz'))):
        z = np.load(p)
        out[os.path.basename(p)] = (z['R1'], z['R2'], z['x'], z['grp'], z['sel'])
    return out


sets = {M: load(M) for M in Ms}
common = sorted(set.intersection(*[set(s) for s in sets.values()]))
print(f'line counts {Ms}; {len(common)} runs present at every M')
ref = max(Ms)


def cat(M, k):
    return np.concatenate([sets[M][f][k] for f in common])


for f in common:
    assert all(np.array_equal(sets[M][f][4], sets[ref][f][4]) for M in Ms), f'states differ in {f}'
x, g = cat(ref, 2), cat(ref, 3)
mod = np.hypot(x[:, 0], x[:, 1]) >= 0.4096
Rref = 0.5 * (cat(ref, 0) + cat(ref, 1))
classes = [(f'{"mod" if m else "fuel"} g{gg}', (mod == m) & (g == gg)) for m in (True, False) for gg in np.unique(g)]
print(f"{'class':9s} {'n':>4s}  " + '  '.join(f'noise M={M:<5d}' for M in Ms) + '   slope   kurt(M=max)   ' +
      '  '.join(f'err M={M}' for M in Ms if M < ref))
for name, s in classes:
    if s.sum() < 5:
        continue
    L1 = np.abs(Rref[s]).sum()
    nz, er = [], []
    for M in Ms:
        a, b = cat(M, 0)[s], cat(M, 1)[s]
        nz.append(np.abs(a - b).sum() / np.sqrt(2) / L1)
        if M < ref:
            er.append(np.abs(0.5 * (a + b) - Rref[s]).sum() / L1)
    slope = np.polyfit(np.log(Ms), np.log(nz), 1)[0]
    d = (cat(ref, 0) - cat(ref, 1))[s].ravel()
    k = ((d - d.mean()) ** 4).mean() / d.var() ** 2
    print(f'{name:9s} {s.sum():4d}  ' + '  '.join(f'{v:12.3f}' for v in nz) + f'   {slope:+.2f}   {k:10.1f}   ' +
          '  '.join(f'{v:9.3f}' for v in er))
