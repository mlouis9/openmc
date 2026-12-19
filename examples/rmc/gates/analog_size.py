"""Analog per-region variance against region size (Volume III, test V1).

Reads analog replicas with the 28x28 U-238 (n,gamma) mesh tally (an_n1ml12_s*.json), coarsens the mesh into
b x b blocks, and fits log(relvar) = a + s log(share) over the blocks that hold capture, where share is the block's
fraction of the whole-fuel capture. Independent per-history scoring gives s = -1 and relvar * share equal to the
whole-fuel relvar; an inflation factor relvar*share/relvar_whole above one measures how much more than counting
noise a small region carries (inter-generation correlation of the local fission source).
    python gates/analog_size.py DIR [GLOB]
"""
import glob
import os
import sys

import numpy as np

files = sorted(glob.glob(os.path.join(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else 'an_n1ml12_s*.json')))
import json
M = np.array([json.load(open(f))['u238_ng_mesh'] for f in files])
n = int(round(np.sqrt(M.shape[1])))
M = M.reshape(len(files), n, n)
W = M.sum((1, 2))
rw = W.var(ddof=1) / W.mean() ** 2
print(f'{len(files)} replicas, whole-fuel relvar {rw:.3e}')
xs, ys = [], []
for b in (1, 2, 4, 7, 14):
    m = n // b
    B = M[:, :m * b, :m * b].reshape(len(files), m, b, m, b).sum((2, 4)).reshape(len(files), -1)
    mu = B.mean(0)
    k = mu > 0.02 * mu.max()
    sh = mu[k] / W.mean()
    rv = B[:, k].var(0, ddof=1) / mu[k] ** 2
    infl = rv * sh / rw
    s = np.polyfit(np.log(sh), np.log(rv), 1)[0] if k.sum() > 3 else np.nan
    print(f'block {b:2d}x{b:<2d} regions {k.sum():4d}  median share {np.median(sh):.4f}  slope {s:+.2f}  '
          f'inflation relvar*share/whole: median {np.median(infl):.2f} [{np.quantile(infl, .1):.2f}, {np.quantile(infl, .9):.2f}]')
    xs += list(np.log(sh)); ys += list(np.log(rv))
print(f'pooled slope over all block sizes {np.polyfit(xs, ys, 1)[0]:+.2f}')
