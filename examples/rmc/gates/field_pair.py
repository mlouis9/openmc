"""Whole-fuel U-238 capture and k of two sets of replicas that differ in the frozen field, against each other and analog.

    python3 gates/field_pair.py NEW_GF.npz OLD_GF.npz [--analog DIR GLOB]

The mean of a replica-averaged ratio carries no information on the field in exact arithmetic: a significant difference is
a bias of one of them. The k of either set carries its constants' own error, common to its replicas and not included."""
import argparse
import glob
import json

import numpy as np

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('packs', nargs=2)
ap.add_argument('--analog', nargs=2)
a = ap.parse_args()


def stats(x):
    return x.mean(), x.std(ddof=1) / np.sqrt(len(x))


S = {}
for lab, p in zip(('new', 'old'), a.packs):
    try:
        d = np.load(p, allow_pickle=True)
    except OSError:
        print(f'missing {p}')
        continue
    F = d['F_gen']
    X = (d['B_gen'] + d['Ll_gen'] + d['Dl_gen']).sum(2)
    S[lab] = dict(capture=stats(X.sum(1) / F.sum(1)), k=stats(d['k'][:, -F.shape[1]:].mean(1)), n=len(F))
if a.analog:
    rows = [json.load(open(f)) for f in sorted(glob.glob(f'{a.analog[0]}/{a.analog[1]}'))]
    if rows:
        S['analog'] = dict(capture=stats(np.array([np.sum(r['u238_ng']) for r in rows])), k=stats(np.array([r['k'] for r in rows])), n=len(rows))
for lab, s in S.items():
    print(f'{lab:7s} n {s["n"]:4d}  capture {s["capture"][0]:.7f} +- {100 * s["capture"][1] / s["capture"][0]:.4f}%   k {s["k"][0]:.6f} +- {1e5 * s["k"][1]:.1f} pcm')
for x, y in (('new', 'old'), ('new', 'analog'), ('old', 'analog')):
    if x in S and y in S:
        c, d = S[x]['capture'], S[y]['capture']
        r, e = c[0] / d[0] - 1, np.hypot(c[1], d[1]) / d[0]
        kd, ke = 1e5 * (S[x]['k'][0] - S[y]['k'][0]), 1e5 * np.hypot(S[x]['k'][1], S[y]['k'][1])
        print(f'{x} - {y}: capture {100 * r:+.4f}% +- {100 * e:.4f} ({r / e:+.1f} sd)   k {kd:+.1f} +- {ke:.1f} pcm ({kd / ke:+.1f} sd)')
