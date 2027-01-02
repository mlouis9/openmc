"""Gain of whole calculations over analog, everything counted: replicas of campaign/hpc/fast_whole.sh, each with a preparation of its own, by the
number of active generations that it uses.

    python3 whole.py 'DIR/fw_NAME_s*.npz' [...] --analog 'DIR/an_*.json' [--gens 2 5 10 20 40]

error: the spread of the replicas (so the error of the constants, of the proposal and of the run together), relative, median over the regions or
of the pin's total. gain: analog's time to the same error (its variance per batch x seconds per active batch, its inactive batches left
out) over the whole time here."""
import argparse
import glob
import json
import re

import numpy as np


def rates(z, n):
    i = int(z['inactive'])
    f = z['f'][i:i + n].sum()
    out = {k: z[k][i:i + n].sum(0) / f for k in z.files if z[k].ndim == 2 and k not in ('nf', 'net')}
    for a in [k for k in out if k.endswith(':a') and k[:-1] + 'f' in out]:
        out[a[:-1] + 'c'] = out[a] - out[a[:-1] + 'f']
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('sets', nargs='+')
    ap.add_argument('--analog', required=True)
    ap.add_argument('--gens', type=int, nargs='+', default=[2, 5, 10, 20, 40])
    a = ap.parse_args()
    rows = [r for r in (json.load(open(p)) for p in sorted(glob.glob(a.analog))) if 'resp_mesh' in r]
    Ta = rows[0]['batches'] - rows[0]['inactive']
    ta = np.mean([r['time_active'] for r in rows]) / Ta
    A = {k: np.array([r['resp_mesh'][k] for r in rows]) for k in rows[0]['resp_mesh']}
    for x in [k for k in A if k.endswith(':a') and k[:-1] + 'f' in A]:
        A[x[:-1] + 'c'] = A[x] - A[x[:-1] + 'f']
    rel = lambda y: y.var(0, ddof=1) / y.mean(0) ** 2
    print(f'analog: {len(rows)} replicas of {Ta} active batches, {ta:.2f} s each')
    for g in a.sets:
        P = sorted(glob.glob(g))
        Z = [np.load(p) for p in P]
        T = [[float(v) for v in re.findall(r'[\d.]+', open(p[:-4] + '.times').readline())] for p in P]
        prep, run = np.array(T).T
        total = len(Z[0]['f']) - int(Z[0]['inactive'])
        # what the run takes outside its generations: the start and the end of the process
        late = np.mean(run - [z['wall'][-1] for z in Z])
        print(f'\n{re.sub(".*/", "", g)}: {len(Z)} calculations, preparation {prep.mean():.0f} s (spread {prep.std():.0f})')
        for n in [n for n in a.gens if n <= total]:
            R = [rates(z, n) for z in Z]
            t = prep.mean() + late + np.mean([z['wall'][int(z['inactive']) + n - 1] for z in Z])
            line, worst = [], [1e30, 1e30]
            for x in R[0]:
                if x in ('U235:c', 'Pu239:c', 'Pu241:c'):
                    continue
                Y = np.array([r[x] for r in R])
                B = A[x]
                B = B[:, B.mean(0) > 1e-3 * B.mean(0).max()]
                vr, vp = np.median(rel(Y[:, Y.mean(0) > 0])), rel(Y.sum(1))
                gr, gp = np.median(rel(B)) * Ta * ta / (vr * t), rel(B.sum(1)) * Ta * ta / (vp * t)
                d, s = Y.sum(1).mean() / B.sum(1).mean() - 1, (vp / len(Y) + rel(B.sum(1)) / len(B)) ** 0.5
                worst = [min(worst[0], gr), min(worst[1], gp)]
                line.append(f'    {x:8s} region error {100 * vr ** 0.5:.3f} %, gain {gr:6.1f}    pin error {100 * vp ** 0.5:.4f} %, gain {gp:6.1f}    less analog {100 * d:+.4f} +- {100 * s:.4f} %')
            print(f'  {n} generations, {t:.0f} s in all: smallest gain of a region {worst[0]:.1f}, of a pin total {worst[1]:.1f}')
            print('\n'.join(line))


if __name__ == '__main__':
    main()
