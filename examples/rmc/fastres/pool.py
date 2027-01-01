"""Pooled replicas of run.py against analog: means, their differences, and figures of merit from the variance between replicas.

    python3 pool.py 'DIR/fr_NAME_s*.npz' [...] [--analog 'DIR/an_n1mr26_s*.json'] [--precompute SECONDS] [--ref NAME]

FOM = analog relative variance x time / the same of the replicas, per active generation (first number) and with the inactive
generations' time included (second). U238:c is absorption less fission. The 90 % interval of a FOM is that of the F distribution.
With --precompute (process seconds) the second table gives the gain of a whole statepoint calculation at a target accuracy,
the field's preparation and the inactive generations counted: the time analog needs over the time needed here; 'all' is the
slowest response on both sides.

For a lattice 'pin total' is the total of all fuel, and two more columns give the median over the pins of the FOM and the largest deviation
of a pin from analog in standard deviations; --pins lists the pins.

The gate is the sampled residual less the law that balancing sets it to (from the constants), pooled over the replicas: an error of the
law biases every response of a balanced run and no single run can see one of 1e-4 (round 29). Its sum is in neutrons per neutron
produced, i.e. about the relative error that it can cause in k or in an absorption."""
import argparse
import glob
import json
import re

import numpy as np
from scipy.stats import f as fdist


def rates(z):
    n = int(z['inactive'])
    f = z['f'][n:].sum()
    out = {k: z[k][n:].sum(0) / f for k in z.files if z[k].ndim == 2 and k != 'nf'}
    out['nf'] = z['nf'][n:].sum(0) / f
    for a in [k for k in out if k.endswith(':a') and k[:-1] + 'f' in out]:
        out[a[:-1] + 'c'] = out[a] - out[a[:-1] + 'f']
    return out


def by_pin(Y, pin):
    """Sums over the regions of every pin [replicas, pins]; None for a single pin. Pins without the nuclide are left out."""
    if pin is None or pin.max() == 0 or Y.shape[1] != pin.size:
        return None
    X = np.array([np.bincount(pin, y) for y in Y])
    return X[:, X.mean(0) > 0], np.flatnonzero(X.mean(0) > 0)


def gate(P, Z):
    """Pooled over replicas from the packs, or only the sum from the logs of runs that did not store it."""
    if all('gate' in z.files for z in Z):
        m, v = np.mean([z['gate'] for z in Z], 0), np.mean([z['gate_var'] for z in Z], 0) / len(Z)
        ok = v > 0
        x = m[ok] / v[ok] ** 0.5
        e = Z[0]['gate_edges']
        h = len(e)                                        # classes of balance.py: fuel and moderator of pin after pin
        w = np.flatnonzero(ok)[np.argsort(-np.abs(x))[:3]]
        nm = lambda c: ('fuel', 'moderator')[c // h % 2] + (f' of pin {c // h // 2} ' if len(m) > 2 * h else ' ') + (f'{e[c % h]:.3g}-{e[c % h + 1]:.3g} eV' if c % h < h - 1 else 'births')
        return (f'  gate: {ok.sum()} cells, chi2 per cell {np.mean(x ** 2):.2f} (1 +- {(2 / ok.sum()) ** 0.5:.2f}), sum {m.sum():+.1e} +- {(np.mean([z["gate_sum_var"] for z in Z]) / len(Z)) ** 0.5:.1e}; '
                + 'largest: ' + ', '.join(f'{nm(c)} {m[c]:+.1e} +- {v[c] ** 0.5:.1e}' for c in w))
    g = []
    for p in P:
        try:
            g += [[float(q) for q in r] for r in re.findall(r'^gate: .*chi2 per cell ([\d.]+), .*sum (\S+) \+- (\S+)', open(p[:-4] + '.log').read(), re.M)]
        except OSError:
            pass
    if not g:
        return None
    g = np.array(g)
    return f'  gate from {len(g)} logs: chi2 per cell of single runs {g[:, 0].mean():.2f}, sum {g[:, 1].mean():+.1e} +- {(g[:, 2] ** 2).sum() ** 0.5 / len(g):.1e}'


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('sets', nargs='+')
    ap.add_argument('--analog')
    ap.add_argument('--precompute', type=float, default=0.0)
    ap.add_argument('--pins', action='store_true', help='the rates of every pin')
    a = ap.parse_args()
    A = {}
    if a.analog:
        rows = [r for r in (json.load(open(p)) for p in sorted(glob.glob(a.analog))) if 'resp_mesh' in r]
        Ta = rows[0]['batches'] - rows[0]['inactive']
        ta = np.mean([r['time_active'] for r in rows]) / Ta
        for k in rows[0]['resp_mesh']:
            A[k] = np.array([r['resp_mesh'][k] for r in rows])
        for x in [k for k in A if k.endswith(':a') and k[:-1] + 'f' in A]:
            A[x[:-1] + 'c'] = A[x] - A[x[:-1] + 'f']
        kk = np.array([r['k'] for r in rows])
        print(f'analog: {len(rows)} replicas of {Ta} active batches, {ta:.2f} s each; k {kk.mean():.6f} +- {kk.std(ddof=1) / len(kk) ** 0.5:.6f}')
    for g in a.sets:
        P = sorted(glob.glob(g))
        if not P:
            print(f'{g}: no files')
            continue
        Z = [np.load(p) for p in P]
        n = len(Z)
        T = len(Z[0]['f']) - int(Z[0]['inactive'])
        I = int(Z[0]['inactive'])
        t = np.mean([float(z['time']) for z in Z])
        R = [rates(z) for z in Z]
        k = np.array([float(z['k']) for z in Z]) if 'k' in Z[0].files else np.full(n, np.nan)
        print(f'\n{re.sub(".*/", "", g)}: {n} replicas of {I} + {T} generations, {t:.2f} s each; k {k.mean():.6f} +- {k.std(ddof=1) / n ** 0.5:.6f}' if n > 1 else g)
        q_ = gate(P, Z)
        if q_:
            print(q_)
        print(f'  {"":9s}{"pin total":>13s} {"rel. se":>8s} {"V t pin":>9s} {"V t region":>10s}   {"- analog, %":>18s}   {"FOM pin [90 %]":>22s} {"with inactive":>13s} {"FOM median region":>18s}' + (f' {"median pin":>12s} {"worst sd":>8s}' if 'pin' in Z[0].files and Z[0]['pin'].max() > 0 else ''))
        cost, lines = {}, []
        pin = Z[0]['pin'] if 'pin' in Z[0].files else None
        for x in R[0]:
            Y = np.array([r[x] for r in R])
            W = Y.sum(1)
            if n < 2 or x == 'nf':
                continue
            v = W.var(ddof=1) / W.mean() ** 2 * T
            Y = Y[:, Y.mean(0) > 0]
            vr = Y.var(0, ddof=1) / Y.mean(0) ** 2 * T
            own = by_pin(np.array([r[x] for r in R]), pin)
            line = f'  {x:9s}{W.mean():13.6g} {(v / T / n) ** 0.5:8.1e} {v * t:9.2e} {np.median(vr) * t:10.2e}'
            if x in A:
                B = A[x]
                if pin is not None and pin.max() > 0:     # the mesh cells that hold fuel, in the order of the regions
                    some = np.flatnonzero(A['flux'].mean(0) > 0)
                    ap_ = by_pin(B[:, some], pin) if some.size == pin.size else None
                B = B[:, B.mean(0) > 1e-3 * B.mean(0).max()]
                C = B.sum(1)
                va = C.var(ddof=1) / C.mean() ** 2 * Ta
                vb = np.median(B.var(0, ddof=1) / B.mean(0) ** 2 * Ta)
                d, s = W.mean() / C.mean() - 1, ((v / T / n) + va / Ta / len(C)) ** 0.5
                q = va * ta / (v * t)
                lo, hi = q / fdist.ppf(0.95, len(C) - 1, n - 1), q / fdist.ppf(0.05, len(C) - 1, n - 1)
                line += f'   {100 * d:+.4f} +- {100 * s:.4f}   {q:6.1f} [{lo:5.1f}, {hi:5.1f}] {q * T / (T + I):13.1f} {vb * ta / (np.median(vr) * t):18.1f}'
                cost[x] = (va * ta, v * t, vb * ta, np.median(vr) * t)
                if own is not None and ap_ is not None:
                    u, c = own[0], ap_[0]
                    ru, rc = u.var(0, ddof=1) / u.mean(0) ** 2, c.var(0, ddof=1) / c.mean(0) ** 2
                    dp = u.mean(0) / c.mean(0) - 1
                    sp_ = (ru / n + rc / len(c)) ** 0.5
                    line += f' {np.median(rc * Ta * ta / (ru * T * t)):12.1f} {np.abs(dp / sp_).max():8.1f}'
                    lines += [f'    {x:9s} pin {q:3d} {m:13.6g}  se {1e2 * (r_ / n) ** 0.5:.4f} %   - analog {100 * e:+.4f} +- {100 * s_:.4f} %' for q, m, r_, e, s_ in zip(own[1], u.mean(0), ru, dp, sp_)]
            print(line)
        if a.pins:
            print('\n'.join(lines))
        if a.precompute and cost:
            c = np.array([cost[x] for x in cost if x not in ('U235:c', 'Pu239:c', 'Pu241:c')])
            fix = a.precompute + I * t
            print(f'  a statepoint with the preparation ({a.precompute:.0f} s) and {I} inactive generations; analog time / time here')
            for nm, q, es in (('pin total', 0, (1e-3, 3e-4, 1e-4)), ('median region', 2, (3e-3, 1e-3, 3e-4))):
                for e in es:
                    g = [cost[x][q] / e ** 2 / (fix + max(cost[x][q + 1] / e ** 2, t)) for x in cost]
                    al = (c[:, q].max() / e ** 2) / (fix + max(c[:, q + 1].max() / e ** 2, t))
                    print(f'    {nm:14s} to {100 * e:.2f} %: all {al:6.1f}   ' + ' '.join(f'{x} {v:.1f}' for x, v in zip(cost, g)))


if __name__ == '__main__':
    main()
