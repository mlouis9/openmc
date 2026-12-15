"""Cross-fitted impulse-response controls of capture R from cell-level innovations.

For each fold, the empirical model (openloop_model.fit) is fitted on the other replicas; its
closed-loop map, linearized by finite differences about the deterministic mean trajectory, gives
g[n, j] = dR / d(innovation added to the bank's candidates in cell j at active generation n).
The control of a held-out replica is Z = sum_n g[n] . e_n with e_n its own innovations of a
chosen kind: comb (combed - scaled, exactly zero-mean), injection (about the other fold's
injection law, standing in for an independent precomputed table), flights (about the other
fold's K). R - beta Z with beta = 1 (no fit) and with beta fitted on the other fold.

    python gates/impulse_control.py DIR NAME ...
"""
import sys
import os
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import openloop_model as om  # noqa: E402


def impulse(M, T=120, eps=1e-4):
    C, K, X, Lc = M['C'], M['K'], M['X'], M['Lc']
    ft = np.arange(C) >= C // 2
    st = M['st']
    g = np.zeros((T, C))
    for n0 in range(T):
        B = C + 1
        m = np.tile(st['m30'].mean(0), (B, 1))
        a = np.tile(st['a30'].mean(0), (B, 1))
        k = np.full(B, st['k30'].mean())
        SF, SL = np.full(B, st['SF29'].mean()), np.full(B, st['SL29'].mean())
        num, den = np.zeros(B), np.zeros(B)
        for t in range(T):
            inj = M['i0'] + np.outer(a[:, 0] - M['abar'][0], M['Qa']) + np.outer(k - M['kbar'], M['Qk'])
            f = a @ X + m @ M['p']
            num += M['ell'] * a[:, 0] + M['D0'] + m @ M['c']
            den += f
            cand = inj + m @ K.T
            if t == n0:
                cand[1:] += eps * np.eye(C)
            loss = a @ Lc + m @ M['lb']
            SF += f
            SL += loss
            kn = SF / SL
            s_s, s_f = 1.0 / f, k / (kn * f)
            m = np.where(ft[None, :], cand * s_f[:, None], cand * s_s[:, None])
            a = np.column_stack([1.0 / f, st['kfield'] / (kn * f)])
            k = kn
        R = num / den
        g[n0] = (R[1:] - R[0]) / eps
    return g


def innovations(r, M):
    a0 = r['act0']
    m, inj, ch = r['m'][a0:], r['inj'][a0:], r['ch'][a0:]
    a, k = r['a'][a0:], r['k'][a0:]
    T = len(r['B'])
    e = dict(comb=(r['cb'] - r['sc'])[a0:][:T],
             inj=(inj - (M['i0'] + np.outer(a[:, 0] - M['abar'][0], M['Qa']) + np.outer(k - M['kbar'], M['Qk'])))[:T],
             fl=(ch - m @ M['K'].T)[:T])
    # the innovations enter the bank after scaling (combed = scaled + comb), the injection and
    # flights before it: scale those by s per tag
    C = m.shape[1]
    ft = np.arange(C) >= C // 2
    L = r
    return e


def main():
    d, names = sys.argv[1], sys.argv[2:]
    runs = [om.series(d, n) for n in names]
    R = np.array([(r['B'] + r['Ll'] + r['D']).sum() / r['f'][r['act0']:].sum() for r in runs])
    n = len(runs)
    idx = np.arange(n)
    folds = [idx[::2], idx[1::2]]
    kinds = ('comb', 'inj', 'fl')
    Z = {k: np.zeros(n) for k in kinds}
    for i, te in enumerate(folds):
        tr = folds[1 - i]
        M = om.fit([runs[j] for j in tr])
        g = impulse(M)
        for j in te:
            e = innovations(runs[j], M)
            for k in kinds:
                Z[k][j] = (g * e[k]).sum()
    v0 = R.var(ddof=1)
    print(f'{n} replicas: R {R.mean():.6f}, relvar/gen {v0 / R.mean() ** 2 * 120:.3e}')
    combos = [('comb',), ('inj',), ('fl',), ('comb', 'inj'), ('comb', 'inj', 'fl')]
    for cb in combos:
        z = sum(Z[k] for k in cb)
        b_fit = []
        Rb = np.zeros(n)
        for i, te in enumerate(folds):
            tr = folds[1 - i]
            zz = z[tr] - z[tr].mean()
            b = float(zz @ (R[tr] - R[tr].mean()) / (zz @ zz))
            b_fit.append(b)
            Rb[te] = R[te] - b * z[te]
        r1 = R - z
        print(f'{"+".join(cb):14s} corr(R,Z) {np.corrcoef(R, z)[0, 1]:+.2f}  var ratio beta=1 {r1.var(ddof=1) / v0:.3f}'
              f'  beta cross-fit {Rb.var(ddof=1) / v0:.3f} (beta {b_fit[0]:.2f}, {b_fit[1]:.2f})  mean shift {(r1.mean() - R.mean()) / np.sqrt(v0 / n):+.2f} sd')


if __name__ == '__main__':
    main()
