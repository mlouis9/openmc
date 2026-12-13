"""Look-ahead re-booking of the second-moment budget (patch 0096).

    python gates/sm_lookahead.py RUN.json   (a run with --sm-control, which records E^[B + M(C) | bank])

The isotropic, region-averaged table g cannot resolve a bank particle's direction, so the
expected-value tally of its next flight, E[B | z], varies with direction in a way M(bank)
does not see, and that variation is booked as flight noise. The expected-value pass gives,
for the actual bank, Mt(bank_n) = E^[B_n + M(C_n) | bank_n], a one-step look-ahead importance
that is exact in direction. Booking the bank with Mt instead of M keeps the telescoping exact:

    flight'    = B_n + M(C_n) - Mt(bank_n)          (the flights' own noise given the bank)
    formation  = Mt(bank_{n+1}) - M(X^sc_n)         (comb + the directions of the states entering the bank)

and the other increments are unchanged."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sm_budget as sb  # noqa: E402


def main(path):
    rows, q = sb.load(path)
    xa, Y, info = sb.components(rows, q)
    xb = sb.components(rows, q, '_b')[0]
    n, Q = Y.shape
    S = Y.sum(0) / Y.sum()
    P = (np.eye(Q) - np.outer(S, np.ones(Q))) / Y.sum(1).mean()
    R = [r for r in rows if r.get('sm')][info['align_offset']:info['align_offset'] + n + 1]
    pr = lambda X: (X @ P.T) / S
    g = lambda i, k, key: np.array(R[i]['sm'][k][key])
    out = {}
    for t_, sfx in (('a', ''), ('b', '_b')):
        Bt = np.array([g(i, 'sm', 'x') if False else R[i]['sm']['flight_tally'] for i in range(n)])
        Mt = np.array([np.array(R[i]['sm']['children_exp']['tally']) + np.array(R[i]['sm']['children_exp']['all' + sfx])
                       for i in range(n + 1) if i < len(R) and R[i]['sm'].get('children_exp')])
        x = xa if t_ == 'a' else xb
        new = {c: x[c].copy() for c in sb.COMP}
        Mc = np.array([g(i, 'children', 'all' + sfx) for i in range(n)])
        Msc = np.array([g(i, 'scaled', 'all' + sfx) for i in range(n)])
        new['flight'] = Bt + Mc - Mt[:n]
        m = min(n, len(Mt) - 1)
        form = np.zeros_like(Bt)
        form[:m] = Mt[1:m + 1] - Msc[:m]
        new['comb'] = form                       # formation replaces the comb
        out[t_] = {c: pr(v) for c, v in new.items()}
    comps = [c for c in sb.COMP if c not in ('inj:other',)]
    cv = lambda a, b: float(np.mean([np.cov(a[:, j], b[:, j])[0, 1] for j in range(Q)]))
    xc = lambda c1, c2: 0.5 * (cv(out['a'][c1][:-1], out['b'][c2][:-1]) + cv(out['b'][c1][:-1], out['a'][c2][:-1]))
    print(f'{os.path.basename(path)}: look-ahead booking, cross-table, relative shape units x1e-5 (n {n - 1})')
    tot = 0.0
    for c in comps:
        v = xc(c, c)
        tot += sum(xc(c, c2) for c2 in comps)
        lab = {'comb': 'formation (comb + bank directions)', 'flight': "flight' (given the bank)"}.get(c, c)
        print(f'  {lab:38s} {1e5 * v:8.3f}')
    print(f'  {"total within the generation":38s} {1e5 * tot:8.3f}')
    # amplitude channel removal for the injection, as in sm_budget
    return out


if __name__ == '__main__':
    main(sys.argv[1])
