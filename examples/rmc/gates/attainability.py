"""What figure of merit each combination of improvements allows (round 25's report, Section on attainability).

A run's variance per generation is a sum of parts V_i / x_i, each sampled at an effort x_i that costs c_i x_i seconds.
Scaling every effort up makes the fixed cost negligible, and the best split of the rest gives
    min V t = (sum_i sqrt(V_i c_i))^2,
so a part limits the method through sqrt(V_i c_i), not through its share of the variance. V_i: the budget of
gates/value_lab.py and the replicas' logs, scaled to the measured total. c_i: the round-14 cost model at production's
allocation. Balancing leaves the shares of gates/value_lab.py; a residual smaller by rho multiplies the injection's
and the bank's parts by rho^2 and leaves the difference term, which samples a property of the evaluator."""
import numpy as np

AN = dict(whole=1.747e-4 * 2.33, region=2.15 * 1.128e-4 * 15.3)          # analog: relative variance x seconds
C = dict(inj=6.8, bank=3.0, diff=2.6)                                      # s per generation at production's effort
V = dict(whole=dict(inj=1.32e-5, bank=0.98e-5, diff=0.40e-5),
         region=dict(inj=3.8e-5, bank=5.6e-5, diff=1.9e-5))
BAL = dict(whole=dict(inj=0.28, bank=0.20, diff=1.0), region=dict(inj=0.83, bank=0.80, diff=1.0))


def fom(q, rho=1.0, bal=False, d=1.0):
    s = 0.0
    for p, v in V[q].items():
        f = (BAL[q][p] if bal else 1.0) * (d if p == 'diff' else rho ** 2)
        s += np.sqrt(v * f * C[p])
    return AN[q] / s ** 2


if __name__ == '__main__':
    print(f'{"":44s} {"whole fuel":>10s} {"region":>8s}')
    for nm, kw in (('production, best allocation', {}), ('+ balancing', dict(bal=True)), ('+ difference term / 10', dict(bal=True, d=0.1)),
                   ('residual x 0.3 alone', dict(rho=0.3)), ('residual x 0.3 + balancing', dict(rho=0.3, bal=True)),
                   ('residual x 0.3 + balancing + diff / 4', dict(rho=0.3, bal=True, d=0.25)),
                   ('residual x 0.3 + balancing + diff / 10', dict(rho=0.3, bal=True, d=0.1)),
                   ('residual x 0.45 + balancing + diff / 10', dict(rho=0.45, bal=True, d=0.1)),
                   ('residual x 0.3 + diff / 10, no balancing', dict(rho=0.3, d=0.1))):
        print(f'{nm:44s} {fom("whole", **kw):10.1f} {fom("region", **kw):8.1f}')
    for q in ('whole', 'region'):
        r = np.linspace(0.05, 1, 400)
        for d in (1.0, 0.1):
            ok = r[[fom(q, x, True, d) >= 20 for x in r]]
            print(f'{q}: 20x with balancing and the difference term x {d}: residual scale <= {ok.max():.2f}' if len(ok) else f'{q}: 20x out of reach with the difference term x {d}')
