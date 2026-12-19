"""Zero-sum share of evaluator noise at a point (Volume III, test Z1).

Noise is the difference of two independent evaluations, n = R1 - R2, over a position's P outgoing
energy-direction states (pod_*.npz shape (NX, ND, NE), P = ND * NE). Per class, the DC ratio
    sum_x (sum_i n_i)^2 / sum_x sum_i n_i^2
is 1 for noise independent across the states (its sum grows as sqrt(P), so a fraction 1 - 1/P of the power cancels
on summing with no structure at all), 0 for noise that sums exactly to zero over the point and P for noise common
to all states; the zero-sum excess over the independent baseline is 1 - DC ratio. Also printed: the noise power relative to the residual signal
power (sum R1 R2). Volume III predicts the excess falls as the control directions increase, with q(Nq).
    python gates/zero_sum_noise.py DIR [DIR ...]
"""
import glob
import os
import sys

import numpy as np

CLASSES = [('mod thermal', True, 0), ('mod 4 eV-5.5 keV', True, 5), ('mod 5.5 keV-0.8 MeV', True, 6),
           ('fuel 4 eV-5.5 keV', False, 5)]
for D in sys.argv[1:]:
    Z = [np.load(p) for p in sorted(glob.glob(os.path.join(D, 'pod_*.npz')))]
    NX, ND, NE = Z[0]['shape']
    R1 = np.concatenate([z['R1'] for z in Z]).reshape(-1, NX, ND * NE)
    R2 = np.concatenate([z['R2'] for z in Z]).reshape(-1, NX, ND * NE)
    x = np.concatenate([z['x'] for z in Z]); g = np.concatenate([z['grp'] for z in Z])
    mod = np.hypot(x[:, 0], x[:, 1]) >= 0.4096
    P = ND * NE
    out = []
    for name, c, gg in CLASSES:
        s = (mod == c) & (g == gg)
        if s.sum() < 5:
            continue
        n = R1[s] - R2[s]
        dc = (n.sum(2) ** 2).sum() / (n ** 2).sum()
        sig = (R1[s] * R2[s]).sum()
        out.append(f'{name} n{s.sum()} DC {dc:.2f} noise/signal {(n ** 2).sum() / 2 / sig:.2f}')
    print(f'{os.path.basename(D.rstrip("/")):12s} P {P}: ' + ' | '.join(out))
