"""Where production injects residual weight, in production's own measure (round 9).

The add-back dump hd_K_001.npz (RMC_HYB_DUMP, written by gates/pod_defect_g30.py runs) holds every
add-back state of one call: position r, energy E, the residual estimate D (evaluator noise included)
and the proposal density dens, so the state's injected weight is w = D / dens. Reported by material
class and energy band: share of sum|w|, share of sum (w g)^2 with g the coarse capture injection
importance of the empirical model (needs an iid pack), and net/abs within the band. Unlike the POD
snapshots' design (energies log-uniform across each group), this is the measure production samples.
    python gates/injected_weight.py IID_PACK.npz DIR [DIR ...]
"""
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cells  # noqa: E402
import hpc_control as hc  # noqa: E402
import impulse_control as ic  # noqa: E402
import openloop_model as om  # noqa: E402

M = om.fit(hc.runs_of(sys.argv[1])[0])
gimp = ic.impulse(M, T=120).mean(0)
edges = [1e-5, 1e-3, 0.058, 0.625, 4, 5530, 8.21e5, 2e7]
for D in sys.argv[2:]:
    w, E, r, G = [], [], [], []
    for p in sorted(glob.glob(os.path.join(D, 'hd_*_001.npz'))):
        d = np.load(p)
        w.append(d['D'] / d['dens']); E.append(d['E']); r.append(np.hypot(d['r'][:, 0], d['r'][:, 1]))
        G.append(gimp[cells.index(d['r'], d['E'], np.zeros(len(d['E']), int))])
    if not w:
        continue
    w, E, r, G = map(np.concatenate, (w, E, r, G))
    mod = r >= 0.4096
    A, S = np.abs(w).sum(), ((w * G) ** 2).sum()
    print(f'{os.path.basename(os.path.normpath(D))}: {len(w)} states, |w| per state {np.abs(w).mean():.3e}')
    print('  class  energy (eV)            |w| share  (w g)^2 share  net/abs')
    for c, cn in ((False, 'fuel'), (True, 'mod')):
        for a, b in zip(edges[:-1], edges[1:]):
            s = (mod == c) & (E >= a) & (E < b)
            if s.sum():
                print(f'  {cn:5s} {a:9.3g}-{b:<9.3g} {np.abs(w[s]).sum() / A:12.3f} {((w[s] * G[s]) ** 2).sum() / S:14.3f} '
                      f'{w[s].sum() / max(np.abs(w[s]).sum(), 1e-300):+8.3f}')
