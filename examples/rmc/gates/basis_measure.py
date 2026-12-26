"""Which representation absorbs the production residual, in production's measure (round 9's clean snapshots).

Reads POD snapshots (gates/pod_defect_g30.py) with the add-back dumps of the same call (hd_k_001.npz in the
same directory) and prints, per class (fuel / moderator x field group), the fraction of the snapshot residual
left after fitting each representation on one evaluation and scoring it on the independent other:
  snap K       per region (the snapshot's two positions share coefficients), per design energy, local-frame
               harmonics K (P0, CYL1 = P0 + Om.er, P1, CYL2, P2, CYL3, CYL4; CYL = the harmonics even in
               Om.et and Om.ez, i.e. symmetric about the pin's radial direction)
  perpos K     a separate value at each position (any within-region spatial shape)
  eblock k     one coefficient shared by k consecutive design energies
  shell N K    one coefficient per (radial shell, design energy) shared by every snapshot in the shell: the
               degrees of freedom of a cylindrical cell calculation
Weights: production's |w| per state, and production's energy distribution within each class (gates/snapmeasure.py).

    python3 gates/basis_measure.py hpc_out7/clean
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import snapmeasure as sm   # noqa: E402

D = sys.argv[1]
S = sm.Snaps(D)
CL = S.classes()
for ew in (False, True):
    print(f'\n=== energy weights: {"production" if ew else "design (log-uniform)"} ===')
    print(f"{'':30s} " + ' '.join(f'{nm:>6s}' for nm, _ in CL))
    print(f"{'share |w|':30s} " + ' '.join(f'{(S.w[s].sum() / S.w.sum()):6.3f}' for _, s in CL))
    rep = lambda name, res: print(f'{name:30s} ' + ' '.join(f'{S.score(res, s, ew):6.3f}' for _, s in CL), flush=True)
    rep('noise', S.noise_res())
    for k in ('P0', 'CYL1', 'P1', 'CYL2', 'P2', 'CYL3', 'CYL4'):
        rep(f'snap {k}', sm.fit_per_snapshot(S, k))
    for k in ('P0', 'CYL2', 'CYL3'):
        rep(f'perpos {k}', sm.fit_per_snapshot(S, k, perpos=True))
    for eb in (2, 3, 4):
        rep(f'snap CYL3 eblock {eb}', sm.fit_per_snapshot(S, 'CYL3', eblock=eb))
    for nb in (8, 16, 32, 64):
        edges = np.concatenate([np.linspace(0, sm.RF, nb // 2 + 1)[1:-1], [sm.RF],
                                np.geomspace(sm.RF, 2.13, nb // 2 + 1)[1:-1]])
        for k in ('P0', 'CYL3', 'CYL4'):
            rep(f'shell {nb:2d} {k}', sm.fit_shell_shared(S, k, edges))
