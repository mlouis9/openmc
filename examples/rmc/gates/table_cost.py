"""How small can the whole-fuel exact control's table be? (round 19)

The impulse control's table is the open-loop model fitted to runs on the same field (openloop_model.fit) and its
impulse response. Production fits it to 72 iid runs (166 process-hours). Here, for a target pack, the model is fitted
to k runs drawn from a law pack (k = 1, 2, 4, 8, 16, 72; several draws each), and, separately, to the other replicas
of the target itself (leave-one-out, the in-campaign version), and the controlled whole-fuel variance is compared.
    python gates/table_cost.py TARGET.npz LAW.npz
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hpc_control as hc  # noqa: E402
import impulse_control as ic  # noqa: E402
import openloop_model as om  # noqa: E402

runs, R, t = hc.runs_of(sys.argv[1])
law, _, tl = hc.runs_of(sys.argv[2])
T = len(runs[0]['B'])
v0 = R.var(ddof=1)
inn = {}


def Zs(M):
    g = ic.impulse(M, T=T)
    return np.array([(g * ic.innovations(r, M)['inj']).sum() for r in runs])


print(f'target {os.path.basename(sys.argv[1])}: {len(R)} replicas; law {os.path.basename(sys.argv[2])}: {len(law)} runs, '
      f'{tl:.1f} s per active generation')
rng = np.random.default_rng(1)
for k in (1, 2, 4, 8, 16, len(law)):
    rs = []
    for d in range(1 if k == len(law) else 6):
        sel = rng.choice(len(law), k, replace=False)
        try:
            Z = Zs(om.fit([law[i] for i in sel]))
            rs.append(((R - Z).var(ddof=1) / v0, np.mean(R - Z) - R.mean()))
        except Exception as e:  # too few runs for the fit
            print('   fit failed with', k, 'runs:', repr(e)[:120]); rs.append((np.nan, np.nan))
    rs = np.array(rs)
    print(f'  table from {k:3d} law runs ({k * tl * T / 3600:6.1f} process-hours): controlled/uncontrolled variance '
          f'median {np.nanmedian(rs[:, 0]):.3f} [{np.nanmin(rs[:, 0]):.3f}, {np.nanmax(rs[:, 0]):.3f}]')
# K-fold cross-fit within the target: no extra runs (each run's table from the others)
for K in (2, 6):
    Z = np.zeros(len(R))
    idx = np.random.default_rng(3).permutation(len(R))
    for f in range(K):
        te = idx[f::K]
        M = om.fit([runs[j] for j in range(len(R)) if j not in set(te)])
        g = ic.impulse(M, T=T)
        for i in te:
            Z[i] = (g * ic.innovations(runs[i], M)['inj']).sum()
    print(f'  {K}-fold cross-fit within the target (no extra cost): {(R - Z).var(ddof=1) / v0:.3f}, '
          f'mean shift {(np.mean(R - Z) - R.mean()) / np.sqrt(v0 / len(R)):+.2f} sd', flush=True)
