"""Convert production capture runs to rmc.predictive.operation-log.v1 (pipeline stage 4).

    python gates/to_operation_log.py OUT.npz RUN.json ... --theory /path/to/rmc_predictive [--group-by replica|config]

Per replica the horizon is every generation, inactive included, because the
accumulated lane ratio uses all of them. The state at boundary t is the reduced
transport coordinate vector entering generation t:

    [a_s, a_f, k, f/f_mean, sum_s, sum_f, W_abs, bank size / 1e4]

where a, k and f are the amplitudes, eigenvalue and production of the
generation that the row records and sum_s, sum_f, W_abs are the signed and
absolute bank weights after it (the next boundary's bank). The score of
generation n is its share of the ratio response, F_n y_n / sum_m F_m with
y_n = B_n + L_n + D_n in the normalized writer convention (raw = normalized x F
once), and zero in inactive generations, so the reported response is the sum of
the scores with a zero terminal map (exact identity). The lane ingredients are
the logged S-contracted integrals [g, tag, region] flattened to components, with
each region's track length repeated for both tags. Costs are the per-generation
wall times.

All replicas on one field share the field build and the fixed constants, so a
calibration on them is conditional on the field; --group-by replica treats the
replicas as exchangeable given the field (metadata records the shared field)."""
import os
import argparse
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vr_analyze import load  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('out')
ap.add_argument('runs', nargs='+')
ap.add_argument('--theory', required=True)
ap.add_argument('--group-by', default='replica', choices=['replica', 'config'])
ap.add_argument('--cells', action='store_true',
                help='append the bank signed weight per (tag, energy band, fuel/moderator) cell from RUN.cells.npz '
                     '(RMC_CELL_LOG) to the states: the physical coordinates of the slow mode')
a = ap.parse_args()
sys.path.insert(0, a.theory)
from operation_log import OperationLog, save_operation_log  # noqa: E402

S, Sc, Rr, G, LI, LL, C = [], [], [], [], [], [], []
names = []
for i, path in enumerate(a.runs):
    r = load(path)
    q = r['ray_qoi']
    rows = r['rows']
    H = len(rows)
    F = np.array(q['F_gen'])
    N = len(F)
    y = (np.array(q['B_gen']).sum(1) + np.array(q['Ll_gen']).sum(1)[-N:] + np.array(q['Dl_gen']).sum(1)[-N:])
    fm = np.mean([x['f'] for x in rows])
    st = np.array([[x['a_s'], x['a_f'], x['k'], x['f'] / fm, x['sum_s'], x['sum_f'], x['W_abs'], x['size'] / 1e4]
                   for x in rows], float)
    states = np.vstack([st[:1], st])                  # boundary 0 repeats the first generation's inputs
    if a.cells:
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        import cells as cells_
        cl = np.load(path.replace('.json', '.cells.npz'))
        assert len(cl['n']) == H, (path, len(cl['n']), H)
        # signed bank weight entering each generation and leaving the last, cells merged over radial
        # classes into fuel (r < 0.4096) and moderator: [boundary, tag x band x {fuel, moderator}]
        fuel = cells_.R_EDGES[1:] <= 0.4096 + 1e-12
        def red(x):
            x = x.reshape(2, cells_.NE, cells_.NR)
            return np.concatenate([x[:, :, fuel].sum(-1), x[:, :, ~fuel].sum(-1)], axis=-1).reshape(-1)
        cw = np.array([red(b[0]) for b in cl['bank']] + [red(cl['combed'][-1][0])])
        states = np.hstack([states, cw])
    sc = np.zeros((H, 1))
    sc[H - N:, 0] = F * y / F.sum()
    I = np.array(q['lane_I_gen'], float)              # [H, 2, R]
    ln = np.array(q['lane_length_gen'], float)        # [H, R]
    assert I.shape[0] == H, (path, I.shape, H)
    S.append(states)
    Sc.append(sc)
    Rr.append([sc.sum()])
    LI.append(I.reshape(H, -1))
    LL.append(np.repeat(ln[:, None, :], 2, axis=1).reshape(H, -1))
    C.append([x['time'] for x in rows])
    names.append(path.split('/')[-1].split('.')[0])
    G.append(i if a.group_by == 'replica' else 0 if names[-1].startswith(('s1r', 'iidr')) else 1)
log = OperationLog(states=np.array(S), scores=np.array(Sc), terminal=np.zeros((1, np.array(S).shape[2])),
                   replica_group=np.array(G), reported_response=np.array(Rr), lane_integrals=np.array(LI),
                   lane_lengths=np.array(LL), costs=np.array(C),
                   metadata=dict(source='cf-0110 g30 U-238 capture replicas, F1 configuration', replicas=names,
                                 shared_field='g30 r2 RESOLVE field, const_fixed_u238.json (common to all replicas)',
                                 states=['a_s', 'a_f', 'k', 'f/f_mean', 'sum_s', 'sum_f', 'W_abs', 'size/1e4']
                                 + ([f'{t}E{e}{z}' for t in 'sf' for e in range(6) for z in ('fuel', 'mod')] if a.cells else []),
                                 response='U-238 capture R = sum F(B+L+D)/sum F'))
save_operation_log(a.out, log)
print(f'wrote {a.out}: replicas {len(names)}, horizon {np.array(Sc).shape[1]}, states {np.array(S).shape[2]}, '
      f'lane components {np.array(LI).shape[2]}')
