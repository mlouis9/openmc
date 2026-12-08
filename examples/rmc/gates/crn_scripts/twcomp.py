import json, sys, numpy as np
def comp(p):
    R = json.load(open(p))['replicas'][0]
    q, qt = R['ray_qoi'], R['twin']['ray_qoi']; na = q['n_active']; rows = R['rows'][-na:]
    out = {}
    for c in ('k_balance', 'f', 'loss', 'W_abs'):
        a = np.array([x[c] for x in rows]); b = np.array([x['twin'][c] for x in rows])
        out[c] = np.corrcoef(a, b)[0, 1]
    a = np.array([x['twin']['inj_net'][0] for x in rows if 'inj_net' in x['twin']])
    b = np.array([x['twin']['inj_net'][1] for x in rows if 'inj_net' in x['twin']])
    if len(a) > 2: out['inj'] = np.corrcoef(a, b)[0, 1]
    out['pair_share'] = np.mean([x['twin'].get('pair_share', 0) for x in rows])
    for c in ('D_gen', 'L_gen', 'B_gen'):
        A, B = np.array(q[c]), np.array(qt[c])
        out[c + '_tot'] = np.corrcoef(A.sum(1), B.sum(1))[0, 1]
        out[c + '_pin'] = np.nanmean([np.corrcoef(A[:, j], B[:, j])[0, 1] for j in range(A.shape[1])])
    return out
for p in sys.argv[1:]:
    print(p.split('/')[-1], {k: round(float(v), 3) for k, v in comp(p).items()})
