import json, sys, numpy as np
def load(p):
    R = json.load(open(p))['replicas'][0]
    q = R['ray_qoi']; na = q['n_active']; rows = R['rows'][-na:]
    d = dict(k=np.array([x['k_balance'] for x in rows]),
             f=np.array([x['f'] for x in rows]), loss=np.array([x['loss'] for x in rows]),
             W=np.array([x['W_abs'] for x in rows]),
             inj=np.array([sum(x['inj']['inj_net']) for x in rows]))
    for c in ('D_gen', 'L_gen', 'B_gen'):
        d[c] = np.array(q[c])
    return d
def comp(a, b):
    out = {}
    for c in ('k', 'f', 'loss', 'W', 'inj'):
        out[c] = np.corrcoef(a[c], b[c])[0, 1]
    for c in ('D_gen', 'L_gen', 'B_gen'):
        A, B = a[c], b[c]
        out[c + '_tot'] = np.corrcoef(A.sum(1), B.sum(1))[0, 1]
        out[c + '_pin'] = np.nanmean([np.corrcoef(A[:, j], B[:, j])[0, 1] for j in range(A.shape[1])])
    return out
if __name__ == '__main__':
    p = sys.argv[1:]
    for a, b in zip(p[0::2], p[1::2]):
        o = comp(load(a), load(b))
        print(a.split('/')[-1], b.split('/')[-1], {k: round(float(v), 3) for k, v in o.items()})
