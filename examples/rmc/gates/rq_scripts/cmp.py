import json, sys, numpy as np
sys.path.insert(0, '/home/claude/ommc/examples/rmc/gates')
import crn_pair as c
T = '/home/claude/vwork/water/tq/'
for name in sys.argv[1:]:
    R = json.load(open(T + name + '.json'))['replicas'][0]
    q = R['ray_qoi']; na = q['n_active']; rows = R['rows'][-na:]
    Y = np.array(q['L_gen']) + np.array(q['D_gen']) + np.array(q['B_gen'])
    S = c.shape(Y); m = S.mean(0); Z = S / m
    s = np.sqrt(np.mean(Z.var(0, ddof=1)))
    tau = c.tau_int(Z)
    k = np.array([x['k_balance'] for x in rows])
    ek, tk = c.err(k)
    t = np.mean([x['time'] for x in rows])
    W = np.mean([x['W_abs'] for x in rows])
    fom_rel = 1.0 / (s ** 2 * tau * t)
    kf = R.get('const_balance', {}).get('k_final')
    print(f'{name:12s} pin s/gen {100*s:.3f}%  tau {tau:.2f}  k sd/gen {1e5*k.std(ddof=1):.0f} pcm  tau_k {tk:.2f}  '
          f'k err {1e5*ek[0] if hasattr(ek,"__len__") else 1e5*ek:.0f}  t/gen {t:.1f}s  W {W:.2f}  1/(s2 tau t) {fom_rel:.3f}  k_final {kf}')
