import json, numpy as np, os
R7 = '/home/claude/vwork/r7'; REF = 0.71134
sd_a, t_a = 0.000435, 398.0   # per replica (100 active of 120 batches)
fa = 1 / (sd_a ** 2 * t_a)
QUIET = dict(fwd_i=6.94, fwd_sys=6.94, hyb_i=9.22, bwc_i=9.13, bw_i=9.44)
def metrics(run, lo=40, hi=None, tq=None):
    d = json.load(open(f'{R7}/{run}.json')); rows = d['replicas'][0]['rows']; act = rows[lo:hi]
    kb = np.array([x['k_balance'] for x in act]); s = kb.std(ddof=1); lag = np.corrcoef(kb[:-1], kb[1:])[0, 1]
    tau = (1 + max(lag, 0)) / (1 - max(lag, 0)); N = len(act)
    pred = s * np.sqrt(tau / N)
    lr = [x['cancel']['long_ray'] for x in act]
    g = lambda k: np.mean([l.get(k, 0.0) for l in lr])
    W0s = g('s_bw_abs') + g('s_rays_abs') + g('s_T3_abs') + g('s_T4_abs') + g('s_hyb_abs')
    W0f = g('f_rays_abs') + g('f_T3_abs') + g('f_T4_abs')
    W = np.mean([x['W_abs'] for x in act])
    T_c = np.mean([x['time'] for x in rows])
    k_final = rows[-1]['k_next'] if False else None
    # reported k: cumulative balance after last generation
    fs = np.array([x['f'] for x in rows[39:]]); Ls = np.array([x['loss'] for x in rows[39:]])
    k_hat = fs.sum() / Ls.sum()
    tq = tq or QUIET.get(run)
    T_tot = tq * len(rows) if tq else None
    fom = (1 / (pred ** 2 * T_tot)) / fa if tq else None
    fom_as = (0.00435 ** 2 * (398.0 / 120)) / (s ** 2 * tau * tq) if tq else None
    e2 = [x['cancel'].get('exact2', {}) for x in act]
    return dict(run=run, W0=W0s + W0f, W0s=W0s, W=W, eta=W / (W0s + W0f), sd=1e5 * s, lag=lag, tau=tau, sig=1e5 * pred,
                dk=1e5 * (k_hat - REF), T_cont=T_c, T_quiet=tq, fom=fom, fom_as=fom_as, removed=np.mean([1 - e.get('W_cand_after', 0) / max(e.get('W_cand_before', 1e-30), 1e-30) for e in e2]),
                n=N)
if __name__ == '__main__':
    import sys
    for r in sys.argv[1:]:
        if os.path.exists(f'{R7}/{r}.json'):
            m = metrics(r)
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in m.items()})
