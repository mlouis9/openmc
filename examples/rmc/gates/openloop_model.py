"""Empirical linear-noise model of the production iteration, and its open-loop deflated variant
(synthesis S2), fitted from cell logs and ray-QOI snapshots of iid replicas alone.

Unlike lnm.py (atlas blocks, one run), every block here is a regression over the logged
generations of many replicas, using the identities the cell log satisfies exactly:

    scaled_n = (inj_n + children_n) * s_n (s_s on tag s, s_f on tag f),  bank_{n+1} = combed_n,
    f_n = a_n . X + P_B,n,   k_{n+1} = sum_{j>=29} f_j / sum_{j>=29} loss_j  (balance, reset 29)

Blocks:  children_n = K m_n + e_fl        (m = signed bank per cell)
         inj_n      = i0 + Qa (a_s - abar) + Qk (k - kbar) + e_inj
         P_B,n      = p . m_n + e_P,  loss_n = a_n . Lc + lb . m_n + e_L
         Braw_n     = c . m_n + e_B,  Lraw_n = ell a_s,n + e_lane,  Draw_n = D0 + e_D
         combed_n   = scaled_n + e_cb
with the residuals e (all generations, all replicas) resampled jointly per generation.

Variants simulated (replicas of 120 active generations from the logged state at 30):
  closed   the production iteration (1/f scaling, a = b/f, balance k): the validation against
           the measured replica variance of R
  open     no estimated quantity feeds transport: a = abar, k = kbar, s = 1
  open+d   open with a rank-one deflation P = I - u v^T of the fundamental of K, the removed
           coefficient booked deterministically
  open+ds  open+d with the sink sampled as particles (noise of a sampled Q-shaped sink with
           the bank's particle count)
The capture estimate of every variant is R = sum_n num_n / sum_n den_n with num = Lraw + Draw +
Braw and den = f, as in capture_replicas.py.

    python gates/openloop_model.py DIR NAME1 NAME2 ...   (DIR holds NAME.cells.npz, NAME.qoi.json)
"""
import json
import os
import sys

import numpy as np

CF = os.environ.get('RMC_CONST_FIXED', os.path.join(os.environ.get('ROOT', '/home/claude/vwork'), 'g30', 'const_fixed_u238.json'))
RESET = 29


def series(d, name):
    L = np.load(os.path.join(d, name + '.cells.npz'))
    q = json.load(open(os.path.join(d, name + '.qoi.json')))
    F = np.array(q['F_gen'])
    N = len(F)
    raw = lambda k: np.array(q[k])[-N:].sum(1) * F
    n = L['n'].astype(int)
    f, kn = L['f'], L['k_next']
    SF = np.cumsum(f[RESET:])
    loss = np.full(len(n), np.nan)
    loss[RESET:] = np.diff(np.concatenate([[0.0], SF / kn[RESET:]]))
    g = lambda k: L[k][:, 0]
    return dict(n=n, m=g('bank'), inj=g('inj'), ch=g('children'), sc=g('scaled'), cb=g('combed'),
                a=L['a'], k=L['k'], kn=kn, f=f, b=L['b'], PB=L['P_B'], loss=loss,
                B=raw('B_gen'), Ll=raw('Ll_gen'), D=raw('Dl_gen'), act0=int(np.flatnonzero(n == 30)[0]))


def fit(runs, ridge=1e-6):
    cf = json.load(open(CF))
    X, Lc = np.array(cf['X']), np.array(cf['L'])
    A = [r['act0'] for r in runs]
    cat = lambda k, sl=slice(None): np.concatenate([r[k][a:][sl] for r, a in zip(runs, A)])
    m, ch, inj = cat('m'), cat('ch'), cat('inj')
    a, k = cat('a'), cat('k')
    C = m.shape[1]
    # transfer, ridge-regularized least squares on the bank (zero intercept: children of bank flights)
    G = m.T @ m
    K = np.linalg.solve(G + ridge * np.trace(G) / C * np.eye(C), m.T @ ch).T
    abar, kbar = a.mean(0), k.mean()
    Xd = np.column_stack([np.ones(len(a)), a[:, 0] - abar[0], k - kbar])
    co, *_ = np.linalg.lstsq(Xd, inj, rcond=None)
    i0, Qa, Qk = co[0], co[1], co[2]
    PB, loss, B = cat('PB'), cat('loss'), np.concatenate([r['B'] for r in runs])
    Ll, D = np.concatenate([r['Ll'] for r in runs]), np.concatenate([r['D'] for r in runs])
    p, *_ = np.linalg.lstsq(m, PB - PB.mean() * 0, rcond=None)
    lb, *_ = np.linalg.lstsq(m, loss - a @ Lc, rcond=None)
    c, *_ = np.linalg.lstsq(m, B, rcond=None)
    ell = float((Ll * a[:, 0]).sum() / (a[:, 0] ** 2).sum())
    D0 = float(D.mean())
    E = dict(fl=ch - m @ K.T, inj=inj - (i0 + np.outer(a[:, 0] - abar[0], Qa) + np.outer(k - kbar, Qk)),
             cb=cat('cb') - cat('sc'), P=PB - m @ p, L=(loss - a @ Lc) - m @ lb, B=B - m @ c,
             lane=Ll - ell * a[:, 0], D=D - D0)
    Ej = np.column_stack([E['fl'] + E['inj'], E['cb'], E['P'], E['L'], E['B'], E['lane'], E['D']])
    Ej -= Ej.mean(0)
    st = dict(m30=np.array([r['m'][r['act0']] for r in runs]), a30=np.array([r['a'][r['act0']] for r in runs]),
              k30=np.array([r['k'][r['act0']] for r in runs]),
              SF29=np.array([r['f'][RESET:r['act0']].sum() for r in runs]),
              SL29=np.array([r['loss'][RESET:r['act0']].sum() for r in runs]),
              kfield=float(np.mean(cat('b')[:, 1] * k)))
    R_runs = np.array([(r['B'] + r['Ll'] + r['D']).sum() / r['f'][r['act0']:].sum() for r in runs])
    return dict(K=K, i0=i0, Qa=Qa, Qk=Qk, abar=abar, kbar=kbar, p=p, lb=lb, c=c, ell=ell, D0=D0,
                X=X, Lc=Lc, E=Ej, C=C, st=st, R_runs=R_runs, Eparts=E)


def simulate(M, variant='closed', nsim=4000, T=120, seed=11, sink_count=1.0e5, burn=0):
    rng = np.random.default_rng(seed)
    C, K, X, Lc = M['C'], M['K'], M['X'], M['Lc']
    ft = np.arange(C) >= C // 2
    E = M['E']
    st = M['st']
    pick = rng.integers(0, len(st['k30']), nsim)
    m = st['m30'][pick].copy()
    a = st['a30'][pick].copy() if variant == 'closed' else np.tile(M['abar'], (nsim, 1))
    k = st['k30'][pick].copy() if variant == 'closed' else np.full(nsim, M['kbar'])
    SF, SL = st['SF29'][pick].copy(), st['SL29'][pick].copy()
    # offsets so the open variants keep the same mean injection as the closed run's mean state
    if variant != 'closed':
        w, V = np.linalg.eig(K)
        j = np.argmax(w.real)
        u = V[:, j].real
        wl, Vl = np.linalg.eig(K.T)
        v = Vl[:, np.argmax(wl.real)].real
        u, v = u / np.linalg.norm(u), v / (v @ u / np.linalg.norm(u)) / np.linalg.norm(u)
        P = np.eye(C) - np.outer(u, v)
        lam1 = w[j].real
    if burn:
        # start every replica from the mean logged state and run the model itself for `burn`
        # generations (the balance sums restart one generation before scoring, as in production)
        m[:] = st['m30'].mean(0)
        if variant == 'closed':
            a[:], k[:] = st['a30'].mean(0), st['k30'].mean()
        SF[:], SL[:] = st['SF29'].mean(), st['SL29'].mean()
    num = np.zeros(nsim)
    den = np.zeros(nsim)
    netw = np.zeros((nsim, T))
    for t in range(-burn, T):
        if burn and t == -1:
            SF[:] = 0.0
            SL[:] = 0.0
        score = t >= 0
        z = E[rng.integers(0, len(E), nsim)]
        e_c, e_cb = z[:, :C], z[:, C:2 * C]
        e_P, e_L, e_B, e_ln, e_D = z[:, 2 * C], z[:, 2 * C + 1], z[:, 2 * C + 2], z[:, 2 * C + 3], z[:, 2 * C + 4]
        inj = M['i0'] + np.outer(a[:, 0] - M['abar'][0], M['Qa']) + np.outer(k - M['kbar'], M['Qk'])
        f = a @ X + m @ M['p'] + e_P
        if score:
            num += M['ell'] * a[:, 0] + e_ln + M['D0'] + e_D + m @ M['c'] + e_B
            den += f
            netw[:, t] = m.sum(1)
        cand = inj + m @ K.T + e_c
        if variant == 'closed':
            loss = a @ Lc + m @ M['lb'] + e_L
            SF += f
            SL += loss
            kn = SF / SL
            s_s, s_f = 1.0 / f, k / (kn * f)
            cand = np.where(ft[None, :], cand * s_f[:, None], cand * s_s[:, None])
            m = cand + e_cb
            a = np.column_stack([1.0 / f, M['st']['kfield'] / k * k / (kn * f)])
            k = kn
        else:
            m = cand + e_cb
            if variant in ('open+d', 'open+ds'):
                s = m @ v
                m = m - np.outer(s, u)
                if variant == 'open+ds':
                    # the sink sampled as sink_count particles of shape |u|: per-cell multinomial
                    # noise of total weight |s| sum|u|
                    W = np.abs(s) * np.abs(u).sum()
                    pr = np.abs(u) / np.abs(u).sum()
                    noise = rng.standard_normal((nsim, C)) * np.sqrt(pr * (1 - pr) / sink_count)[None, :]
                    m = m - (W[:, None] * noise) * np.sign(u)[None, :] * np.sign(s)[:, None]
    R = num / den
    out = dict(R=R, relvar_gen=R.var(ddof=1) / R.mean() ** 2 * T, Rmean=R.mean(), netw_sd=netw.std(1).mean(),
               netw_end_sd=netw[:, -1].std())
    if variant != 'closed':
        out['lam1'] = lam1
    return out


def main():
    d, names = sys.argv[1], sys.argv[2:]
    runs = [series(d, n) for n in names]
    M = fit(runs)
    w = np.sort(np.abs(np.linalg.eigvals(M['K'])))[::-1]
    print(f'{len(runs)} replicas; |eig K| leading', ' '.join(f'{x:.3f}' for x in w[:6]))
    R = M['R_runs']
    print(f'measured: R {R.mean():.6f}, relvar/gen {R.var(ddof=1) / R.mean() ** 2 * 120:.3e} (n={len(R)})')
    for v in ('closed', 'open', 'open+d', 'open+ds'):
        o = simulate(M, v)
        print(f'{v:8s} R {o["Rmean"]:.6f} relvar/gen {o["relvar_gen"]:.3e} net weight sd in run {o["netw_sd"]:.3f}'
              f' end sd {o["netw_end_sd"]:.3f}' + (f' lam1 {o["lam1"]:.4f}' if 'lam1' in o else ''))
    np.savez('/tmp/openloop_fit.npz', **{k: v for k, v in M.items() if isinstance(v, np.ndarray)})


if __name__ == '__main__':
    main()
