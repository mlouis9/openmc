"""Coarse linear-noise model of the production iteration (patch 0106, research program Phase A).

The atlas treats every particle on its own. The iteration couples the particles of a
generation through its normalization by f, the field amplitude a = b / f and the injection's
dependence on a, and it carries the bank's signed weight from one generation to the next. In
coarse cells (cells.py: tag x energy band x radial class) the bank's signed sums m_n and the
amplitudes a_n follow, to first order,

    m_{n+1} = i(a_n) + K m_n - m_bar df_n + xi_n,    df_n = X . da_n + p . dm_n + eps_P
    a_{n+1} = b / f_n                                 (da_{n+1} = - b df_n)
    R_n f_n = a_n . l + D_n + c . m_n + eps_B         (the ray-QOI estimator)

with K the cells' transfer by one production flight, p and c the bank flights' production and
response scores per unit weight, Q_a = di/da the injection's dependence on the amplitudes, X
the field's production per unit amplitude and l its low part. The asymptotic variance of the
mean of R per generation is the spectral density at zero frequency of the linear system,

    S(0) = G Sigma_xi G^T + 2 G Cov(xi, eta) + Var(eta),   G = h (I - A)^{-1},

with h = (c - R p, l - R X) / R and eta = (eps_B - R eps_P + eps_D) / R the generation's own
scoring noise.

Blocks and where they come from (none is fitted to the estimator's own variance):
  K, its per-unit-weight children covariance   production children of dumped generations
                                               (RMC_RW_DUMP with the bank of RMC_INJ_DUMP)
  c, p and their covariance with the children  lab one-flight expected-value scores of the
                                               dumped bank (atlas per site)
  Q_a, i_bar, m_bar                            the run's cell log: the injection is a
                                               deterministic function of a plus its noise,
                                               regressed over generations (a field property)
  injection noise                              the residual of that regression, and the
                                               independent-state sum of w^2 per cell
  comb noise                                   Bernoulli remainders of the dumped pre-comb
                                               population
  X, l, R, D's variance                        const_fixed, the run's low part and D series

    python gates/lnm.py blocks FIELD_DIR CELL_LOG PREFIX GENS OUT.npz
    python gates/lnm.py predict BLOCKS.npz RUN.json [--var-D V]"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cells  # noqa: E402

C = cells.NC


def transfer(prefix, gens):
    """K and the children's per-unit-weight covariance from production children."""
    rows_t, rows_c, rows_w = [], [], []
    for g in gens:
        rw = np.load(f'{prefix}rw_{g:03d}.npz')
        inj = np.load(f'{prefix}inj_{g:03d}.npz')
        bw = inj['bank_w']
        assert len(bw) == len(rw['bank_w']) and np.allclose(bw, rw['bank_w']), 'bank mismatch'
        par = rw['parent']
        if len(par) != len(rw['w']):
            raise RuntimeError(f'gen {g}: {len(par)} parents for {len(rw["w"])} children')
        cb = cells.index(inj['bank_r'], inj['bank_E'], inj['bank_tag'])
        cc = cells.index(rw['r'], rw['E'], rw['tag'])
        n = len(bw)
        # t[i, c'] = sum over i's children in c' of w_child / w_parent (production weights)
        t = np.zeros((n, C), np.float32)
        np.add.at(t, (par, cc), (rw['w'] / bw[par]).astype(np.float32))
        ta = np.zeros((n, C), np.float32)
        if len(rw['w_an']) == len(rw['w']):
            np.add.at(ta, (par, cc), (rw['w_an'] / bw[par]).astype(np.float32))
        rows_t.append((t, ta))
        rows_c.append(cb)
        rows_w.append(bw)
    T = np.concatenate([x[0] for x in rows_t])
    Ta = np.concatenate([x[1] for x in rows_t])
    cb = np.concatenate(rows_c)
    K = np.zeros((C, C))
    Ka = np.zeros((C, C))
    V = np.zeros((C, C, C))          # within-cell covariance of the per-unit-weight children vector
    nb = np.bincount(cb, minlength=C)
    for c in range(C):
        s = cb == c
        if s.sum() >= 2:
            K[:, c] = T[s].mean(0)
            Ka[:, c] = Ta[s].mean(0)
            V[c] = np.cov(T[s].T.astype(float))
        elif s.sum() == 1:
            K[:, c] = T[s][0]
            Ka[:, c] = Ta[s][0]
    return K, Ka, V, nb / len(gens)


def scores(fd, prefix, gens, tabf=None, seed=3):
    """Lab one-flight expected-value capture (U-238, fuel) and production (nu-fission) of
    the dumped bank particles, per unit weight: their cell means, variances and covariance
    with the analog children vector of the same flight."""
    import atlas as at
    ctx, rmc, problems = at.session(fd)
    with ctx:
        fuel, rad, ring, pts, reg = at.geometry(rmc, problems, fd)
        os.environ.pop('RMC_TRACE', None)
        os.environ['RMC_ATLAS_ABS'] = '1'
        fl = at.Flyer(rmc, fuel, 1.1264, mode=2)   # EV capture, collision production (as bank_balance)
        names = [x[0] for x in fl.rx]
        jc, jp, ja = names.index('U238_c'), names.index('nf'), names.index('abs')
        Q = len(fuel)
        rng = np.random.default_rng(seed)
        rmc.set_flight_systematic(True)
        out = []
        for g in gens:
            d = np.load(f'{prefix}inj_{g:03d}.npz')
            n = len(d['bank_w'])
            cb = cells.index(d['bank_r'], d['bank_E'], d['bank_tag'])
            sc = np.zeros((n, 3))
            ch = np.zeros((n, C), np.float32)
            for s0 in range(0, n, 20000):
                s1 = min(n, s0 + 20000)
                m = s1 - s0
                rmc.atlas_per_site(fl.fpos, Q)
                B = rmc.Bank(r=d['bank_r'][s0:s1], u=d['bank_u'][s0:s1], E=d['bank_E'][s0:s1], w=np.ones(m),
                             tag=d['bank_tag'][s0:s1].astype(np.int32))
                o, _, aux = rmc.propagate_aux(B, m, 1.1264, seed=int(rng.integers(1 << 40)), children=True,
                                              region_tally=True, history=False)
                A = rmc.atlas_get_sites(m, Q)
                rmc.atlas_per_site(None, 0)
                c_ = o.arrays()
                o.free()
                B.free()
                sc[s0:s1, 0] = A[:, jc, :].sum(1)
                sc[s0:s1, 1] = A[:, jp, :].sum(1)
                sc[s0:s1, 2] = A[:, ja, :].sum(1)
                if len(c_['w']):
                    np.add.at(ch, (aux['parent'] + s0, cells.index(c_['r'], c_['E'], c_['tag'])),
                              c_['w'].astype(np.float32))
            rmc.atlas_get(True)
            out.append((cb, sc, ch))
            print(f'  scores gen {g}: {n} bank particles', flush=True)
    cb = np.concatenate([x[0] for x in out])
    sc = np.concatenate([x[1] for x in out])
    ch = np.concatenate([x[2] for x in out])
    mean = np.zeros((C, 3))
    cov_ss = np.zeros((C, 3, 3))
    cov_sc = np.zeros((C, 3, C))
    for c in range(C):
        s = cb == c
        if s.sum() >= 2:
            mean[c] = sc[s].mean(0)
            cov_ss[c] = np.cov(sc[s].T)
            ds = sc[s] - sc[s].mean(0)
            dc = ch[s] - ch[s].mean(0)
            cov_sc[c] = ds.T @ dc / (s.sum() - 1)
    return mean, cov_ss, cov_sc


def blocks(fd, clog, prefix, gens, out):
    t0 = time.perf_counter()
    K, Ka, V, nbank = transfer(prefix, gens)
    print(f'  transfer: {time.perf_counter() - t0:.0f} s', flush=True)
    smean, cov_ss, cov_sc = scores(fd, prefix, gens)
    L = np.load(clog)
    n = L['n']
    act = n >= 30
    inj = L['inj'][act, 0]                      # signed injection per cell
    a = L['a'][act]
    kk = L['k'][act]
    # injection = i_bar + Q_a (a - a_bar) + Q_k (k - k_bar) + noise, least squares over generations
    Xd = np.column_stack([np.ones(act.sum()), a - a.mean(0), kk - kk.mean()])
    coef, *_ = np.linalg.lstsq(Xd, inj, rcond=None)
    i_bar, Qa, Qk = coef[0], coef[1:3].T, coef[3]        # Qa [C, 2], Qk [C]
    resid = inj - Xd @ coef
    S_inj_emp = np.cov(resid.T)
    m_bar = L['combed'][act, 0].mean(0)
    # comb noise: Bernoulli remainders of the dumped pre-comb population (injection plus
    # children, scaled by the generation's s)
    Vcomb = np.zeros((C, C))
    S_inj_iid = np.zeros((C, C))
    for g in gens:
        d = np.load(f'{prefix}inj_{g:03d}.npz')
        rw = np.load(f'{prefix}rw_{g:03d}.npz')
        row = int(np.flatnonzero(n == g)[0])
        s_s = float(L['s_s'][row])
        w = np.concatenate([d['inj_w'], rw['w']]) * s_s
        cc = np.concatenate([cells.index(d['inj_r'], d['inj_E'], d['inj_tag']), cells.index(rw['r'], rw['E'], rw['tag'])])
        NB = len(d['bank_w'])
        u = np.abs(w).sum() / NB
        fr = np.abs(w) / u
        fr -= np.floor(fr)
        Vcomb += np.diag(np.bincount(cc, u * u * fr * (1 - fr), C))
        ci = cells.index(d['inj_r'], d['inj_E'], d['inj_tag'])
        S_inj_iid += np.diag(np.bincount(ci, d['inj_w'] ** 2, C))
    Vcomb /= len(gens)
    S_inj_iid /= len(gens)
    np.savez(out, Qk=Qk, k_bar=kk.mean(), K=K, Ka=Ka, V=V, nbank=nbank, smean=smean, cov_ss=cov_ss, cov_sc=cov_sc, i_bar=i_bar, Qa=Qa,
             S_inj_emp=S_inj_emp, S_inj_iid=S_inj_iid, m_bar=m_bar, Vcomb=Vcomb, a_bar=a.mean(0),
             b_bar=L['b'][act].mean(0), f_bar=L['f'][act].mean(), P_B=L['P_B'][act], gens=np.array(gens))
    print(f'  blocks written: {time.perf_counter() - t0:.0f} s', flush=True)


def predict(bf, clog, run, inj='emp', verbose=True, kind='analog', noise='lab'):
    """S(0) of the linearized iteration for the run's capture ray-QOI estimator, per generation
    and relative, with its parts; the slow eigenvalues of the iteration map."""
    B = dict(np.load(bf))
    L = np.load(clog)
    act = L['n'] >= 30
    q = json.load(open(run))['replicas'][0]
    rq = q['ray_qoi']
    g = lambda k_: np.array(rq[k_]).reshape(120, -1).sum(1)
    F = g('F_gen')
    Lg, Dg, Bg = g('Ll_gen'), g('Dl_gen'), g('B_gen')
    cf = json.load(open('/home/claude/vwork/g30/const_fixed_u238.json'))
    X = np.array(cf['X'])
    R = float(((Lg + Dg + Bg) / F).mean())
    rows = {r['n']: r for r in q['rows']}
    a_s = np.array([rows[n]['a_s'] for n in range(30, 150)])
    l = np.array([float(np.mean(Lg / a_s)), 0.0])
    var_D = float(np.var(Dg / F, ddof=1))
    # the mean transfer from the analog weights: the reweighting nets children of opposite
    # parents within its groups, which conserves the signed sums but not the per-parent ratio
    K, V = (B['Ka'] if kind == 'analog' else B['K']), B['V']
    c, p = B['smean'][:, 0], B['smean'][:, 1]
    m_bar, b_bar, Qa = B['m_bar'], B['b_bar'], B['Qa']
    n = C + 2
    A = np.zeros((n, n))
    A[:C, :C] = K - np.outer(m_bar, p)
    A[:C, C:] = Qa - np.outer(m_bar, X)
    A[C:, :C] = -np.outer(b_bar, p)
    A[C:, C:] = -np.outer(b_bar, X)
    h = np.concatenate([c - R * p, l - R * X]) / R
    # bank second moment per cell: equal |w| sites, sum w^2 = |sum|^2 / count
    ab, cnt = L['bank'][act, 1], L['bank'][act, 2]
    s2 = np.where(cnt > 0, ab ** 2 / np.maximum(cnt, 1), 0.0).mean(0)
    # e = (children per cell, capture score, production score) of the bank's flights
    Se = np.zeros((C + 2, C + 2))
    Se[:C, :C] = np.einsum('c,cij->ij', s2, V)
    Se[C:, C:] = np.einsum('c,cij->ij', s2, B['cov_ss'][:, :2, :2])
    Se[C:, :C] = np.einsum('c,cij->ij', s2, B['cov_sc'][:, :2])
    Se[:C, C:] = Se[C:, :C].T
    Mx = np.zeros((n, C + 2))
    Mx[:C, :C] = np.eye(C)
    Mx[:C, C + 1] = -m_bar
    Mx[C:, C + 1] = -b_bar
    Me = np.zeros(C + 2)
    Me[C] = 1.0 / R
    Me[C + 1] = -1.0
    S_inj = B['S_inj_emp'] if inj == 'emp' else B['S_inj_iid']
    parts = {}
    G = np.linalg.solve((np.eye(n) - A).T, h)          # G = h (I - A)^{-1}
    Gm = G[:C]

    def quad(M):
        return float(G @ M @ G)
    Sx_fl = Mx @ Se @ Mx.T
    parts['flights (children, production)'] = quad(Sx_fl)
    parts['injection'] = float(Gm @ S_inj @ Gm)
    parts['comb'] = float(Gm @ B['Vcomb'] @ Gm)
    parts['cross flights x scores'] = 2.0 * float(G @ (Mx @ Se @ Me))
    parts['scores (white)'] = float(Me @ Se @ Me)
    parts['rays D (white)'] = var_D / R ** 2
    if noise == 'emp':
        # every step's noise measured in the run itself: the per-generation residuals of the
        # injection (about its amplitude law), the flights (about K m), the comb, the bank's
        # production and response scores (about p.m and c.m), and the rays' term
        idx = np.flatnonzero(act)
        bank_, a_ = L['bank'][idx, 0], L['a'][idx]
        e_inj = L['inj'][idx, 0] - (B['i_bar'] + (a_ - a_.mean(0)) @ Qa.T)
        e_fl = L['children'][idx, 0] - bank_ @ K.T
        e_cb = L['combed'][idx, 0] - L['scaled'][idx, 0]
        e_P = L['P_B'][idx] - bank_ @ p
        gens_ = L['n'][idx].astype(int) - 30
        e_B = Bg[gens_] - bank_ @ c
        e_D = Dg[gens_] - Dg.mean()
        xi = np.zeros((len(idx), n))
        xi[:, :C] = e_inj + e_fl - np.outer(e_P, m_bar) + e_cb
        xi[:, C:] = -np.outer(e_P, b_bar)
        xi -= xi.mean(0)
        eta = (e_B - e_B.mean() - R * (e_P - e_P.mean()) + e_D) / R
        Sxi = np.cov(xi.T)
        parts = {'state (all steps, measured noise)': float(G @ Sxi @ G),
                 'cross state x scores': 2.0 * float(G @ (xi * eta[:, None]).mean(0)),
                 'scores and rays (white)': float(eta.var())}
    total = sum(parts.values())
    ev = np.linalg.eigvals(A)
    ev = ev[np.argsort(-np.abs(ev))]
    if verbose:
        print(f'R {R:.6f}; per-generation relative S(0) parts:')
        for k_, v_ in parts.items():
            print(f'  {k_:32s} {v_:10.3e}')
        print(f'  {"total":32s} {total:10.3e}')
        print('  leading eigenvalues of the map:', ', '.join(f'{x:.4f}' for x in ev[:6]))
    return dict(parts=parts, total=total, eig=ev[:10], R=R, G=G, A=A, h=h)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd')
    ap.add_argument('args', nargs='*')
    a = ap.parse_args()
    if a.cmd == 'predict':
        predict(a.args[0], a.args[1], a.args[2], noise=(a.args[3] if len(a.args) > 3 else 'lab'))
    if a.cmd == 'blocks':
        blocks(a.args[0], a.args[1], a.args[2], [int(x) for x in a.args[3].split(',')], a.args[4])


def simulate(bf, clog, run, refs, nsim=2000, seed=7, k30=None, verbose=True, k_mode='balance', reset=39, k_fix=None, replay=None, replay_keep=None, K_override=None, lane=False, n_inactive=30, proj=None):
    """Replicas of the linearized iteration with the balance eigenvalue (time-varying gain,
    reset at generation 39) and the run's measured per-step noises, from generation 30: the
    variance of the 120-generation mean, its common profile, and the run means' correlations
    with the mean eigenvalue and net weight, against the replicas in refs."""
    import cells as cl
    B = dict(np.load(bf))
    L = np.load(clog)
    q = json.load(open(run))['replicas'][0]
    rq = q['ray_qoi']
    g = lambda k_: np.array(rq[k_]).reshape(120, -1).sum(1)
    F, Lg, Dg, Bg = g('F_gen'), g('Ll_gen'), g('Dl_gen'), g('B_gen')
    rows = {r['n']: r for r in q['rows']}
    cf = json.load(open('/home/claude/vwork/g30/const_fixed_u238.json'))
    X, Lc = np.array(cf['X']), np.array(cf['L'])
    R = float(((Lg + Dg + Bg) / F).mean())
    act = np.flatnonzero(L['n'] >= 30)
    nn = L['n'][act].astype(int)
    a_ = L['a'][act]
    k_ = L['k'][act]
    ell = np.array([float(np.mean(Lg / a_[:, 0])), 0.0])
    K, c, p, lb = B['Ka'], B['smean'][:, 0], B['smean'][:, 1], B['smean'][:, 2]
    if K_override is not None:
        K = K_override
    a_bar, k_bar = a_.mean(0), k_.mean()
    # the injection's law: a_f - b_f = b_f (a_s - 1) exactly, so the amplitudes enter through
    # a_s alone; the eigenvalue enters through the fission emission and b_f
    Xd = np.column_stack([np.ones(len(act)), a_[:, 0] - a_bar[0], k_ - k_bar])
    coef, *_ = np.linalg.lstsq(Xd, L['inj'][act, 0], rcond=None)
    i_bar, Qa, Qk = coef[0], np.column_stack([coef[1], np.zeros(C)]), coef[2]
    k_field = float(np.mean(L['b'][act, 1] * k_))
    ftag = np.arange(C) >= C // 2                       # cells of tag f
    bank = L['bank'][act, 0]
    loss_row = np.array([rows[n]['loss'] for n in nn])
    # measured per-step residuals, jointly
    e_inj = L['inj'][act, 0] - (i_bar + (a_ - a_bar) @ Qa.T + np.outer(k_ - k_bar, Qk))
    e_fl = L['children'][act, 0] - bank @ K.T
    e_cb = L['combed'][act, 0] - L['scaled'][act, 0]
    e_P = L['P_B'][act] - bank @ p
    e_L = (loss_row - a_ @ Lc) - bank @ lb
    e_B = Bg[nn - 30] - bank @ c
    e_D = Dg[nn - 30] - Dg.mean()
    cols = [e_inj + e_fl, e_cb, e_P, e_L, e_B, e_D]
    if lane:
        # the lane low part per unit a_s from this generation's own rays: the run's low
        # part uses the flux accumulated over all generations, so its noise is the run
        # mean of these (with the inactive generations' independent share)
        lam = np.array(rq['Ll_own_gen']).reshape(120, -1).sum(1) * F / a_[:, 0]
        cols.append(lam - lam.mean())
    E = np.column_stack(cols)
    mu_E = E.mean(0)
    E = E - mu_E
    # the deterministic means: keep the run's own mean offsets of the scores so the
    # simulated steady state reproduces the run's
    off = dict(P=mu_E[2 * C], L=mu_E[2 * C + 1], B=mu_E[2 * C + 2], inj=mu_E[:C] + 0.0, cb=mu_E[C:2 * C])
    U, s_, Vt = np.linalg.svd(E, full_matrices=False)
    rng = np.random.default_rng(seed)
    m_bar = L['combed'][act, 0].mean(0)
    # start: the run's bank at 30 plus the replicas' spread of k at 30
    m = np.tile(L['bank'][act[0], 0], (nsim, 1))
    a = np.tile(a_[0], (nsim, 1))
    ks = np.array(k30 if k30 is not None else [rows[30]['k']] * 2)
    k = rng.normal(ks.mean(), ks.std(ddof=1) if len(ks) > 2 else 2e-4, nsim)
    SF = np.full(nsim, 30.0)
    SL = SF / k
    Y = np.zeros((nsim, 120))
    NETW = np.zeros((nsim, 120))
    KK = np.zeros((nsim, 120))
    FF = np.zeros((nsim, 120))
    LAMS = np.zeros(nsim)
    ZP = None if proj is None else np.zeros((nsim, 120, proj.shape[1] + 4))
    AS = np.zeros((nsim, 120))
    D_bar = float((Dg / F).mean() * F.mean())
    for t in range(120):
        n = 30 + t
        z = rng.standard_normal((nsim, len(s_))) @ (np.diag(s_) @ Vt) / np.sqrt(len(act) - 1)
        if replay is not None:
            z = E[replay[:, t]]
            if replay_keep is not None:
                if isinstance(replay_keep, str):
                    keep = (e_fl if replay_keep == 'fl' else e_inj) - (e_fl if replay_keep == 'fl' else e_inj).mean(0)
                    shuf = (e_inj if replay_keep == 'fl' else e_fl) - (e_inj if replay_keep == 'fl' else e_fl).mean(0)
                    z[:, :C] = keep[t][None, :] + shuf[replay[:, t]]
                else:
                    z[:, replay_keep] = E[t, replay_keep]
        b = np.column_stack([np.ones(nsim), k_field / k])
        inj = i_bar + (a - a_bar) @ Qa.T + np.outer(k - k_bar, Qk) + off['inj']
        ch = m @ K.T
        f = a @ X + m @ p + off['P'] + z[:, 2 * C]
        loss = a @ Lc + m @ lb + off['L'] + z[:, 2 * C + 1]
        if n == reset:
            SF[:] = 0.0
            SL[:] = 0.0
        SF += f
        SL += loss
        k_next = SF / SL if k_mode == 'balance' else np.full(nsim, k_fix if k_fix is not None else k_bar)
        y = (a @ ell + D_bar + z[:, 2 * C + 3] + m @ c + off['B'] + z[:, 2 * C + 2]) / f
        Y[:, t] = y
        NETW[:, t] = m.sum(1)
        KK[:, t] = k
        FF[:, t] = f
        if lane:
            LAMS += z[:, 2 * C + 4]
        AS[:, t] = a[:, 0]
        if proj is not None:
            # this step's innovations of the bank in the projection's directions, and the
            # production noise (for the control bound)
            ZP[:, t, :-4] = (z[:, :C] + z[:, C:2 * C]) @ proj
            ZP[:, t, -4:] = z[:, 2 * C:2 * C + 4]
        cand = inj + ch + z[:, :C]
        s_s = 1.0 / f
        s_f = k / (k_next * f)
        cand = np.where(ftag[None, :], cand * s_f[:, None], cand * s_s[:, None])
        m = cand + off['cb'] + z[:, C:2 * C]
        a = np.column_stack([b[:, 0] * s_s, b[:, 1] * s_f])
        k = k_next
    if lane:
        LAM = LAMS + 0.0
        jl = 2 * C + 4
        # inactive generations: independent draws of the lane noise alone
        LAM += rng.standard_normal(nsim) * E[:, jl].std(ddof=1) * np.sqrt(n_inactive)
        dlam = LAM / (120 + n_inactive)
        Y = Y + AS * dlam[:, None] / FF
        LANE_OFF = (AS * dlam[:, None] / FF).mean(1)
    ym = Y.mean(1)
    var_gen = ym.var() / R ** 2 * 120
    prof = (Y.reshape(nsim, 12, 10).mean(2).mean(0) - ym.mean()) / R
    res = dict(zp=ZP, lane_off=(LANE_OFF if lane else None), netw=NETW, Y=Y, ff=FF, as_=AS, kk=KK, var_gen=var_gen, R_sim=ym.mean(), prof=prof, corr_k=np.corrcoef(ym, KK.mean(1))[0, 1],
               corr_w=np.corrcoef(ym, NETW.mean(1))[0, 1], netw_sd=NETW.std(1).mean())
    # replicas
    T, Kr, Wr, Pr = [], [], [], []
    for nm in refs:
        qq = json.load(open(nm))['replicas'][0]
        rr = {r_['n']: r_ for r_ in qq['rows']}
        rqq = qq['ray_qoi']
        gg = lambda k_: np.array(rqq[k_]).reshape(120, -1).sum(1)
        y_ = (gg('B_gen') + gg('Ll_gen') + gg('Dl_gen')) / gg('F_gen')
        T.append(y_.mean())
        Pr.append(y_.reshape(12, 10).mean(1))
        Kr.append(np.mean([rr[n]['k'] for n in range(30, 150)]))
        Wr.append(np.mean([rr[n]['sum_s'] + rr[n]['sum_f'] for n in range(30, 150)]))
    T = np.array(T)
    Pr = np.array(Pr)
    res['ref'] = dict(var_gen=T.var(ddof=1) / T.mean() ** 2 * 120, prof=(Pr.mean(0) - T.mean()) / T.mean(),
                      corr_k=np.corrcoef(T, Kr)[0, 1], corr_w=np.corrcoef(T, Wr)[0, 1], n=len(T))
    if verbose:
        print(f'model : var/gen {var_gen:.3e}, corr(R, k) {res["corr_k"]:+.2f}, corr(R, net w) {res["corr_w"]:+.2f}, '
              f'net weight sd in run {res["netw_sd"]:.3f}')
        print(f'replicas ({len(T)}): var/gen {res["ref"]["var_gen"]:.3e}, corr(R, k) {res["ref"]["corr_k"]:+.2f}, '
              f'corr(R, net w) {res["ref"]["corr_w"]:+.2f}')
        print('profile x1e3 model   ', ' '.join(f'{x * 1e3:+.2f}' for x in prof))
        print('profile x1e3 replicas', ' '.join(f'{x * 1e3:+.2f}' for x in res['ref']['prof']))
    return res


def k_hybrid(bf, clog, r=12, start=30):
    """The transfer corrected in the bank's own slow subspace: the analog cell transfer Ka
    outside the leading r POD directions of the logged bank, and the least-squares transfer
    of the logged (bank, children) pairs inside them."""
    B = dict(np.load(bf))
    L = np.load(clog)
    act = np.flatnonzero(L['n'] >= start)
    Ka = B['Ka']
    X = L['bank'][act, 0]
    Y = L['children'][act, 0]
    U, s, Vt = np.linalg.svd(X - X.mean(0), full_matrices=False)
    P = Vt[:r].T                                   # cells x r, orthonormal
    xb, yb = X @ P, Y @ P
    xb1 = np.column_stack([xb, np.ones(len(act))])
    M, *_ = np.linalg.lstsq(xb1, yb - (X - xb @ P.T) @ Ka.T @ P, rcond=None)
    M = M[:r].T                                    # r x r
    return Ka + P @ (M - P.T @ Ka @ P) @ P.T
