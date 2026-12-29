"""How much of the injection's noise can balancing remove, and at which resolution (round 25).

A sampled injection sum_i w_i delta(z_i) enters a response R_j through the particles' values
    u_j(z) = C_j(z) - R_j P(z),
C_j(z) and P(z) the expected response and nu-fission of the whole history that starts at z, R_j the response per unit
nu-fission. The fission births' own value is zero by the choice of R_j, so one history is enough. The noise of
independently drawn particles is sum_i w_i^2 u_j(z_i)^2 per generation. Balancing a cell c to its known net leaves
sum_{i in c} w_i^2 (u_j(z_i) - ubar_c)^2, ubar_c the cell's |w|-weighted mean value. The lab measures both with two
independent halves of histories per site, which removes the histories' own noise from the squares.

Run inside a production run (driver.py calls it on the injection of one generation):
    RMC_VALUE_LAB=GEN,SITES,HISTORIES_PER_HALF,OUT.npz  bash production/run_lat.sh ...
Then: python3 gates/value_lab.py OUT.npz [OUT2.npz ...]
"""
import os
import sys

import numpy as np

KINDS = [('U238', 1), ('U238', 0), ('U235', 0), ('-', 2), ('-', 3)]
NAMES = ['U238 capture', 'U238 fission', 'U235 fission', 'nu-fission', 'absorption']
if os.environ.get('VL_EXTRA'):
    # more responses, "Pu239:f,Pu240:c,...": f fission, c capture
    for q in os.environ['VL_EXTRA'].split(','):
        n_, k_ = q.split(':')
        KINDS.append((n_, {'f': 0, 'c': 1}[k_]))
        NAMES.append(f'{n_} {"fission" if k_ == "f" else "capture"}')


def record(rmc, cand, k, m, M, seed, out, fuel):
    rng = np.random.default_rng(seed)
    w = np.asarray(cand['w'], float)
    p = 0.5 * w ** 2 / (w ** 2).sum() + 0.5 * np.abs(w) / np.abs(w).sum()
    u0 = (np.arange(m) + rng.random()) / m
    idx = np.searchsorted(np.cumsum(p), u0 * p.sum())
    idx = np.minimum(idx, len(w) - 1)
    core = {q: np.ascontiguousarray(np.asarray(cand[q])[idx]) for q in ('r', 'u', 'E', 'tag')}
    core['w'] = np.ones(m)
    fpos = np.full(rmc.field_n_regions(), -1, np.int32)
    fpos[fuel] = np.arange(len(fuel))
    rmc.atlas_set([n for n, _ in KINDS], [t for _, t in KINDS])
    rmc.atlas_per_site(fpos, len(fuel))
    X = []
    for h in range(2):
        b = rmc.Bank(**core)
        o, st, _ = rmc.propagate_aux(b, m * M, k, seed=seed + 17 + h, children=False, region_tally=False, history=True)
        X.append(rmc.atlas_get_sites(m, len(fuel)))
        o.free(); b.free()
    rmc.atlas_per_site(None, 0)
    rmc.atlas_set([], [])
    np.savez_compressed(out, names=NAMES, X=np.array(X, np.float32), idx=idx, p=p[idx], w=w[idx], r=core['r'], u=core['u'],
                        E=core['E'], tag=core['tag'], org=np.asarray(cand['org'])[idx] if 'org' in cand else np.zeros(m),
                        n=len(w), sw2=(w ** 2).sum(), W=np.abs(w).sum(), k=k, M=M,
                        all_w2=np.bincount(np.asarray(cand['org']).astype(int), w ** 2) if 'org' in cand else 0)
    print(f'  value lab: {m} sites of {len(w)}, 2 x {M} histories each, written {out}', flush=True)


def fine_index(r, E, tag):
    """Cells of the tabulated value function: tag x (6 bands refined by 48) x 7 radii."""
    import cells
    e = np.unique(np.r_[np.geomspace(1e-5, 2e7, 49), cells.E_EDGES])
    ne = len(e) - 1
    b = np.clip(np.searchsorted(e, np.asarray(E, float), side='right') - 1, 0, ne - 1)
    ir = np.searchsorted([0.25, 0.35, 0.4096, 0.6, 1.0, 1.5], np.hypot(r[:, 0], r[:, 1]))
    return ((np.asarray(tag) == 1).astype(int) * ne + b) * 7 + ir, 2 * ne * 7


def record_flights(rmc, bank, k, M, seed, out, fuel):
    """M independent flights of one bank: the children's nets per value cell and the flights' own scores."""
    core = {q: np.ascontiguousarray(bank[q]) for q in ('r', 'u', 'E', 'w', 'tag')}
    n = len(core['w'])
    _, NC = fine_index(core['r'][:1], core['E'][:1], core['tag'][:1])
    S, C, P = np.zeros((M, NC)), np.zeros((M, len(fuel))), np.zeros(M)
    for m in range(M):
        b = rmc.Bank(**core)
        o, st, aux = rmc.propagate_aux(b, n, k, seed=seed + 104729 * m, children=False)
        c = o.arrays()
        S[m] = np.bincount(fine_index(c['r'], c['E'], c['tag'])[0], c['w'], NC)
        C[m] = np.asarray(aux.get('region_nf_ev', aux['region_nu_fission']))[fuel]
        P[m] = st['nu_fission']
        o.free(); b.free()
    np.savez_compressed(out, S=S, C=C, P=P, k=k, W=np.abs(core['w']).sum(), n=n,
                        Bi=np.bincount(fine_index(core['r'], core['E'], core['tag'])[0], core['w'], NC))


def load(files):
    D = [np.load(f, allow_pickle=True) for f in files]
    X = np.concatenate([d['X'] for d in D], 1).astype(float)          # [2, m, K, Q]
    cat = lambda q: np.concatenate([d[q] for d in D])
    m_ = np.concatenate([np.full(len(d['w']), len(d['w'])) for d in D])
    s = dict(w=cat('w'), p=cat('p'), E=cat('E'), tag=cat('tag'), r=cat('r'), org=cat('org'), X=X)
    s['W2'] = s['w'] ** 2 / s['p'] / m_ / len(D)       # sums over sites estimate one generation's sums over particles
    s['W1'] = np.abs(s['w']) / s['p'] / m_ / len(D)
    s['names'] = [str(v) for v in D[0]['names']] if 'names' in D[0].files else NAMES[:X.shape[2]]
    s['D'] = D
    P = X[:, :, 3].sum(-1)
    born = s['tag'] == 1
    wb = s['W1'][born]
    # R_j per nu-fission from the fission-born sites (VL_R overrides the whole-fuel values, comma-separated)
    s['Rj'] = (X[:, born].mean(0) * wb[:, None, None]).sum(0) / (P[:, born].mean(0) * wb).sum()      # [K, Q]
    if os.environ.get('VL_R'):
        for q, v in enumerate(os.environ['VL_R'].split(',')):
            if v:
                s['Rj'][q] *= float(v) / s['Rj'][q].sum()
    s['P'] = P
    return s


def value_tables(s):
    """The value functions tabulated on the fine cells, [K, cells] (empty cells: the nearest filled band)."""
    c, NC = fine_index(s['r'], s['E'], s['tag'])
    den = np.bincount(c, s['W1'], NC)
    cnt = np.bincount(c, minlength=NC)
    NEb = NC // 14
    out = []
    for j in range(s['X'].shape[2]):
        u = s['X'][:, :, j].mean(0).sum(-1) - s['Rj'][j].sum() * s['P'].mean(0)
        T = np.where(den > 0, np.bincount(c, s['W1'] * u, NC) / np.where(den > 0, den, 1), 0.0).reshape(2, NEb, 7)
        F = (cnt > 0).reshape(2, NEb, 7)
        for t in range(2):
            for q in range(7):
                ok = np.flatnonzero(F[t, :, q])
                if len(ok):
                    T[t, :, q] = T[t, ok[np.argmin(np.abs(np.arange(NEb)[:, None] - ok[None]), 1)], q]
        out.append(T.reshape(-1))
    return np.array(out)


def comb_variances(pre, U, rng, ndraw=400):
    """Variance of the comb's error in sum w u_j, by order of the population, [order, K]."""
    w = pre['w'].astype(float); a = np.abs(w); W = a.sum(); N = int(pre['N_B'])
    up = U[:, fine_index(pre['r'], pre['E'], pre['tag'])[0]]
    rad = np.hypot(pre['r'][:, 0], pre['r'][:, 1])
    orders = [('comb, present order', np.arange(len(w))),
              ('comb, sorted bank', np.lexsort((pre['E'], (w < 0) * 4 + (pre['tag'] == 1) * 2 + (rad >= 0.4096))))]
    out = []
    for nm, o in orders:
        cs = np.cumsum(a[o]); s = np.sign(w[o]) * up[:, o]
        est = np.empty((ndraw, len(U)))
        for q in range(ndraw):
            pts = (rng.random() + np.arange(N)) * (W / N)
            est[q] = s[:, np.minimum(np.searchsorted(cs, pts, side='right'), len(w) - 1)].sum(1) * W / N
        out.append(est.var(0, ddof=1))
    return [o[0] for o in orders], np.array(out)


def report(files):
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
    s = load(files)
    X, W1, W2, P, Rj, names = s['X'], s['W1'], s['W2'], s['P'], s['Rj'], s['names']
    m = X.shape[1]
    rad = np.hypot(s['r'][:, 0], s['r'][:, 1]); fu = rad < 0.4096; tag = s['tag']
    coarse = np.array([1e-5, 0.625, 4.0, 100.0, 1e4, 1e6, 2e7])

    def bands(ne):
        e = np.unique(np.r_[np.geomspace(1e-5, 2e7, ne + 1), coarse]) if ne else coarse
        return np.clip(np.searchsorted(e, s['E'], side='right') - 1, 0, len(e) - 2)

    b0, b24 = bands(0), bands(24)
    lev = [('total', np.zeros(m, int)), ('6 bands', b0), ('30 bands', b24), ('6 b x tag x f/m', (b0 * 2 + fu) * 2 + tag),
           ('30 b x tag x f/m', (b24 * 2 + fu) * 2 + tag)]
    fold = np.arange(m) % 2

    def left(U, c):
        """sum w^2 (u - cell mean)^2 with the cell means cross-fitted between halves of the sites; U [2, m, q]."""
        _, ci = np.unique(c, return_inverse=True)
        nc, V = ci.max() + 1, U.copy()
        for g in (0, 1):
            tr, te = fold != g, fold == g
            den = np.bincount(ci[tr], W1[tr], nc)
            for h in (0, 1):
                for q in range(U.shape[2]):
                    mu = np.where(den > 0, np.bincount(ci[tr], W1[tr] * U[h, tr, q], nc) / np.where(den > 0, den, 1), 0.0)
                    V[h, te, q] -= mu[ci[te]]
        return (W2[:, None] * V[0] * V[1]).sum(0)

    print(f'{m} sites, {len(files)} injections; |w| {np.mean([d["W"] for d in s["D"]]):.3f}, sum w^2 '
          f'{np.mean([d["sw2"] for d in s["D"]]):.2e}')
    print('INJECTION: relative variance per generation of independent particles, and the share left when each cell\'s net is known')
    print(f'{"response":24s} {"R per nu-f":>10s} {"rel var":>10s}  ' + ' '.join(f'{l[0]:>17s}' for l in lev))
    for j, nm in enumerate(names):
        if j in (3, 4):
            continue
        for mode in ('whole', 'region'):
            U = (X[:, :, j].sum(-1) - Rj[j].sum() * P)[:, :, None] if mode == 'whole' else X[:, :, j] - Rj[j][None, None] * P[:, :, None]
            r2 = Rj[j].sum() ** 2 if mode == 'whole' else Rj[j] ** 2
            v = (W2[:, None] * U[0] * U[1]).sum(0) / r2
            ls = [np.median(left(U, c) / r2 / v) for _, c in lev]
            print(f'{nm + " " + mode:24s} {Rj[j].sum():10.4f} {np.median(v):10.2e}  ' + ' '.join(f'{x:17.3f}' for x in ls))
    if not all(os.path.exists(f.replace('.npz', '.pre.npz')) for f in files):
        return
    U = value_tables(s)
    rng = np.random.default_rng(1)
    rows = []
    for f in files:
        fl, pre = np.load(f.replace('.npz', '.fl.npz')), np.load(f.replace('.npz', '.pre.npz'))
        lab, vc = comb_variances(pre, U, rng)
        rows.append(np.vstack([(fl['S'] @ U.T).var(0, ddof=1)[None], vc]))
    v = np.mean(rows, 0) / Rj.sum(1) ** 2
    print('BANK, whole fuel: relative variance per generation from the value tables')
    print(f'{"step":28s} ' + ' '.join(f'{n.replace(" capture", " c").replace(" fission", " f"):>10s}' for q, n in enumerate(names) if q not in (3, 4)))
    for i, l in enumerate(['flights and collisions'] + lab):
        print(f'{l:28s} ' + ' '.join(f'{v[i, q]:10.2e}' for q in range(len(names)) if q not in (3, 4)))


if __name__ == '__main__':
    report([f for f in sys.argv[1:] if not f.endswith(('.fl.npz', '.pre.npz'))])
