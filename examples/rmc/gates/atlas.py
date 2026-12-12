"""Response atlas of the frozen-field laboratory (research program Phase A, patch 0101).

Every injected state z of a production generation is flown as a whole history (history
mode: through its scatterings until capture, fission or leakage) with the expected-value
reaction rates of the atlas responses scored along every flight (rmc.atlas_set), and its
fission births are carried on to all later generations by a birth table. One realization
gives, for each response j, the state's future relative contribution X_j(z), whose mean
is the importance g_j(z) and whose square has mean m_j(z). Two independent realizations
per state give g_j^2 without bias (X1 X2) and the second moment (X1^2 + X2^2) / 2.

Responses (all per unit fission production): the pin shape (nu-fission per fuel region),
and for each reaction (U-235 fission and capture, U-238 capture, and the trace nuclides of
RMC_TRACE) the fuel total and three rings (inner, middle, rim). Relative units: X_j is the
relative change of R_j per unit weight of state.

    tables   python gates/atlas.py tables FIELD_DIR OUT.npz [--births 800 --k 1.1264]
    states   python gates/atlas.py states FIELD_DIR TABLES.npz DUMP_PREFIX GENS OUT.npz
                                   [--nmax 4000 --reps 2]
    predict  python gates/atlas.py predict TABLES.npz STATES.npz [STATES2.npz ...] --out P.json

The prediction for one generation is the independent-state variance of the injection,
sum_i w_i^2 m(z_i) - sum_c (sum_{i in c} w_i g(z_i))^2 / n_c over placement strata c, in the
factor form of the synthesis' identity (2): delta = sum w g, kappa = sum |w||g| / |sum w g|,
s = (sum |w| sqrt m)^2 / (sum |w||g|)^2, e_p = (sum |w| sqrt m)^2 / (N sum w^2 m)."""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

RING_EDGES = (0.0, 0.25, 0.35, 10.0)
RING_NAMES = ('inner', 'middle', 'rim')


def reactions():
    """(name, nuclide, kind) of the atlas: kind 0 fission, 1 capture, 2 macro nu-fission."""
    out = [('nf', '-', 2), ('U235_f', 'U235', 0), ('U235_c', 'U235', 1), ('U238_c', 'U238', 1)]
    if os.environ.get('RMC_ATLAS_ABS'):
        out.append(('abs', '-', 3))          # macroscopic absorption (patch 0106)
    for t in os.environ.get('RMC_TRACE', '').split(','):
        if not t:
            continue
        n = t.split(':')[0]
        if n.startswith('Pu239') or n.startswith('Pu241'):
            out += [(n + '_f', n, 0), (n + '_c', n, 1)]
        else:
            out += [(n + '_c', n, 1)]
    return out


def session(field_dir):
    import pipeline, problems
    import openmc.lib.rmc as rmc
    model, mesh = problems.graphite_pincell()
    ctx = pipeline.ce_session(model, mesh, os.path.abspath(os.path.join(field_dir, '..', 'atlas', 'sess')))
    return ctx, rmc, problems


def geometry(rmc, problems, fd):
    """Fuel regions (field regions inside the pin), their centroid radii and rings. With fd
    None the session's loaded field is used."""
    if fd is not None:
        rmc.field_load(f'{fd}/rmc_field.h5', f'{fd}/rmc_lifts.h5', f'{fd}/rmc_volumes.h5')
    rng = np.random.default_rng(3)
    Rf = problems.R_FUEL
    n = 400_000
    rr = Rf * np.sqrt(rng.random(n))
    th = 2 * np.pi * rng.random(n)
    pts = np.stack([rr * np.cos(th), rr * np.sin(th), 2 * rng.random(n) - 1], 1) * np.array([1, 1, 0.999])
    reg = rmc.field_locate(pts)
    fuel = np.unique(reg[reg >= 0])
    rad = np.array([rr[reg == q].mean() for q in fuel])
    cxy = np.array([pts[reg == q, :2].mean(0) for q in fuel])
    ring = np.clip(np.searchsorted(RING_EDGES, rad, side='right') - 1, 0, len(RING_NAMES) - 1)
    geometry.cxy = cxy
    return fuel, rad, ring, pts, reg


class Flyer:
    def __init__(self, rmc, fuel, k, mode=None):
        self.rmc, self.fuel, self.k = rmc, np.asarray(fuel), k
        mode = int(os.environ.get('RMC_ATLAS_MODE', '0')) if mode is None else mode
        R = rmc.field_n_regions()
        self.mode = mode
        self.fpos = -np.ones(R, np.int64)
        self.fpos[self.fuel] = np.arange(len(self.fuel))
        self.rx = reactions()
        rmc.atlas_set([x[1] for x in self.rx], [x[2] for x in self.rx])
        rmc.atlas_mode(mode)
        rmc.atlas_get(True)

    def fly_raw(self, r, u, E, seed, chunk=4000):
        """One whole history from each state with unit weight, in chunks with the per-site
        atlas (in the atlas mode of this flyer): per-site rates [m, K, Q] and the fission
        births (parent, fuel index, weight)."""
        rmc = self.rmc
        m = len(E)
        Q = len(self.fuel)
        A = np.zeros((m, len(self.rx), Q))
        par, qq, ww = [], [], []
        rmc.set_flight_systematic(True)
        rmc.atlas_mode(self.mode)
        rmc.atlas_get(True)
        for s0 in range(0, m, chunk):
            s1 = min(m, s0 + chunk)
            n = s1 - s0
            rmc.atlas_per_site(self.fpos, Q)
            B = rmc.Bank(r=r[s0:s1], u=u[s0:s1], E=E[s0:s1], w=np.ones(n), tag=np.zeros(n, np.int32))
            o, _, aux = rmc.propagate_aux(B, n, self.k, seed=int(seed) + s0, children=True, region_tally=True,
                                          history=True)
            A[s0:s1] = rmc.atlas_get_sites(n, Q)
            rmc.atlas_per_site(None, 0)
            ch = o.arrays()
            o.free()
            B.free()
            if len(ch['w']):
                q = self.fpos[np.maximum(rmc.field_locate(ch['r']), 0)]
                ok = q >= 0
                par.append(aux['parent'][ok] + s0)
                qq.append(q[ok])
                ww.append(ch['w'][ok])
        rmc.atlas_get(True)
        cat = (lambda x, t: np.concatenate(x) if x else np.zeros(0, t))
        return A, cat(par, np.int64), cat(qq, np.int64), cat(ww, float)

    def fly_batch(self, r, u, E, seed, Tb, lam, Acoef, Rj, P, chunk=4000):
        """One whole history from each of the states (r, u, E): the relative responses X [m, J]."""
        m = len(E)
        Q = len(self.fuel)
        A, par, q, w = self.fly_raw(r, u, E, seed, chunk)
        Bm = np.zeros((m, Q))
        np.add.at(Bm, (par, q), w / lam)
        Xk = A + np.einsum('kiq,mq->mki', Tb, Bm)
        return (np.einsum('jkq,mkq->mj', Acoef, Xk) - Rj[None, :] * Xk[:, 0, :].sum(1)[:, None]) / (Rj * P)

    def fly(self, r, u, E, seed):
        """One whole history from (r, u, E) with unit weight: the regional responses
        [K, Q] and the fission births (fuel index, weight)."""
        rmc = self.rmc
        B = rmc.Bank(r=r[None, :], u=u[None, :], E=np.array([E]), w=np.ones(1), tag=np.zeros(1, np.int32))
        o, _, _ = rmc.propagate_aux(B, 1, self.k, seed=int(seed), children=True, region_tally=True,
                                    history=True)
        ch = o.arrays()
        o.free()
        B.free()
        A = rmc.atlas_get(True)[:, self.fuel]
        if len(ch['w']):
            q = self.fpos[np.maximum(rmc.field_locate(ch['r']), 0)]
            ok = q >= 0
            return A, q[ok], ch['w'][ok]
        return A, np.zeros(0, int), np.zeros(0)


def _watt(rng, n):
    import sm_importance as smi
    return smi._watt(rng, n)


def _iso(rng, n):
    mu = 2 * rng.random(n) - 1
    ph = 2 * np.pi * rng.random(n)
    st = np.sqrt(1 - mu * mu)
    return np.stack([st * np.cos(ph), st * np.sin(ph), mu], 1)


def tables_in_session(rmc, problems, k, births=400, mode=1, seed=11):
    """The birth table in an open session (the loaded field's own region numbering), with
    batched flights: a dict like the tables file."""
    fuel, rad, ring, pts, reg = geometry(rmc, problems, None)
    fl = Flyer(rmc, fuel, k, mode=mode)
    Q, K = len(fuel), len(fl.rx)
    rng = np.random.default_rng(seed)
    C = np.zeros((K, Q, Q))
    A = np.zeros((Q, Q))
    for iq, q in enumerate(fuel):
        p = pts[reg == q]
        sel = p[rng.integers(0, len(p), births)]
        As, par, qb, wb = fl.fly_raw(sel, _iso(rng, births), _watt(rng, births), rng.integers(1 << 40))
        C[:, :, iq] = As.mean(0)
        np.add.at(A[:, iq], qb, wb / births)
    w, vr = np.linalg.eig(A)
    i0 = int(np.argmax(w.real))
    lam = float(w[i0].real)
    phi = np.abs(vr[:, i0].real)
    phi /= phi.sum()
    wl, vl = np.linalg.eig(A.T)
    psi = np.abs(vl[:, int(np.argmax(wl.real))].real)
    Pi = np.outer(phi, psi) / (psi @ phi)
    G = np.linalg.inv(np.eye(Q) - A / lam + Pi) - Pi
    return dict(fuel=fuel, rad=rad, ring=ring, cxy=geometry.cxy, C=C, A=A, G=G,
                Tb=np.einsum('kiq,qp->kip', C, G), Y=np.einsum('kiq,q->ki', C, phi), phi=phi, lam=lam,
                rx=np.array([x[0] for x in fl.rx]), k=k), fl


def build_tables(fd, out, births, k):
    ctx, rmc, problems = session(fd)
    with ctx:
        fuel, rad, ring, pts, reg = geometry(rmc, problems, fd)
        fl = Flyer(rmc, fuel, k)
        Q, K = len(fuel), len(fl.rx)
        rng = np.random.default_rng(11)
        C = np.zeros((K, Q, Q))      # [reaction, region scored, birth region]
        A = np.zeros((Q, Q))         # births in q' per birth in q
        t0 = time.perf_counter()
        nh = 0
        for iq, q in enumerate(fuel):
            p = pts[reg == q]
            sel = p[rng.integers(0, len(p), births)]
            E = _watt(rng, births)
            u = _iso(rng, births)
            for b in range(births):
                Ab, qb, wb = fl.fly(sel[b], u[b], E[b], rng.integers(1 << 62))
                C[:, :, iq] += Ab
                np.add.at(A[:, iq], qb, wb)
                nh += 1
            if (iq + 1) % 10 == 0:
                print(f'  births {iq + 1}/{Q} regions, {time.perf_counter() - t0:.0f} s', flush=True)
        C /= births
        A /= births
    w, vr = np.linalg.eig(A)
    i0 = int(np.argmax(w.real))
    lam = float(w[i0].real)
    phi = np.abs(vr[:, i0].real)
    phi /= phi.sum()
    wl, vl = np.linalg.eig(A.T)
    psi = np.abs(vl[:, int(np.argmax(wl.real))].real)
    Pi = np.outer(phi, psi) / (psi @ phi)
    G = np.linalg.inv(np.eye(Q) - A / lam + Pi) - Pi
    Tb = np.einsum('kiq,qp->kip', C, G)      # future response [k, region, birth region]
    Y = np.einsum('kiq,q->ki', C, phi)       # fundamental rates per birth [k, region]
    ws = np.sort(np.abs(w))[::-1]
    np.savez(out, fuel=fuel, rad=rad, ring=ring, cxy=geometry.cxy, C=C, A=A, G=G, Tb=Tb, Y=Y, phi=phi, lam=lam,
             dominance=ws[1] / ws[0], rx=np.array([x[0] for x in fl.rx]), k=k, births=births,
             time=time.perf_counter() - t0)
    print(f'tables: lambda {lam:.5f} (births per birth), dominance {ws[1] / ws[0]:.3f}, '
          f'{nh} histories in {time.perf_counter() - t0:.0f} s', flush=True)


def responses(tab):
    """Linear maps from the regional future X [K, Q] and its production to the relative
    responses: list of (name, coefficient [K, Q], R_j) with m_j = (sum a X - R_j X_P) / (R_j P)."""
    Y, ring, rx = tab['Y'], tab['ring'], [str(x) for x in tab['rx']]
    K, Q = Y.shape
    P = Y[0].sum()
    out = []
    for q in range(Q):
        a = np.zeros((K, Q))
        a[0, q] = 1.0
        out.append((f'shape_{q}', a, Y[0, q] / P))
    for k_ in range(1, K):
        for ri in list(range(len(RING_NAMES))) + [-1]:
            a = np.zeros((K, Q))
            sel = (ring == ri) if ri >= 0 else np.ones(Q, bool)
            a[k_, sel] = 1.0
            R_ = (Y[k_] * sel).sum() / P
            out.append((f'{rx[k_]}_{RING_NAMES[ri] if ri >= 0 else "total"}', a, R_))
    return out, P


def states(fd, tabf, prefix, gens, out, nmax, reps, seed=5):
    tab = dict(np.load(tabf))
    resp, P = responses(tab)
    J = len(resp)
    Acoef = np.stack([a for _, a, _ in resp])          # [J, K, Q]
    Rj = np.array([r_ for _, _, r_ in resp])
    Tb = tab['Tb']
    lam = float(tab['lam'])
    ctx, rmc, problems = session(fd)
    res = {}
    with ctx:
        fuel, rad, ring, pts, reg = geometry(rmc, problems, fd)
        assert np.array_equal(fuel, tab['fuel'])
        fl = Flyer(rmc, fuel, float(tab['k']))
        rng = np.random.default_rng(seed)
        for g in gens:
            d = np.load(f'{prefix}_{g:03d}.npz')
            w = d['inj_w']
            n = len(w)
            # a subsample with probability proportional to |w| (ratio estimators stay exact
            # in expectation: each kept state carries weight sum|w| / n_keep sgn w)
            take = min(nmax, n)
            pr = np.abs(w) / np.abs(w).sum()
            idx = rng.choice(n, take, replace=True, p=pr)
            t0 = time.perf_counter()
            X = np.zeros((reps, take, J))
            for rp in range(reps):
                # births per birth are lambda (= k) in the flights' units; the population is
                # renormalized by its production every generation (fly_batch divides by lambda)
                X[rp] = fl.fly_batch(d['inj_r'][idx], d['inj_u'][idx], d['inj_E'][idx], rng.integers(1 << 40),
                                     Tb, lam, Acoef, Rj, P)
            dt = time.perf_counter() - t0
            res[g] = dict(idx=idx, X=X, w=w, r=d['inj_r'], u=d['inj_u'], E=d['inj_E'],
                          org=d['inj_org'] if 'inj_org' in d else np.zeros(n, int), time=dt)
            print(f'  gen {g}: {n} injected, {take} flown x {reps} in {dt:.0f} s', flush=True)
    sv = dict(names=np.array([nm for nm, _, _ in resp]), R=Rj, P=P, gens=np.array(gens))
    for g, v in res.items():
        for k_, x in v.items():
            sv[f'g{g}_{k_}'] = x
    np.savez(out, **sv)


def flights(fd, tabf, prefix, gens, out, nmax, seed=9):
    """The flights term of the martingale accounting: for bank particles (a |w|-proportional
    subsample of the dumped bank), Var_1(z) = Var[Y(z) + sum_c w_c g(c) | z], with Y the
    expected-value score of the particle's one production flight and g(c) the importance of
    its children (scattered children: two independent whole-history realizations each, so
    that the cross product is free of the children's own noise; fission births: the birth
    table). Two independent flights per particle give g(z)^2 without bias."""
    tab = dict(np.load(tabf))
    resp, P = responses(tab)
    J = len(resp)
    Acoef = np.stack([a for _, a, _ in resp])
    Rj = np.array([r_ for _, _, r_ in resp])
    Tb = tab['Tb']
    lam = float(tab['lam'])
    ctx, rmc, problems = session(fd)
    res = {}

    def rel(Xk):
        return (np.einsum('jkq,kq->j', Acoef, Xk) - Rj * Xk[0].sum()) / (Rj * P)

    with ctx:
        fuel, rad, ring, pts, reg = geometry(rmc, problems, fd)
        fl = Flyer(rmc, fuel, float(tab['k']))
        rng = np.random.default_rng(seed)
        for g in gens:
            d = np.load(f'{prefix}_{g:03d}.npz')
            w = d['bank_w']
            n = len(w)
            take = min(nmax, n)
            idx = rng.choice(n, take, replace=True, p=np.abs(w) / np.abs(w).sum())
            T = np.zeros((2, 2, take, J))          # [flight a/b, child realization 1/2]
            t0 = time.perf_counter()
            Q = len(fuel)
            rmc.set_flight_systematic(True)
            for fa in range(2):
                rmc.atlas_per_site(np.where(fl.fpos >= 0, fl.fpos, -1), Q)
                B = rmc.Bank(r=d['bank_r'][idx], u=d['bank_u'][idx], E=d['bank_E'][idx], w=np.ones(take),
                             tag=np.zeros(take, np.int32))
                o, _, aux = rmc.propagate_aux(B, take, fl.k, seed=int(rng.integers(1 << 40)), children=True,
                                              region_tally=True, history=False)
                A1 = rmc.atlas_get_sites(take, Q)
                rmc.atlas_per_site(None, 0)
                ch = o.arrays()
                o.free()
                B.free()
                Y = (np.einsum('jkq,mkq->mj', Acoef, A1) - Rj[None, :] * A1[:, 0, :].sum(1)[:, None]) / (Rj * P)
                par = aux['parent']
                fis = ch['tag'] == 1
                Bm = np.zeros((take, Q))
                if fis.any():
                    q = fl.fpos[np.maximum(rmc.field_locate(ch['r'][fis]), 0)]
                    ok = q >= 0
                    np.add.at(Bm, (par[fis][ok], q[ok]), ch['w'][fis][ok] / lam)
                Xb = np.einsum('kiq,mq->mki', Tb, Bm)
                Yb = (np.einsum('jkq,mkq->mj', Acoef, Xb) - Rj[None, :] * Xb[:, 0, :].sum(1)[:, None]) / (Rj * P)
                sc = np.where(~fis)[0]
                for rp in range(2):
                    acc = Y + Yb
                    if len(sc):
                        Xc = fl.fly_batch(ch['r'][sc], ch['u'][sc], ch['E'][sc], rng.integers(1 << 40),
                                          Tb, lam, Acoef, Rj, P)
                        np.add.at(acc, par[sc], ch['w'][sc][:, None] * Xc)
                    T[fa, rp] = acc
            dt = time.perf_counter() - t0
            res[g] = dict(idx=idx, T=T, w=w, time=dt)
            print(f'  gen {g}: bank {n}, {take} particles x 2 flights in {dt:.0f} s', flush=True)
    sv = dict(names=np.array([nm for nm, _, _ in resp]), R=Rj, P=P, gens=np.array(gens))
    for g, v in res.items():
        for k_, x in v.items():
            sv[f'g{g}_{k_}'] = x
    np.savez(out, **sv)


def fib_dirs(K, rng):
    """K spherical Fibonacci directions under a random rotation."""
    i = np.arange(K) + 0.5
    mu = 1 - 2 * i / K
    ph = np.pi * (1 + 5 ** 0.5) * i
    st = np.sqrt(1 - mu * mu)
    v = np.stack([st * np.cos(ph), st * np.sin(ph), mu], 1)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    return v @ q.T


def directions(fd, tabf, prefix, gens, out, nmax, K=8, seed=13):
    """Direction structure of the add-back states' importance: at each state's (x, E), K
    outgoing directions with two realizations each give the direction mean of g and of g^2
    (the conditioned injection's first-flight integration, synthesis 6.2)."""
    tab = dict(np.load(tabf))
    resp, P = responses(tab)
    J = len(resp)
    Acoef = np.stack([a for _, a, _ in resp])
    Rj = np.array([r_ for _, _, r_ in resp])
    Tb = tab['Tb']
    lam = float(tab['lam'])
    ctx, rmc, problems = session(fd)
    res = {}
    with ctx:
        fuel, rad, ring, pts, reg = geometry(rmc, problems, fd)
        fl = Flyer(rmc, fuel, float(tab['k']))
        rng = np.random.default_rng(seed)
        for g in gens:
            d = np.load(f'{prefix}_{g:03d}.npz')
            w = d['inj_w']
            ab = np.where(np.isin(d['inj_org'], (4, 5)))[0]
            take = min(nmax, len(ab))
            idx = ab[rng.choice(len(ab), take, replace=True, p=np.abs(w[ab]) / np.abs(w[ab]).sum())]
            X = np.zeros((2, take, K + 1, J))      # direction K is the state's own
            t0 = time.perf_counter()
            dirs = np.stack([np.concatenate([fib_dirs(K, rng), d['inj_u'][i][None]]) for i in idx])   # [take, K+1, 3]
            rr = np.repeat(d['inj_r'][idx], K + 1, axis=0)
            EE = np.repeat(d['inj_E'][idx], K + 1)
            for rp in range(2):
                X[rp] = fl.fly_batch(rr, dirs.reshape(-1, 3), EE, rng.integers(1 << 40), Tb, lam, Acoef, Rj,
                                     P).reshape(take, K + 1, J)
            dt = time.perf_counter() - t0
            res[g] = dict(idx=idx, X=X, w=w, Wab=np.abs(w[ab]).sum(), time=dt, r=d['inj_r'][idx], E=d['inj_E'][idx],
                          u=d['inj_u'][idx])
            print(f'  gen {g}: {len(ab)} add-back states, {take} x {K + 1} directions x 2 in {dt:.0f} s', flush=True)
    sv = dict(names=np.array([nm for nm, _, _ in resp]), R=Rj, P=P, gens=np.array(gens), K=K)
    for g, v in res.items():
        for k_, x in v.items():
            sv[f'g{g}_{k_}'] = x
    np.savez(out, **sv)


def comb_pieces(w, X1, X2, NB):
    """The comb as stratified sampling with an independent point per stratum of mass u = W/NB
    along the given order: each site's mass interval split at the strata boundaries, a
    stratum's variance u sum_p m_p g_p^2 - (sum_p sgn_p m_p g_p)^2 over its pieces, with
    g^2 -> X1 X2 and the squared sum -> the product of the two realizations' sums. Low noise,
    and a fair proxy for a sorted order (it neglects the common offset)."""
    aw = np.abs(w)
    u = aw.sum() / NB
    hi = np.cumsum(aw)
    lo = hi - aw
    sa = np.minimum((lo / u).astype(np.int64), NB - 1)
    sb = np.minimum(((hi - 1e-9 * u) / u).astype(np.int64), NB - 1)
    sb = np.maximum(sb, sa)
    m_a = np.where(sa == sb, aw, (sa + 1) * u - lo)
    m_b = np.where(sa == sb, 0.0, hi - sb * u)
    sg = np.sign(w)
    J = X1.shape[1]
    A1 = np.zeros((NB, J))
    A2 = np.zeros((NB, J))
    T = np.zeros(J)
    for s_, m_ in ((sa, m_a), (sb, m_b)):
        ok = m_ > 0
        np.add.at(A1, s_[ok], (sg[ok] * m_[ok])[:, None] * X1[ok])
        np.add.at(A2, s_[ok], (sg[ok] * m_[ok])[:, None] * X2[ok])
        T += u * (m_[ok][:, None] * X1[ok] * X2[ok]).sum(0)
    return T - (A1 * A2).sum(0)


def comb_bernoulli(w, X1, X2, NB):
    """The systematic comb in a random order: copies floor or ceil of |w|/u, the remainder a
    Bernoulli of its fractional part f, nearly independent between sites:
    Var = u^2 sum_i g_i^2 f_i (1 - f_i), with g^2 -> X1 X2."""
    aw = np.abs(w)
    u = aw.sum() / NB
    a = aw / u
    f = a - np.floor(a)
    return u * u * ((f * (1 - f))[:, None] * X1 * X2).sum(0)


def comb_variance(w, X1, X2, NB, nU=256):
    """Variance over its random offset of the systematic comb to NB sites (driver.resample)
    of the population in its given order: site i is kept N_i(U) = ceil(hi_i/u - U) -
    ceil(lo_i/u - U) times, u = W / NB, with weight sgn_i u, so the combed sum is
    S(U) = sum_i sgn_i u N_i(U) g_i, whose mean over U is sum w g. Evaluated on a grid of nU
    offsets, with the square (S - mean)^2 replaced by the product of the two independent
    realizations' deviations, which is unbiased for the exact importance."""
    aw = np.abs(w)
    W = aw.sum()
    u = W / NB
    hi = np.cumsum(aw) / u
    lo = hi - aw / u
    sg = np.sign(w)
    S1m = w @ X1
    S2m = w @ X2
    acc = np.zeros(X1.shape[1])
    for U in (np.arange(nU) + 0.5) / nU:
        N = np.ceil(hi - U) - np.ceil(lo - U)
        c = sg * u * N
        acc += (c @ X1 - S1m) * (c @ X2 - S2m)
    return acc / nU


def comb(fd, tabf, prefix, gens, out, trials=0, seed=17):
    """The comb term: the pre-comb population of a generation (its injection, in the dumped
    order, followed by the analog children of one flight of the dumped bank, in flight order,
    scaled by 1/k) is given two independent importance realizations per particle, X1 and X2,
    and the systematic comb to N_B = len(bank) is applied repeatedly. E[dS(X1) dS(X2)] over
    the trials, with dS the combed less the uncombed importance sum, is the comb's variance
    with the exact importance. Also for a random order (no stratification)."""
    import driver
    tab = dict(np.load(tabf))
    resp, P = responses(tab)
    Acoef = np.stack([a for _, a, _ in resp])
    Rj = np.array([r_ for _, _, r_ in resp])
    Tb = tab['Tb']
    lam = float(tab['lam'])
    ctx, rmc, problems = session(fd)
    res = {}
    with ctx:
        fuel, rad, ring, pts, reg = geometry(rmc, problems, fd)
        fl = Flyer(rmc, fuel, float(tab['k']))
        rng = np.random.default_rng(seed)
        rmc.set_flight_systematic(True)
        for g in gens:
            d = np.load(f'{prefix}_{g:03d}.npz')
            k = float(d['k'])
            B = rmc.Bank(r=d['bank_r'], u=d['bank_u'], E=d['bank_E'], w=d['bank_w'], tag=d['bank_tag'])
            o, _, _ = rmc.propagate_aux(B, len(d['bank_w']), k, seed=int(rng.integers(1 << 62)), children=True,
                                        region_tally=False, history=False)
            ch = o.arrays()
            o.free()
            B.free()
            rmc.atlas_get(True)
            pop = dict(r=np.concatenate([d['inj_r'], ch['r']]), u=np.concatenate([d['inj_u'], ch['u']]),
                       E=np.concatenate([d['inj_E'], ch['E']]), w=np.concatenate([d['inj_w'], ch['w'] / k]))
            n = len(pop['w'])
            t0 = time.perf_counter()
            X = np.zeros((2, n, len(resp)), np.float32)
            for rp in range(2):
                X[rp] = fl.fly_batch(pop['r'], pop['u'], pop['E'], rng.integers(1 << 40), Tb, lam, Acoef, Rj, P)
            # systematic comb as stratified sampling: strata of mass W / N_B along the order, one
            # point each; per stratum (W/N_B) sum |w| g^2 - (sum w g)^2, with g^2 -> X1 X2 and the
            # square of the stratum sum -> the product of its two independent realizations
            NB_ = len(d['bank_w'])
            aw_ = np.abs(pop['w'])
            Wt_ = aw_.sum()
            reg_ = rmc.field_locate(pop['r'])
            ek_ = np.floor(np.log10(np.maximum(pop['E'], 1e-6)) * 40).astype(np.int64)
            orders_ = dict(order=np.arange(n), random=rng.permutation(n),
                           fsr=np.lexsort((rng.random(n), reg_, ek_)),          # energy key, then region
                           reg_e=np.lexsort((rng.random(n), ek_, reg_)))        # region, then energy key
            for mode_, perm_ in orders_.items():
                res.setdefault(g, {})['strat_' + mode_] = comb_pieces(pop['w'][perm_], X[0][perm_], X[1][perm_], NB_)
            res[g]['bernoulli'] = comb_bernoulli(pop['w'], X[0], X[1], NB_)
            res[g]['multinomial'] = (np.abs(pop['w']).sum() / NB_) * (np.abs(pop['w'])[:, None] * X[0] * X[1]).sum(0)
            S1 = pop['w'] @ X[0]
            S2 = pop['w'] @ X[1]
            NB = len(d['bank_w'])
            acc = {}
            for mode in ('order', 'random'):
                v = np.zeros(len(resp))
                for t in range(trials):
                    perm = np.arange(n) if mode == 'order' else rng.permutation(n)
                    q = {k_: v_[perm] for k_, v_ in pop.items()}
                    q['idx'] = perm
                    c = driver.OpenMCBackend.resample(q, NB, int(rng.integers(1 << 31)))
                    ii = c['idx']
                    v += (c['w'] @ X[0][ii] - S1) * (c['w'] @ X[1][ii] - S2)
                acc[mode] = v / trials
            dt = time.perf_counter() - t0
            res[g].update(order=acc['order'], random=acc['random'], n=n, W=np.abs(pop['w']).sum(), time=dt)
            print(f'  gen {g}: pre-comb {n} ({len(ch["w"])} children), comb to {NB}: {dt:.0f} s', flush=True)
    sv = dict(names=np.array([nm for nm, _, _ in resp]), gens=np.array(gens))
    for g, v in res.items():
        for k_, x in v.items():
            sv[f'g{g}_{k_}'] = x
    np.savez(out, **sv)


def reweight(fd, tabf, prefix, gens, out, seed=21):
    """The reweighting's moved importance per generation: dS = sum_i (w_i - w_an,i) g(z_i) over
    the children whose weight the production changed (RMC_RW_DUMP), with dS1 dS2 from two
    independent realizations an unbiased estimate of dS^2. If the reweighting is a conditional
    expectation of the analog weight, E dS^2 is the variance it removes."""
    tab = dict(np.load(tabf))
    resp, P = responses(tab)
    Acoef = np.stack([a for _, a, _ in resp])
    Rj = np.array([r_ for _, _, r_ in resp])
    ctx, rmc, problems = session(fd)
    res = {}
    with ctx:
        fuel, rad, ring, pts, reg = geometry(rmc, problems, fd)
        fl = Flyer(rmc, fuel, float(tab['k']))
        rng = np.random.default_rng(seed)
        for g in gens:
            d = np.load(f'{prefix}_{g:03d}.npz')
            if not bool(d['same']):
                print(f'  gen {g}: children count changed, skipped', flush=True)
                continue
            dw = (d['w'] - d['w_an']) / float(tab['k'])
            ch = np.flatnonzero(dw != 0)
            t0 = time.perf_counter()
            X = [fl.fly_batch(d['r'][ch], d['u'][ch], d['E'][ch], rng.integers(1 << 40), tab['Tb'],
                              float(tab['lam']), Acoef, Rj, P) for _ in range(2)]
            dS = np.stack([dw[ch] @ X[0], dw[ch] @ X[1]])
            an = d['w_an'][ch] / float(tab['k'])
            San = np.stack([an @ X[0], an @ X[1]])
            res[g] = dict(dS=dS, San=San, n=len(ch), active=bool(d['active']), W_an=np.abs(d['w_an']).sum(),
                          W=np.abs(d['w']).sum(), Wch_an=np.abs(an).sum(), Wch=np.abs(dw[ch] + an).sum())
            print(f'  gen {g}: {len(ch)} reweighted children (active {bool(d["active"])}), |w| analog '
                  f'{np.abs(an).sum():.3f} -> {np.abs(dw[ch] + an).sum():.3f}, {time.perf_counter() - t0:.0f} s', flush=True)
    sv = dict(names=np.array([nm for nm, _, _ in resp]), gens=np.array(list(res)))
    for g, v in res.items():
        for k_, x in v.items():
            sv[f'g{g}_{k_}'] = x
    np.savez(out, **sv)


def predict_flights(files):
    """Per generation: sum_b w_b^2 Var_1(z_b) from a flights file, averaged over generations."""
    vals = []
    for f in files:
        d = np.load(f, allow_pickle=True)
        for g in d['gens']:
            T, idx, w = d[f'g{g}_T'], d[f'g{g}_idx'], d[f'g{g}_w']
            W = np.abs(w).sum()
            aw = np.abs(w[idx])[:, None]
            m2 = 0.5 * (T[0, 0] * T[0, 1] + T[1, 0] * T[1, 1])   # E[(Y + sum w g_c)^2]
            g2 = 0.5 * (T[0, 0] * T[1, 1] + T[0, 1] * T[1, 0])   # g(z)^2 (independent flights)
            vals.append(dict(var1=W * (aw * (m2 - g2)).mean(0), m2=W * (aw * m2).mean(0), g2=W * (aw * g2).mean(0)))
    return {k: np.mean([v[k] for v in vals], 0) for k in vals[0]}


def strata(d, g, org):
    """Placement strata of the injected states: add-back (org 4, 5) by (field region, energy
    bin of 4 per decade), every other origin one stratum per origin."""
    r = d[f'g{g}_r']
    E = d[f'g{g}_E']
    key = np.full(len(E), -1, np.int64)
    ab = np.isin(org, (4, 5))
    if ab.any():
        reg = _locate(r[ab])
        eb = np.clip((np.log10(np.maximum(E[ab], 1e-5)) + 5) * 4, 0, 60).astype(np.int64)
        key[ab] = 1000 + reg * 100 + eb
    key[~ab] = org[~ab]
    return key


def _locate(r, pitch=3.0, n=28, r_fuel=0.4096):
    """The field region of the g30 mesh without a session: voxel and material."""
    ix = np.clip(((r[:, 0] + pitch / 2) / (pitch / n)).astype(np.int64), 0, n - 1)
    iy = np.clip(((r[:, 1] + pitch / 2) / (pitch / n)).astype(np.int64), 0, n - 1)
    return (ix * n + iy) * 2 + (np.hypot(r[:, 0], r[:, 1]) < r_fuel)


def predict(files, out, D_var=None):
    """Per generation and response: the factors and the predicted injection variance from
    the |w|-proportional subsample of states (each kept state stands for sum|w| / n sgn w)."""
    gen_rows = []
    names = None
    for f in files:
        d = np.load(f, allow_pickle=True)
        names = [str(x) for x in d['names']]
        for g in d['gens']:
            X, idx, w = d[f'g{g}_X'], d[f'g{g}_idx'], d[f'g{g}_w']
            N = len(w)
            W = np.abs(w).sum()
            n = len(idx)
            sg = np.sign(w[idx])
            Xm = X.mean(0)                                        # g estimate per kept state
            gg = X[0] * X[1] if X.shape[0] > 1 else Xm ** 2       # unbiased g^2
            mm = (X ** 2).mean(0)                                 # second moment
            # population sums by importance sampling over the |w| subsample
            S = W * (sg[:, None] * Xm).mean(0)                    # sum w g
            Sabs = W * np.sqrt(np.maximum(gg, 0.0)).mean(0)       # sum |w| |g| (root of unbiased g^2)
            Sabs_naive = W * np.abs(Xm).mean(0)
            Sw2m = W * (np.abs(w[idx])[:, None] * mm).mean(0)     # sum w^2 m
            Swrm = W * np.sqrt(mm).mean(0)                        # sum |w| sqrt m
            var_iid = Sw2m - S ** 2 / N
            # structural part (line noise in w included), iid and stratified over the add-back's
            # placement cells (field region x energy bin of the sm table) and per class otherwise
            Sw2g2 = W * (np.abs(w[idx])[:, None] * gg).mean(0)
            org = d[f'g{g}_org']
            cell = strata(d, g, org)
            ck = cell[idx]
            corr = np.zeros_like(S)
            for c_ in np.unique(ck):
                kk = ck == c_
                nc = int((cell == c_).sum())
                y_ = sg[kk, None] * Xm[kk]
                # products of distinct kept states only: unbiased for S_c^2 (1 - 1/n)
                Sc2 = (W / n) ** 2 * (y_.sum(0) ** 2 - (y_ ** 2).sum(0))
                corr += Sc2 / nc
            gen_rows.append(dict(gen=int(g), N=N, W=W, S=S, Sabs=Sabs, Sabs_naive=Sabs_naive, Sw2m=Sw2m,
                                 Swrm=Swrm, var_iid=var_iid, Sw2g2=Sw2g2, struct_iid=Sw2g2 - S ** 2 / N,
                                 struct_strat=Sw2g2 - corr))
    agg = {k: np.mean([r[k] for r in gen_rows], 0) for k in ('S', 'Sabs', 'Sabs_naive', 'Sw2m', 'Swrm', 'var_iid',
                                                             'Sw2g2', 'N', 'W', 'struct_iid', 'struct_strat')}
    S_sd = np.std([r['S'] for r in gen_rows], 0, ddof=1) if len(gen_rows) > 1 else np.zeros_like(agg['S'])
    kappa = agg['Sabs'] / np.maximum(np.abs(agg['S']), 1e-300)
    s = agg['Swrm'] ** 2 / np.maximum(agg['Sabs'] ** 2, 1e-300)
    ep = agg['Swrm'] ** 2 / (agg['N'] * agg['Sw2m'])
    out_d = dict(names=names, gens=[r['gen'] for r in gen_rows], N=agg['N'], W=agg['W'])
    for k_, v in dict(delta=agg['S'], delta_sd_gen=S_sd, kappa=kappa, kappa_naive=agg['Sabs_naive'] / np.abs(agg['S']),
                      s=s, e_p=ep, var_iid=agg['var_iid'], Sw2m=agg['Sw2m'],
                      struct_share=agg['Sw2g2'] / agg['Sw2m'], struct_iid=agg['struct_iid'],
                      struct_strat=agg['struct_strat']).items():
        out_d[k_] = np.asarray(v).tolist()
    with open(out, 'w') as fo:
        json.dump(out_d, fo)
    return out_d


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd')
    ap.add_argument('args', nargs='*')
    ap.add_argument('--births', type=int, default=800)
    ap.add_argument('--k', type=float, default=1.1264)
    ap.add_argument('--nmax', type=int, default=4000)
    ap.add_argument('--reps', type=int, default=2)
    ap.add_argument('--out', default='atlas_predict.json')
    a = ap.parse_args()
    if a.cmd == 'tables':
        build_tables(a.args[0], a.args[1], a.births, a.k)
    elif a.cmd == 'states':
        states(a.args[0], a.args[1], a.args[2], [int(x) for x in a.args[3].split(',')], a.args[4], a.nmax, a.reps)
    elif a.cmd == 'flights':
        flights(a.args[0], a.args[1], a.args[2], [int(x) for x in a.args[3].split(',')], a.args[4], a.nmax)
    elif a.cmd == 'directions':
        directions(a.args[0], a.args[1], a.args[2], [int(x) for x in a.args[3].split(',')], a.args[4], a.nmax)
    elif a.cmd == 'comb':
        comb(a.args[0], a.args[1], a.args[2], [int(x) for x in a.args[3].split(',')], a.args[4])
    elif a.cmd == 'reweight':
        reweight(a.args[0], a.args[1], a.args[2], [int(x) for x in a.args[3].split(',')], a.args[4])
    elif a.cmd == 'predict':
        predict(a.args, a.out)
