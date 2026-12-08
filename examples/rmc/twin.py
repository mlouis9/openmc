"""Twin iteration: the node (r) and a perturbed composition (t) carried by one
population with two weights per particle.

Every particle carries its reference weight w and its twin weight wt. The
population is sampled once, under the reference physics, and the twin's
weights make it an exact sample of the twin iteration:

* injection: the reference residual (w, wt=0) and the twin residual
  (w=0, wt), the twin's drawn with the reference's lagged statistics and the
  reference's T3+T4 proposal, on the same seeds (so that its add-back states
  coincide with the reference's);
* flights: drawn by the mixture magnitude m = |w| + |wt|, each child weighted
  w m_c ratio_r and wt m_c ratio_t exp(-dtau) rho, with dtau the twin's extra
  optical depth along the flight and rho = N_t / N_r for a collision with the
  perturbed nuclide (the likelihood ratio of the child's law);
* two-collision reweighting: w' = m_c N_r / D_m and wt' = m_c N_t / D_m, with
  D_m the mixture-magnitude density of the records (the law the candidates
  were drawn from) and N_t the twin's signed density, evaluated with the
  twin's composition and the records' twin weights;
* comb: keyed stochastic rounding of m, each copy keeping its share of both
  weights.

Each step is exact for both iterations, which keep their own amplitudes,
eigenvalue, normalization and pin tallies. RMC_TWIN="NUC:factor" (e.g.
U235:1.02) switches it on; it needs RMC_KEYED=1 and --const-fixed for the
reference, and writes the twin's constants to RMC_TWIN_CONST.
"""
import copy
import os
import time

import numpy as np

import crn
import driver


def spec():
    s = os.environ.get('RMC_TWIN')
    if not s:
        return None
    nuc, f = s.split(':')
    return nuc, float(f)


class Twin:
    def __init__(self, backend, args, k0, fuel_id):
        import openmc.lib as ol
        import balance_ctl as bctl
        import stage8
        rmc = backend.rmc
        nuc, fac = spec()
        self.rmc = rmc
        self.mat = ol.materials[fuel_id]
        self.mat_idx = self.mat._index
        self.nuc_idx = ol.nuclides[nuc]._index
        self.names = list(self.mat.nuclides)
        self.dens_r = np.array(self.mat.densities, float)
        j = self.names.index(nuc)
        self.dens_t = self.dens_r.copy()
        self.dens_t[j] *= fac
        self.dN = float(self.dens_t[j] - self.dens_r[j])
        self.rho = fac
        self.k_field = None
        self.state = driver.initial_state(backend, k0)
        # twin constants: fixed, estimated with the twin composition
        self.cb = bctl.ConstantBalancer(args.balance_reset)
        self.cb.act = []
        self.cone = (dict(X=0.0, L=0.0, X2=0.0, L2=0.0, R=np.zeros(rmc.field_n_regions()), n=0,
                          nper=backend.cone['nper']) if getattr(backend, 'cone', None) is not None else None)
        cb_r, cone_r = backend.cbal, getattr(backend, 'cone', None)
        backend.cbal, backend.cone = self.cb, self.cone
        self.to_t()
        try:
            stage8.const_fixed(backend, os.environ['RMC_TWIN_CONST'], args.const_fixed_samples)
        finally:
            self.to_r()
            backend.cbal, backend.cone = cb_r, cone_r
        self.rq = None
        if getattr(backend, 'ray_qoi', None) is not None:
            rq_r = backend.ray_qoi
            self.rq = bctl.RayQoi(rmc, backend.lr, args.mg_lifts, args.balance_reset, rq_r.regions,
                                  alt_lifts=args.qoi_lifts, nr_shapes=args.qoi_nr, band_rays=args.qoi_band_rays)
            self.rq.cone = self.cone
            self.rq.p1 = None
        self.P_B = self.A_B = 0.0
        self.B = None
        self.rows = []

    # ------------------------------------------------------------ physics
    def to_t(self):
        self.mat.set_densities(self.names, self.dens_t)

    def to_r(self):
        self.mat.set_densities(self.names, self.dens_r)

    # ------------------------------------------------------------ helpers
    @staticmethod
    def _snap(lr):
        """Copy of the long-ray object's state (in-place accumulators deep)."""
        d = dict(lr.__dict__)
        if not getattr(Twin, '_sized', False):
            Twin._sized = True
            nb = sum(v.nbytes for v in d.values() if isinstance(v, np.ndarray))
            print(f'  twin: long-ray state {nb / 1e6:.1f} MB in arrays', flush=True)
        for k, v in d.items():
            if isinstance(v, np.ndarray) and v.size < 50_000_000:
                d[k] = v.copy()
            elif isinstance(v, (dict, list)) and k not in ('lib', 'files', 'tables'):
                try:
                    d[k] = copy.deepcopy(v)
                except Exception:
                    pass
        return d

    @staticmethod
    def _restore(lr, d):
        lr.__dict__.clear()
        lr.__dict__.update(d)


def _rowview(d, n):
    """One opaque row per particle of (r, u, E, tag), for exact matching."""
    A = np.ascontiguousarray(np.hstack([np.asarray(d['r'], float).reshape(n, -1),
                                        np.asarray(d['u'], float).reshape(n, -1),
                                        np.asarray(d['E'], float).reshape(n, 1),
                                        np.asarray(d['tag'], float).reshape(n, 1)]))
    return A.view(np.dtype((np.void, A.dtype.itemsize * A.shape[1]))).ravel()


def _with_weights(bank, wt):
    out = dict(bank)
    out['wt'] = wt
    return out


def generation(state, backend, cfg):
    """One generation of the reference and the twin (driver.generation for
    the production options: band_lr residual, flights, alternate two-collision
    reweighting, balance eigenvalue with fixed constants, keyed comb)."""
    tw = backend.twin
    st = tw.state
    t0 = time.perf_counter()
    n, k = state.n, state.k
    b = cfg.amplitudes(state, backend)
    kf = cfg.amplitudes.k_field
    b_t = (1.0, kf / st.k)
    lr = backend.lr

    # residual: reference first, then the twin from the same lagged state
    S0 = tw._snap(lr)
    info0 = dict(backend.info)
    cand = backend.empty()
    for t in 'sf':
        cand = backend.concat(cand, backend.residual(t, cfg.N[t], state.a, b, k,
                                                     driver.seed_of(cfg.seed, n, 'res_' + t)))
    abk_r, lrout_r = backend._abk, backend._lr_out
    info_r = dict(backend.info)
    S1 = tw._snap(lr)
    t34_r = getattr(lr, '_t34_prop', None)
    tw._restore(lr, S0)
    crn._override['t34'] = {'_t34_prop': t34_r}
    tw.to_t()
    t_r0 = time.perf_counter()
    try:
        cand_t = backend.empty()
        for t in 'sf':
            cand_t = backend.concat(cand_t, backend.residual(t, cfg.N[t], st.a, b_t, st.k,
                                                             driver.seed_of(cfg.seed, n, 'res_' + t)))
        abk_t = backend._abk
        last_t = lr._last_tallies
    finally:
        tw.to_r()
        crn._override.pop('t34', None)
        tw._restore(lr, S1)
        backend._abk, backend._lr_out = abk_r, lrout_r
        backend.info = info_r
        backend._k_cur = k
    t_twin_res = time.perf_counter() - t_r0
    # pair the two residuals: a site the twin sampled at the same phase-space
    # point as the reference (same seeds, same lagged state; matched on
    # position, direction, energy and tag, and every other column equal)
    # becomes one particle with both weights, an unmatched twin site keeps its
    # own particle with a key of its own
    nr, nt = len(cand['w']), len(cand_t['w'])
    same = np.zeros(nt, bool)
    idx_r = np.zeros(nt, np.int64)
    if nr > 0 and nt > 0 and os.environ.get('RMC_TWIN_PAIR', '1') != '0':
        vr, vt = _rowview(cand, nr), _rowview(cand_t, nt)
        order = np.argsort(vr, kind='stable')
        vs = vr[order]
        pos = np.minimum(np.searchsorted(vs, vt), nr - 1)
        same = vs[pos] == vt
        idx_r = order[pos]
        # one twin site per reference site
        first = np.zeros(nt, bool)
        _, fi = np.unique(np.where(same, idx_r, -1 - np.arange(nt)), return_index=True)
        first[fi] = True
        same &= first
        for k_, v_ in cand.items():
            if k_ in ('w', 'r', 'u', 'E', 'tag') or k_ not in cand_t:
                continue
            a_, c_ = np.asarray(v_)[idx_r], np.asarray(cand_t[k_])
            if a_.shape != c_.shape:
                same[:] = False
                break
            eq = a_ == c_
            same &= eq.reshape(len(eq), -1).all(1) if eq.ndim > 1 else eq
    keys = crn.injection_keys(n, nr + nt)
    wt_r = np.zeros(nr)
    wt_r[idx_r[same]] = cand_t['w'][same]
    cand = _with_weights(cand, wt_r)
    cand['key'] = keys[:nr]
    rest = {k_: v_[~same] for k_, v_ in cand_t.items()}
    rest['wt'] = rest['w']
    rest['w'] = np.zeros(len(rest['wt']))
    rest['key'] = keys[nr:][~same]
    cand = backend.concat(cand, rest)
    pair_share = float(np.abs(cand_t['w'])[same].sum() / max(np.abs(cand_t['w']).sum(), 1e-300))
    inj_abs_t = float(np.abs(cand_t['w']).sum())
    t1 = time.perf_counter()

    # flights (and the alternate two-collision reweighting) of both
    children = backend.propagate(state.bank, cfg.N_delta, k, driver.seed_of(cfg.seed, n, 'flight'))
    if 'wt' not in children:
        children = dict(children)
        children['wt'] = np.zeros(len(children['w']))
    if 'key' not in children:
        children['key'] = np.zeros(len(children['w']), np.uint64)
    children.pop('wm', None)
    cand = backend.concat(cand, children)
    t2 = time.perf_counter()
    cancel_info = None
    if hasattr(backend, 'cancel'):
        nc_ = len(cand['w'])
        cand, cancel_info = backend.cancel(cand, b, driver.seed_of(cfg.seed, n, 'cancel'))
        assert len(cand['w']) == nc_ and 'wt' in cand, 'twin: cancel changed the population'
    t3 = time.perf_counter()

    # reference normalization (fixed constants, collision estimates of the
    # flights from the reference weights)
    P_B, A_B = backend.bank_balance()
    f = backend.field_production(state.a, driver.seed_of(cfg.seed, n, 'field_production')) + P_B
    loss = backend.field_loss(state.a, driver.seed_of(cfg.seed, n, 'field_loss')) + A_B
    balance = state.balance
    if n == cfg.balance_reset:
        balance = []
    balance = (balance + [(f, loss)])[-cfg.balance_window:]
    k_next = sum(x[0] for x in balance) / sum(x[1] for x in balance)
    s_s, s_f = 1.0, k / k_next
    a_next = (b[0] * s_s, b[1] * s_f)

    # twin normalization
    X_t, L_t = np.asarray(tw.cb.fixed['X'], float), np.asarray(tw.cb.fixed['L'], float)
    cX = tw.cone['X'] / tw.cone['n'] if tw.cone is not None and tw.cone['n'] > 0 else 0.0
    cL = tw.cone['L'] / tw.cone['n'] if tw.cone is not None and tw.cone['n'] > 0 else 0.0
    f_t = float(st.a[0] * X_t[0] + st.a[1] * X_t[1] + st.a[0] * cX) + tw.P_B
    loss_t = float(st.a[0] * L_t[0] + st.a[1] * L_t[1] + st.a[0] * cL) + tw.A_B
    bal_t = st.balance
    if n == cfg.balance_reset:
        bal_t = []
    bal_t = (bal_t + [(f_t, loss_t)])[-cfg.balance_window:]
    k_next_t = sum(x[0] for x in bal_t) / sum(x[1] for x in bal_t)
    if n > cfg.balance_reset:
        tw.cb.act.append((np.asarray(st.a, float), tw.P_B, tw.A_B))
    sf_t = st.k / k_next_t
    if os.environ.get('RMC_TWIN_LINEAR') == '1':
        # linear twin: no normalization of its own; the twin's weights and
        # field amplitude take the reference's factors, so that the twin's
        # population is the reference's normalization times a linear
        # function of the shared samples (its fission emission keeps the
        # division by its own lagged eigenvalue, which makes the twin's
        # iteration stationary on its own fundamental mode)
        sf_t = s_f
    a_next_t = (b_t[0], b_t[1] * sf_t)

    tag = cand['tag'] == 1
    cand = dict(cand)
    cand['w'] = cand['w'] * np.where(tag, s_f, s_s)
    cand['wt'] = cand['wt'] * np.where(tag, sf_t, 1.0)

    diag = dict(n=n, k=k, k_next=k_next, f=f, loss=loss, k_balance=f / loss, a_s=state.a[0], a_f=state.a[1],
                b_s=b[0], b_f=b[1], W_abs=float(np.abs(cand['w']).sum()), sum_s=float(cand['w'][~tag].sum()),
                sum_f=float(cand['w'][tag].sum()), size=len(cand['w']),
                time_residual=t1 - t0, time_flights=t2 - t1, time_cancel=t3 - t2, cancel=cancel_info)
    diag['tally'] = backend.tally(state.a, f, driver.seed_of(cfg.seed, n, 'tally'))
    if tw.rq is not None and tw.B is not None:
        lt_r, dp_r = lr._last_tallies, getattr(lr, 'd_prop', None)
        lr._last_tallies = last_t
        try:
            tw.rq.step(st.a, f_t, tw.B, backend.k_mg_field, st.k, int(lr.mg.get('stride', 1) or 1))
        finally:
            lr._last_tallies = lr_ = lt_r
            if dp_r is not None:
                lr.d_prop = dp_r
    diag['twin'] = dict(k=st.k, k_next=k_next_t, f=f_t, loss=loss_t, k_balance=f_t / loss_t, a_s=st.a[0],
                        a_f=st.a[1], P_B=tw.P_B, A_B=tw.A_B, W_abs=float(np.abs(cand['wt']).sum()),
                        inj_abs=inj_abs_t, time_residual=t_twin_res,
                        pair_share=pair_share, n_res=(nr, nt),
                        inj_net=(float(cand['w'][:nr].sum()), float(cand_t['w'].sum())))

    # keyed comb of the mixture magnitude, both weights kept in proportion
    m = np.abs(cand['w']) + np.abs(cand['wt'])
    keep = m > 0
    cand = {k_: v[keep] for k_, v in cand.items()}
    m = m[keep]
    M = m.sum()
    u = M / cfg.N_B
    U = crn.unit(crn.mix(cand['key'], np.uint64(n), 3))
    c = np.floor(m / u + U).astype(np.int64)
    idx = np.repeat(np.arange(len(m)), c)
    out = {k_: v[idx] for k_, v in cand.items()}
    out['w'] = cand['w'][idx] * (u / m[idx])
    out['wt'] = cand['wt'][idx] * (u / m[idx])
    first = np.r_[0, np.cumsum(c)[:-1]]
    ordn = np.arange(len(idx)) - np.repeat(first, c)
    out['key'] = crn.mix(cand['key'][idx], ordn.astype(np.uint64), 4)
    diag['size_resampled'] = len(out['w'])
    diag['time'] = time.perf_counter() - t0
    tw.state = driver.State(k=k_next_t, a=a_next_t, b=b_t, bank=None, n=n + 1, P=1.0, balance=bal_t)
    return driver.State(k=k_next, a=a_next, b=b, bank=out, n=n + 1, P=f, balance=balance), diag


def k_final(tw):
    """The twin's final eigenvalue from its fixed constants and the active
    generations (cone constants on tag s, as in every generation)."""
    cb = tw.cb
    X, L = np.asarray(cb.fixed['X'], float), np.asarray(cb.fixed['L'], float)
    cX = tw.cone['X'] / tw.cone['n'] if tw.cone is not None and tw.cone['n'] > 0 else 0.0
    cL = tw.cone['L'] / tw.cone['n'] if tw.cone is not None and tw.cone['n'] > 0 else 0.0
    return (sum(float(a @ X) + a[0] * cX + P for a, P, _ in cb.act) /
            sum(float(a @ L) + a[0] * cL + A for a, _, A in cb.act))
