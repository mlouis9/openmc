"""Event-based Monte Carlo on the laboratory's discrete chain.

Every particle is processed one collision at a time, all particles at once (the event
loop of GPU Monte Carlo codes): flight -> collision cell, score the collision estimator,
choose scatter kernel or absorption, sample the outgoing energy. Three estimators:

  analog     histories from the fission source q (weight 1);
  rmc        residual states drawn from |r| with weight sign(r) |r|_1, analog continuation;
  rmc_pair   residual states drawn in (+,-) pairs from the proximity coupling of r+ and r-
             (plus the unmatched excess), the two members of a pair transported with
             common random numbers; when they reach the same state they coincide for the
             rest of the history and cancel exactly.

Each returns per-sample scores (one row per history, state or pair) so that variances,
covariances between responses and costs (collisions, state evaluations) can be formed.
These are the quantities the exact functionals in theory.py predict.
"""
from __future__ import annotations

import numpy as np


class ChainSampler:
    def __init__(self, L, H):
        self.L = L
        self.H = np.asarray(H)                      # (J, Nc, Ne)
        g = L.grid
        self.Ne, self.Nc, self.th = g.n, L.Nc, g.thermal
        self.Pcdf = np.cumsum(L.P, axis=2)          # (Ne, Nc, Nc)
        self.Pcdf[:, :, -1] = 1.0
        k = L.kernels
        S = np.stack([kk["S"] for kk in k], axis=-1)            # (Nc, Ne, nk)
        self.Rcdf = np.cumsum(S, axis=-1)                       # scatter channels; rest absorbs
        self.Tcdf = [np.cumsum(kk["T"], axis=1) for kk in k]
        for T in self.Tcdf:
            T[:, -1] = 1.0
        self.nk = len(k)

    def _row_search(self, cdf, rows, u):
        """Smallest m with cdf[rows, m] > u, vectorized binary search."""
        lo = np.zeros(len(rows), dtype=np.int64)
        hi = np.full(len(rows), cdf.shape[1] - 1, dtype=np.int64)
        while True:
            active = lo < hi
            if not active.any():
                return lo
            mid = (lo + hi) // 2
            go_right = cdf[rows, mid] <= u
            lo = np.where(active & go_right, mid + 1, lo)
            hi = np.where(active & ~go_right, mid, hi)

    def step(self, c, e, U):
        """One collision for particles at emission states (c, e) with uniforms U (n, 3).
        Returns (c', e_next, alive, scores (n, J)) where scores are the collision
        estimator at the collision site."""
        u1, u2, u3 = U[:, 0], U[:, 1], U[:, 2]
        cdf = self.Pcdf[e, c, :]                                 # (n, Nc)
        c2 = (cdf <= u1[:, None]).sum(axis=1)
        c2 = np.minimum(c2, self.Nc - 1)
        sc = self.H[:, c2, e].T                                  # (n, J)
        rc = self.Rcdf[c2, e, :]                                 # (n, nk)
        ch = (rc <= u2[:, None]).sum(axis=1)                     # channel index; nk = absorb
        alive = ch < self.nk
        e2 = e.copy()
        for kk in range(self.nk):
            m = alive & (ch == kk)
            if m.any():
                e2[m] = self._row_search(self.Tcdf[kk], e[m], u3[m])
        return c2, e2, alive, sc

    def run(self, c, e, w, rng, pairs=None, max_steps=100000):
        """Transport particles from emission states until absorption.
        pairs: optional array of partner indices for common random numbers (each pair
        member uses the uniforms of the lower index). Returns per-particle score sums
        (n, J) and collision counts (n,)."""
        n = len(c)
        J = self.H.shape[0]
        tot = np.zeros((n, J))
        ncol = np.zeros(n, dtype=np.int64)
        idx = np.arange(n)
        c, e, w = c.copy(), e.copy(), w.copy()
        lead = idx if pairs is None else np.minimum(idx, pairs)
        for _ in range(max_steps):
            if len(idx) == 0:
                break
            U_all = rng.random((n, 3))                           # one draw per particle slot
            U = U_all[lead[idx]]
            c2, e2, alive, sc = self.step(c, e, U)
            tot[idx] += w[:, None] * sc
            ncol[idx] += 1
            keep = alive
            idx, c, e, w = idx[keep], c2[keep], e2[keep], w[keep]
        return tot, ncol


def sample_states(weights, n, rng):
    p = weights.ravel() / weights.sum()
    cdf = np.cumsum(p)
    k = np.searchsorted(cdf, rng.random(n) * cdf[-1], side="right")
    return np.minimum(k, len(p) - 1)


def analog(S: ChainSampler, q, n, rng):
    k = sample_states(q, n, rng)
    c, e = np.divmod(k, S.Ne)
    tot, ncol = S.run(c, e, np.ones(n), rng)
    return dict(scores=tot, cost=ncol.astype(float), evals=np.zeros(n))


def rmc(S: ChainSampler, r, n, rng):
    a = np.abs(r)
    k = sample_states(a, n, rng)
    c, e = np.divmod(k, S.Ne)
    w = np.sign(r.ravel()[k]) * a.sum()
    tot, ncol = S.run(c, e, w, rng)
    return dict(scores=tot, cost=ncol.astype(float), evals=np.ones(n))


def proximity_coupling(r, Nc):
    """The proximity coupling of theory.pairing_floor as explicit segments
    (index+, index-, mass) and the unmatched excess measure."""
    from .theory import _quantile_pairs
    rp = np.maximum(r, 0).ravel()
    rm = np.maximum(-r, 0).ravel()
    Ne = r.shape[1]
    cell = np.repeat(np.arange(Nc), Ne)
    leth = np.tile(np.arange(Ne), Nc)
    rem_p, rem_m = rp.copy(), rm.copy()
    segs = []
    for cc in range(Nc):
        sel = cell == cc
        mp, mm = rp[sel].sum(), rm[sel].sum()
        m = min(mp, mm)
        if m <= 0:
            continue
        wp, wm = rp[sel] * (m / mp), rm[sel] * (m / mm)
        ip, im, w = _quantile_pairs(leth[sel], wp, wm)
        idx = np.nonzero(sel)[0]
        segs.append((idx[ip], idx[im], w))
        rem_p[sel] -= wp
        rem_m[sel] -= wm
    rem_p, rem_m = np.maximum(rem_p, 0), np.maximum(rem_m, 0)
    mp, mm = rem_p.sum(), rem_m.sum()
    m = min(mp, mm)
    if m > 0:
        wp, wm = rem_p * (m / mp), rem_m * (m / mm)
        segs.append(_quantile_pairs((cell * Ne + leth).astype(float), wp, wm))
        rem_p -= wp
        rem_m -= wm
    exc = np.maximum(rem_p, 0) - np.maximum(rem_m, 0)
    ip = np.concatenate([s[0] for s in segs])
    im = np.concatenate([s[1] for s in segs])
    w = np.concatenate([s[2] for s in segs])
    return ip, im, w, exc


def rmc_pair(S: ChainSampler, r, n_pairs, rng, coupled=True, coupling=None):
    """Paired residual estimator. Each sample is one pair (plus, with probability
    proportional to its mass, one excess state is added as a separate sample set).
    Returns per-pair score differences; the excess part is returned separately."""
    ip, im, w, exc = coupling if coupling is not None else proximity_coupling(r, S.Nc)
    m = w.sum()
    cdf = np.cumsum(w)
    kk = np.minimum(np.searchsorted(cdf, rng.random(n_pairs) * cdf[-1], side="right"), len(w) - 1)
    zp, zm = ip[kk], im[kk]
    c = np.concatenate([zp // S.Ne, zm // S.Ne])
    e = np.concatenate([zp % S.Ne, zm % S.Ne])
    wt = np.concatenate([np.full(n_pairs, m), np.full(n_pairs, -m)])
    pairs = np.concatenate([np.arange(n_pairs) + n_pairs, np.arange(n_pairs)]) if coupled else None
    tot, ncol = S.run(c, e, wt, rng, pairs=pairs)
    pair_scores = tot[:n_pairs] + tot[n_pairs:]
    cost = (ncol[:n_pairs] + ncol[n_pairs:]).astype(float)
    out = dict(scores=pair_scores, cost=cost, evals=np.full(n_pairs, 2.0), matched_mass=m)
    e_mass = np.abs(exc).sum()
    if e_mass > 0:
        out["excess_mass"] = e_mass
        out["excess"] = exc
    return out


def summarize(res, R_norm):
    """Per-sample relative variance (per response), cost per sample, and the raw mean."""
    s = res["scores"] / R_norm[None, :]
    return dict(mean=s.mean(axis=0), var=s.var(axis=0, ddof=1), cost=res["cost"].mean(),
                evals=res["evals"].mean(), n=len(s))


def _maxcouple(p, pp, u, v, w):
    """Maximal coupling of discrete distributions p, pp (rows, (n, K)): X ~ p by u;
    Y = X with probability min(1, pp(X)/p(X)) (uniform v); otherwise Y from the
    normalized excess (pp - p)+ by uniform w. Returns X, Y, coalesced flag."""
    n, K = p.shape
    cp = np.cumsum(p, axis=1)
    X = np.minimum((cp <= (u * cp[:, -1])[:, None]).sum(axis=1), K - 1)
    px = p[np.arange(n), X]
    ppx = pp[np.arange(n), X]
    same = v * px <= ppx
    Y = X.copy()
    rej = ~same
    if rej.any():
        ex = np.maximum(pp[rej] - p[rej], 0.0)
        ce = np.cumsum(ex, axis=1)
        tot = ce[:, -1]
        Yr = np.minimum((ce <= (w[rej] * tot)[:, None]).sum(axis=1), K - 1)
        Y[rej] = Yr
    return X, Y, same


def rmc_pair_maximal(S: ChainSampler, r, n_pairs, rng, coupling=None, max_steps=100000):
    """Paired residual states, then a maximal coupling of the two members at every stage
    of every collision (flight cell, reaction channel, outgoing energy). When the members
    occupy the same state their futures are identical with opposite weights: they are
    annihilated, exactly. Returns per-pair scores, collision cost and coalescence times."""
    ip, im, w, exc = coupling if coupling is not None else proximity_coupling(r, S.Nc)
    m = w.sum()
    cdf = np.cumsum(w)
    kk = np.minimum(np.searchsorted(cdf, rng.random(n_pairs) * cdf[-1], side="right"), len(w) - 1)
    c1, e1 = ip[kk] // S.Ne, ip[kk] % S.Ne
    c2, e2 = im[kk] // S.Ne, im[kk] % S.Ne
    J = S.H.shape[0]
    tot = np.zeros((n_pairs, J))
    cost = np.zeros(n_pairs)
    t_coal = np.full(n_pairs, -1)
    idx = np.arange(n_pairs)
    a1 = np.ones(n_pairs, bool)   # member alive flags
    a2 = np.ones(n_pairs, bool)
    nk = S.nk
    for step in range(max_steps):
        if len(idx) == 0:
            break
        n = len(idx)
        U = rng.random((n, 9))
        both = a1 & a2
        # --- flight
        P1 = S.L.P[e1, c1, :]
        P2 = S.L.P[e2, c2, :]
        X, Y, _ = _maxcouple(P1, P2, U[:, 0], U[:, 1], U[:, 2])
        # members alone (partner absorbed) just sample their own marginal
        Y = np.where(a2 & ~a1, np.minimum((np.cumsum(P2, 1) <= U[:, 0:1]).sum(1), S.Nc - 1), Y)
        tot[idx] += m * (S.H[:, X, e1].T * a1[:, None]) - m * (S.H[:, Y, e2].T * a2[:, None])
        cost[idx] += a1.astype(float) + a2.astype(float)
        # --- reaction channel (nk scatter channels + absorption)
        def chan(cc, ee):
            rc = S.Rcdf[cc, ee, :]
            pr = np.diff(np.concatenate([np.zeros((len(cc), 1)), rc, np.ones((len(cc), 1))], axis=1), axis=1)
            return np.maximum(pr, 0.0)
        R1, R2 = chan(X, e1), chan(Y, e2)
        K1, K2, _ = _maxcouple(R1, R2, U[:, 3], U[:, 4], U[:, 5])
        K2 = np.where(a2 & ~a1, np.minimum((np.cumsum(R2, 1) <= U[:, 3:4]).sum(1), nk), K2)
        s1 = a1 & (K1 < nk)
        s2 = a2 & (K2 < nk)
        n1, n2 = e1.copy(), e2.copy()
        # --- outgoing energy
        for k in range(nk):
            T = S.L.kernels[k]["T"]
            jointk = s1 & s2 & (K1 == k) & (K2 == k)
            if jointk.any():
                X2, Y2, _ = _maxcouple(T[e1[jointk]], T[e2[jointk]], U[jointk, 6], U[jointk, 7], U[jointk, 8])
                n1[jointk], n2[jointk] = X2, Y2
            lone1 = s1 & (K1 == k) & ~jointk
            if lone1.any():
                n1[lone1] = S._row_search(S.Tcdf[k], e1[lone1], U[lone1, 6])
            lone2 = s2 & (K2 == k) & ~jointk
            if lone2.any():
                n2[lone2] = S._row_search(S.Tcdf[k], e2[lone2], U[lone2, 8])
        a1, a2 = s1, s2
        c1, e1, c2, e2 = X, n1, Y, n2
        coal = a1 & a2 & (c1 == c2) & (e1 == e2)
        t_coal[idx[coal]] = step + 1
        a1 = a1 & ~coal
        a2 = a2 & ~coal
        keep = a1 | a2
        idx, c1, e1, c2, e2, a1, a2 = idx[keep], c1[keep], e1[keep], c2[keep], e2[keep], a1[keep], a2[keep]
    return dict(scores=tot, cost=cost, evals=np.full(n_pairs, 2.0), t_coal=t_coal, matched_mass=m)
