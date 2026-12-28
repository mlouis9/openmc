"""The row (lattice scaling study, round 22): n identical copies of the fast pin
cell along x, reflective only at the row's two ends (rmc::Row, rmc.set_row).

Every pin's field and residual are the same, so the field, the long rays, the
RESOLVE lanes and the injection's own estimates stay in the local cell (pin 0).
The residual of the replicated field in the row is the replicated residual, so
its population in the row is the pin's with every particle translated to a
pin drawn uniformly: weights stay in per-pin units (row totals over n), and
the row's sums are unbiased for one pin's. The bank then carries row
positions; its flights, their expected-value paths and the exact
cancellation's paths cross the pins' faces in C++ (RowScope).

Per-pin estimates: pin p's rate is the field part (L + D + C, shared by all
pins: the same in every pin by symmetry, unbiased for each) plus n B_p, with
B_p the expected-value path tally of the bank in pin p (sum_p B_p = B).

Coarse rebalance (rebalance()): the bank's signed weight per (pin, tag) is
moved to the pins' mean before the comb, each pin's positive weights scaled by
1 + alpha and its negative ones by 1 - alpha (alpha = shift over the pin's
absolute weight, so the factors stay near one). It removes the pin-to-pin
modes that the bank's correction carries from generation to generation. In
this row the pins are identical, so the mean is the coarse (CMFD) solution's
pin source exactly and the rebalance adds no mean shift by symmetry; in a
lattice with different pins the target is a coarse solve's, which is where a
CMFD-type bias would enter.
"""
import numpy as np

N, P, X0 = 1, 0.0, 0.0
REBALANCE = 'off'
_R = None


def setup(rmc, n, fast_pin, rebalance='off'):
    """n pins of the fast pin cell (fast_pin = the --fast-pin arguments:
    x0 x1 y0 y1 ...)."""
    global N, P, X0, REBALANCE, _R
    x0, x1 = float(fast_pin[0]), float(fast_pin[1])
    N, P, X0, REBALANCE = int(n), x1 - x0, x0, rebalance
    rmc.set_row(N, P, X0)
    _R = rmc.field_n_regions()
    return dict(n=N, pitch=P, x0=X0, rebalance=REBALANCE)


def on():
    return N > 1


def pins(r):
    """Pin index of row positions r [m, 3] (on a face: the lower pin's
    neighbour by floor, as rmc::row_pin with no direction)."""
    r = np.asarray(r, float).reshape(-1, 3)
    return np.clip(np.floor((r[:, 0] - X0) / P).astype(np.int64), 0, N - 1)


def region_key(rmc, r):
    """Field region of row positions made distinct per pin (region + R pin),
    for groupings that must not mix pins."""
    reg = np.maximum(rmc.field_locate(r), 0).astype(np.int64)
    if not on():
        return reg
    return reg + int(_R) * pins(r)


def assign(cand, seed):
    """The injection in the row: every particle translated to a uniformly
    drawn pin (exact: the row's residual over n is the uniform mixture of the
    pin's translates). Returns the new population and its pin indices."""
    if not on() or len(cand['w']) == 0:
        return cand, np.zeros(len(cand['w']), np.int64)
    p = np.random.default_rng(seed).integers(0, N, len(cand['w']))
    out = dict(cand)
    r = np.array(cand['r'], float, copy=True).reshape(-1, 3)
    r[:, 0] += p * P
    out['r'] = r
    return out, p


def pin_sums(pop):
    """Signed and absolute weight per (pin, tag) [2, N, 2]."""
    p = pins(pop['r'])
    t = np.asarray(pop['tag'], np.int64)
    w = np.asarray(pop['w'], float)
    k = p * 2 + t
    return np.stack([np.bincount(k, weights=w, minlength=2 * N).reshape(N, 2),
                     np.bincount(k, weights=np.abs(w), minlength=2 * N).reshape(N, 2)])


def rebalance(pop):
    """Coarse rebalance of the population's per-(pin, tag) signed weight to
    the pins' mean (see the module notes). Returns (population, diagnostics)."""
    if not on() or REBALANCE == 'off' or len(pop['w']) == 0:
        return pop, None
    S, A = pin_sums(pop)
    shift = S.mean(0, keepdims=True) - S                  # [N, 2], sums to 0 over pins
    alpha = np.where(A > 0, shift / np.where(A > 0, A, 1.0), 0.0)
    alpha = np.clip(alpha, -0.9, 0.9)                     # never flips a sign
    p = pins(pop['r'])
    t = np.asarray(pop['tag'], np.int64)
    w = np.asarray(pop['w'], float)
    a = alpha[p, t]
    out = dict(pop)
    out['w'] = w * np.where(w >= 0, 1.0 + a, 1.0 - a)
    S2, _ = pin_sums(out)
    return out, dict(rel_shift=float(np.abs(shift).sum() / max(A.sum(), 1e-300)),
                     alpha_max=float(np.abs(alpha).max()),
                     resid=float(np.abs(S2 - S2.mean(0, keepdims=True)).sum() / max(A.sum(), 1e-300)),
                     clipped=int((np.abs(shift / np.where(A > 0, A, 1.0)) > 0.9).sum()))
