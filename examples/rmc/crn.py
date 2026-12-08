"""Correlated-statepoint support: shared lagged statistics and lineage keys.

Two runs of the iteration with the same seed base and different compositions
(the node r and the step t) are correlated only where their samples coincide.
Three devices make them coincide without changing either run's law.

Shared lagged statistics (RMC_SHARE_SAVE=DIR in r, RMC_SHARE_LOAD=DIR in t).
Every quantity that shapes a generation's draws and is built from earlier
generations (adaptive state proposal, lane-energy density, site allocation,
tally-energy importance, the T3+T4 proposal, the constants' sampling decision)
is saved by r at the point where it is used and loaded by t at the same point.
A proposal fixed before t's draws from another run's history is exact for t,
because r's statistics of generation n depend on the seeds of generations
0..n-1 only, which t's generation n does not use.

Lineage keys (RMC_KEYED=1). Every particle carries a 64-bit key: fresh
particles hash (generation, position in the injection), children hash (parent
key, ordinal). The comb is stochastic rounding with one uniform per particle
hashed from its key, flights draw their streams from the parent's key, and the
exact reweightings' record groups are formed within (energy, region) strata
by hashed buckets, so that a small change of weights or of a few particles
changes the selection of only those particles. Every device is unbiased:
stochastic rounding keeps E[copies] = |w|/u, any partition of the records is a
valid grouping, and the streams are independent across keys.
"""
import os
import pickle

import numpy as np

M64 = np.uint64(0xFFFFFFFFFFFFFFFF)


def mix(*parts):
    """splitmix64 hash of uint64 arrays (broadcast), vectorized."""
    with np.errstate(over='ignore'):
        h = np.uint64(0x9E3779B97F4A7C15)
        for p in parts:
            x = np.asarray(p).astype(np.uint64) ^ h
            x = (x + np.uint64(0x9E3779B97F4A7C15))
            x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
            x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
            h = x ^ (x >> np.uint64(31))
        return h


def unit(h):
    """uniform in [0, 1) from a uint64 hash."""
    return (np.asarray(h, np.uint64) >> np.uint64(11)).astype(np.float64) * (1.0 / 9007199254740992.0)


def keyed():
    return os.environ.get('RMC_KEYED', '') not in ('', '0')


# ----------------------------------------------------------------- sharing
_counters = {}
_override = {}      # in-process sharing (twin.py): tag -> {attr: value}


_MISSING = '__crn_missing__'


def share(tag, obj, attrs):
    """Save (r) or load (t) the listed attributes of obj at sync point tag.
    Called once per generation at each sync point, in the same order in both
    runs; returns True if values were loaded."""
    if tag in _override:
        for a_, v_ in _override[tag].items():
            setattr(obj, a_, v_)
        return True
    save, load = os.environ.get('RMC_SHARE_SAVE'), os.environ.get('RMC_SHARE_LOAD')
    if not save and not load:
        return False
    n = _counters.get(tag, 0)
    _counters[tag] = n + 1
    if save:
        os.makedirs(save, exist_ok=True)
        with open(os.path.join(save, f'{tag}_{n:04d}.pkl'), 'wb') as f:
            pickle.dump({a: getattr(obj, a, _MISSING) for a in attrs}, f, protocol=4)
        return False
    path = os.path.join(load, f'{tag}_{n:04d}.pkl')
    if not os.path.exists(path):
        raise RuntimeError(f'RMC_SHARE_LOAD: {path} missing (the node run must be at least as long)')
    with open(path, 'rb') as f:
        d = pickle.load(f)
    for a, v in d.items():
        if isinstance(v, str) and v == _MISSING:
            if hasattr(obj, a):
                delattr(obj, a)
        elif v is None and not hasattr(obj, a):
            pass          # files written before the sentinel: None stood for absent
        else:
            setattr(obj, a, v)
    return True


# -------------------------------------------------------------- lineage keys
def injection_keys(gen, n):
    return mix(np.full(n, gen, np.uint64), np.arange(n, dtype=np.uint64), 1)


def child_keys(parent_keys, parent_index):
    """Keys of children from their parent's key and their ordinal among the
    parent's children (children are listed in flight order)."""
    par = np.asarray(parent_index, np.int64)
    n = len(par)
    if n == 0:
        return np.zeros(0, np.uint64)
    o = np.argsort(par, kind='stable')
    ps = par[o]
    start = np.r_[0, np.flatnonzero(np.diff(ps)) + 1]
    ordn = np.empty(n, np.int64)
    ordn[o] = np.arange(n) - np.repeat(start, np.diff(np.r_[start, n]))
    return mix(np.asarray(parent_keys, np.uint64)[par], ordn.astype(np.uint64), 2)


def resample(bank, n, gen):
    """Unbiased compression by stochastic rounding keyed per particle: copies
    floor(|w|/u + U(key, gen)) with u = W/n, each of weight sgn(w) u. The
    number of particles fluctuates about n."""
    a = np.abs(bank['w'])
    W = a.sum()
    if len(a) == 0 or W == 0.0:
        return bank
    u = W / n
    U = unit(mix(bank['key'], np.uint64(gen), 3))
    c = np.floor(a / u + U).astype(np.int64)
    idx = np.repeat(np.arange(len(a)), c)
    out = {k: v[idx] for k, v in bank.items()}
    out['w'] = np.sign(bank['w'][idx]) * u
    # copy keys: parent key and copy ordinal
    first = np.r_[0, np.cumsum(c)[:-1]]
    ordn = np.arange(len(idx)) - np.repeat(first, c)
    out['key'] = mix(bank['key'][idx], ordn.astype(np.uint64), 4)
    return out


def groups(strata, keys, G, members=None):
    """Record groups in the usual order (strata, then a tiebreak) cut every G
    records, with the tiebreak hashed from the keys instead of drawn at
    random: a record that appears or vanishes then moves the later group
    boundaries by one position, which changes each later group by about two
    of its G members, instead of reshuffling every stratum. Returns (gid,
    offsets, members) in CSR form."""
    strata = np.asarray(strata)
    n = len(strata)
    if n == 0:
        return np.zeros(0, np.int64), np.zeros(1, np.int64), np.zeros(0, np.int64)
    order = np.lexsort((mix(keys, 5), strata))
    gid = np.empty(n, np.int64)
    gid[order] = np.arange(n) // G
    n_g = (n + G - 1) // G
    off = np.minimum(np.arange(n_g + 1) * G, n).astype(np.int64)
    return gid, off, order.astype(np.int64)
