"""Shared pieces of the ceiling analyses (sample, scores, information identities)."""
import os, ctypes
import numpy as np, lab2d as l2, rmc_vs_analog as rv

rv.MC.firstflight_run.argtypes = [ctypes.c_long, rv.dp, rv.dp, rv.dp, rv.ip, rv.dp]


def setup():
    L = l2.Lab2D(); B = rv.Bench(L)
    prep = dict(np.load('_rva_prep.npz')); adj = dict(np.load('_ring_adj.npz'))
    m0 = dict(np.load('_best_L0.npz'), L=0, nk=1)
    cc2 = dict(np.load('_best_L2.npz'), L=2, nk=4)
    c4 = dict(np.load('_best_L4.npz'), L=4, nk=9)
    F0 = L.lowmg(m0)
    imp = np.load('_imp_c8.npy')
    a = B.analog(400000, seed=3)
    R = a['mean'][:-1]; vA = a['var'][:-1] / R ** 2
    return L, B, a, R, vA, F0, cc2, c4, imp, prep, adj


def sample(L, B, f, nm, NS, imp, adj):
    q0 = np.abs(f['qs'][:, :, 0]) * L.area[:, None] + 1e-30
    Pb = q0 * np.sqrt(imp + 1e-12 * imp.max()); Pb = (Pb / Pb.sum()).ravel()
    st = B.states_from_table(Pb, NS, seed=5000 + len(nm))
    n = len(st['x'])
    h1 = np.zeros((n, rv.NT))
    rv.MC.firstflight_run(n, np.ascontiguousarray(st['x']), np.ascontiguousarray(st['y']), np.ascontiguousarray(st['om']),
                          np.ascontiguousarray(st['e'], np.int32), h1)
    L._bind(np.ascontiguousarray((adj['S'] / l2.YC[0])[..., None]))
    G = h1 + L.trace(st['x'], st['y'], -st['om'], st['e'])
    z = np.load(f'_ceil_{nm}_{NS}.npz')
    return st, st['dens'], h1, G, z['r1'], z['r2']


def infos(L, B, st, pb, S, r1, r2, E2, Ptab, R, vA):
    rbar = 0.5 * (r1 + r2)
    delta = ((rbar / pb)[:, None] * S).mean(0)
    ptab = 0.7 * Ptab[st['cell']] / (L.area[st['cell'] // L.grid.n] * 4 * np.pi) + 0.3 * pb
    Gm = np.sqrt(((S / R) ** 2).sum(1))
    pdir = ptab * Gm / (ptab * Gm / pb).mean(); pdir = 0.8 * pdir + 0.2 * ptab
    rabs = np.sqrt(np.maximum(r1 * r2, 0))
    popt = rabs * Gm / (rabs * Gm / pb).mean(); popt = 0.9 * popt + 0.1 * pdir     # near-optimal, defensive
    out = {}
    for pname, p in (('table', ptab), ('table x own importance', pdir), ('near-optimal (|r| own importance)', popt)):
        v = (E2[:, None] * S ** 2 / (p * pb)[:, None]).mean(0) - delta ** 2
        out[pname] = vA / (v / R ** 2)
    return out
