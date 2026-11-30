"""Convergence of the add-back's injected measure over generations: Monte
Carlo states against randomized quasi-Monte Carlo states.

The field is frozen, so the add-back integrand r(z) is the same function in
every generation, and the run accumulates sum_n r^_n. With independent
states the accumulated error of any functional decays as N^-1/2; with the
states of generation n taken from the n-th block of 2^m points of one
Owen-scrambled Sobol' sequence (cell by inverse CDF, position, energy and
direction from the remaining coordinates), the accumulated measure is a
randomized QMC estimate whose error can decay faster.

Intercepts gates/field_lab.py's first hybrid add-back call to get the
field, the control and the cell proposal, then for R randomizations and N
generations draws the states both ways, evaluates the add-back with M lines,
and records functionals of the weights: totals by (material, energy bin)
and by (region, group).

Usage: python gates/qmc_inject.py OUT.npz [--R R --N N --m LOG2_STATES --M LINES] -- <field_lab args>
"""
import sys

import numpy as np

argv = sys.argv[1:]
cut = argv.index('--')
own, rest = argv[:cut], argv[cut + 1:]
out = own[0]
opt = dict(R=6, N=32, m=11, M=64)
for i in range(1, len(own), 2):
    opt[own[i].lstrip('-')] = int(own[i + 1])

import openmc.lib.rmc as rmc  # noqa: E402
from scipy.stats import qmc  # noqa: E402

_orig = rmc.backward_residual_s


def draw(lr, Fs, pedges, n, U, rng):
    """States from the cell proposal Fs with the uniforms U [n, 7] (cell,
    position x3, energy, mu, phi); positions rejected from the region's box
    fall back to independent uniforms."""
    a = Fs.ravel()
    cdf = np.cumsum(a)
    cell = np.minimum(np.searchsorted(cdf, U[:, 0] * cdf[-1], side='right'), a.size - 1)
    nbin = Fs.shape[1]
    reg, j = cell // nbin, cell % nbin
    lo, hi = lr.rep.lo[reg], lr.rep.hi[reg]
    r = lo + (hi - lo) * U[:, 1:4]
    ok = lr.rmc.field_locate(r) == reg
    todo = np.flatnonzero(~ok)
    while todo.size:
        cand = lo[todo] + (hi[todo] - lo[todo]) * rng.random((todo.size, 3))
        k = lr.rmc.field_locate(cand) == reg[todo]
        r[todo[k]] = cand[k]
        todo = todo[~k]
    E = pedges[j] + U[:, 4] * (pedges[j + 1] - pedges[j])
    mu = 2 * U[:, 5] - 1
    ph = 2 * np.pi * U[:, 6]
    st = np.sqrt(np.maximum(0, 1 - mu ** 2))
    u = np.column_stack([st * np.cos(ph), st * np.sin(ph), mu])
    # weight factor: cell volume x energy width x 4 pi / (n p_cell)
    p = a[cell] / cdf[-1]
    fac = lr.V[reg] * (pedges[j + 1] - pedges[j]) * 4 * np.pi / (n * p)
    return r, u, E, reg, j, fac, float(ok.mean())


def _wrap(x, u, E, phi_cv, M=16, J=64, a=(1.0, 1.0), b_s=1.0, rr_tau=2.0, rr_p=0.5,
          seed=1, slot=1, hybrid=False):
    if not hybrid:
        return _orig(x, u, E, phi_cv, M, J, a, b_s, rr_tau, rr_p, seed, slot, hybrid)
    fr = sys._getframe(1).f_locals
    lr, Fs, pedges = fr['self'], fr['Fs'], fr['pedges']
    R, N, n, Ml = opt['R'], opt['N'], 2 ** opt['m'], opt['M']
    G_edges = np.array(rmc.field_groups())
    ebins = np.logspace(-5, np.log10(2e7), 61)
    nreg = len(lr.V)
    mat = np.asarray(lr.region_mat)
    res = {}
    for meth in ('mc', 'qmc'):
        F1 = np.zeros((R, N, 2, 60))          # (material, energy bin) totals
        F2 = np.zeros((R, N, nreg, len(G_edges) - 1))
        acc = []
        for rep in range(R):
            rng = np.random.default_rng(1000 * rep + (7 if meth == 'qmc' else 3))
            sob = qmc.Sobol(7, scramble=True, seed=rng) if meth == 'qmc' else None
            for g in range(N):
                U = sob.random(n) if sob is not None else rng.random((n, 7))
                r, uu, EE, reg, j, fac, okf = draw(lr, Fs, pedges, n, U, rng)
                acc.append(okf)
                w = _orig(r, uu, EE, phi_cv, Ml, J, a, b_s, rr_tau, rr_p,
                          seed + 100000 * rep + 101 * g + (55 if meth == 'qmc' else 0), slot, hybrid)[:, 0] * fac
                mi = np.clip(mat[reg], 0, 1)
                eb = np.clip(np.searchsorted(ebins, EE) - 1, 0, 59)
                np.add.at(F1[rep, g], (mi, eb), w)
                gb = np.clip(np.searchsorted(G_edges, EE, side='right') - 1, 0, len(G_edges) - 2)
                np.add.at(F2[rep, g], (reg, gb), w)
            print(meth, 'rep', rep, 'done', flush=True)
        res[meth + '_F1'], res[meth + '_F2'] = F1, F2
        res[meth + '_accept'] = np.mean(acc)
    np.savez(out, **res)
    # error of the running mean against the pooled reference
    for key in ('F1', 'F2'):
        ref = 0.5 * (res['mc_' + key].mean((0, 1)) + res['qmc_' + key].mean((0, 1)))
        scale = np.abs(ref).sum()
        for meth in ('mc', 'qmc'):
            Fm = res[meth + '_' + key]
            line = []
            for Nn in (1, 2, 4, 8, 16, 32, 64):
                if Nn > N:
                    break
                run = Fm[:, :Nn].mean(1)                      # [R, ...]
                # across-replica spread of the running mean (L1 over cells)
                sd = run.std(0, ddof=1)
                line.append('%d:%.4f' % (Nn, np.abs(sd).sum() / scale))
            print('%s %s  L1 spread / L1 ref: %s' % (key, meth, ' '.join(line)), flush=True)
    raise SystemExit(0)


rmc.backward_residual_s = _wrap
sys.argv = [sys.argv[0].replace('qmc_inject', 'field_lab')] + rest
sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent))
import field_lab  # noqa: E402
field_lab.main()
