"""Randomized quasi-Monte Carlo for the add-back's states: convergence rate
of the fresh states' first-flight pin response.

Runs the production iteration (stage8.py with the arguments after --) up
to the add-back of generation AT, takes the field, the amplitudes and the
cell proposal Fs of that generation, and then, with everything frozen,
draws the add-back's primary states repeatedly by several placements:

  iid    production: cell counts by stochastic rounding of n |Fs| / sum,
         position, energy and direction independent uniforms
  sys    one systematic comb over the region-major cell order
  rqmc   one Owen-scrambled Sobol' point per state (cell by inverse CDF over
         the region-major order, position in the region's box, energy in
         the cell, direction), a fresh scrambling per block

and, for the sequence test, rqmcs: one scrambled sequence across the
generations, block g being points [g n, (g + 1) n).

Every state's weight is the add-back's defect over the expected state
density (exactly as in production), and the functional is the fresh states'
expected-value first-flight nu-fission per fuel region, Y_j = sum_i w_i g_j(z_i),
obtained by flying every state once (unit flight weight, the state's weight
carried as the twin ratio, which multiplies the path tally only).

Two tests:
  rate  R replicas of one block at n = 2^m for m in MLIST: Var(Y) against n
  seq   R replicas of N consecutive blocks of n: error of the running mean
        against the number of blocks

Line noise: in the rate test every block is also evaluated a second time
with other line seeds (same states), which gives the line-noise part of
Var(Y) as Var(Y1 - Y2) / 2.

Usage: python gates/rqmc_lab.py OUT.npz [--at 6 --R 16 --mlist 11,12,13,14
       --seq_R 8 --seq_N 32 --seq_m 13 --tests rate,seq] -- <stage8 args>
"""
import os
import sys
import time

import numpy as np

argv = sys.argv[1:]
cut = argv.index('--')
own, rest = argv[:cut], argv[cut + 1:]
OUT = own[0]
opt = dict(at='6', R='16', mlist='11,12,13,14', seq_R='8', seq_N='32', seq_m='13', tests='rate,seq',
           modes='iid,sys,rqmc', seq_modes='iid,rqmc,rqmcs')
for i in range(1, len(own), 2):
    opt[own[i].lstrip('-')] = own[i + 1]

import openmc.lib.rmc as rmc  # noqa: E402
from scipy.stats import qmc  # noqa: E402

_orig = rmc.backward_residual_s
_calls = [0]


def place(lr, Fs, n, pedges, rng, mode, U=None):
    """n primary states from the cell proposal Fs by the placement mode.
    Returns (r, u, E, cell index) with every state marginally distributed
    as the production law (cell with probability |Fs| / sum, uniform in
    region, energy bin and direction)."""
    a = np.abs(Fs).ravel()
    W = a.sum()
    nbin = Fs.shape[1]
    if mode == 'iid':
        expect = n * a / W
        nb = np.floor(expect + rng.random(a.size)).astype(np.int64)
        live = np.flatnonzero(nb > 0)
        cell = np.repeat(live, nb[live])
        m = len(cell)
        U = rng.random((m, 6))
        Uc = None
    elif mode == 'sys':
        cs = np.cumsum(n * a / W)
        pts = rng.random() + np.arange(n)
        cell = np.minimum(np.searchsorted(cs, pts, side='right'), a.size - 1)
        m = n
        U = rng.random((m, 6))
    else:
        # U [n, 7]: cell by inverse CDF of the first coordinate
        cdf = np.cumsum(a)
        cell = np.minimum(np.searchsorted(cdf, U[:, 0] * W, side='right'), a.size - 1)
        m = n
        U = U[:, 1:]
    reg, j = cell // nbin, cell % nbin
    lo, hi = lr.rep.lo[reg], lr.rep.hi[reg]
    r = lo + (hi - lo) * U[:, 0:3]
    ok = lr.rmc.field_locate(r) == reg
    todo = np.flatnonzero(~ok)
    # rejected box points: independent redraws (exact: the accepted point is
    # uniform in the region whatever the first point was)
    while todo.size:
        cand = lo[todo] + (hi[todo] - lo[todo]) * rng.random((todo.size, 3))
        k = lr.rmc.field_locate(cand) == reg[todo]
        r[todo[k]] = cand[k]
        todo = todo[~k]
    E = pedges[j] + U[:, 3] * (pedges[j + 1] - pedges[j])
    mu = 2 * U[:, 4] - 1
    ph = 2 * np.pi * U[:, 5]
    st = np.sqrt(np.maximum(0.0, 1 - mu ** 2))
    u = np.column_stack([st * np.cos(ph), st * np.sin(ph), mu])
    return r, u, E, cell, float(ok.mean())


def response(r, u, E, w, k, seed):
    """Y_j = sum_i w_i g_j(z_i): every state flown once with unit weight, its
    weight carried by the twin ratio of the path tally."""
    n = len(w)
    B = rmc.Bank(r=r, u=u, E=E, w=np.ones(n), tag=np.zeros(n, np.int32))
    rmc.set_twin(True, -1, -1, 0.0, np.asarray(w, float), np.zeros(n))
    try:
        o, st, aux = rmc.propagate_aux(B, n, k, seed=seed, children=False, region_tally=True)
    finally:
        rmc.set_twin(False)
    o.free()
    B.free()
    return aux['region_nf_ev'].copy()


def lab(lr, Fs, pedges, phi_cv, kw):
    V = lr.V
    nfuel = int(np.sum(np.asarray(lr.region_mat) == 0))
    fuel = np.flatnonzero(np.asarray(lr.region_mat) == 0)
    k = 1.32
    W = np.abs(Fs).sum()

    lines_f = {}

    def evaluate(r, u, E, cell, n, seed, rot=None, count=None, want_var=False):
        reg = cell // Fs.shape[1]
        j = cell % Fs.shape[1]
        dE = pedges[j + 1] - pedges[j]
        var = None
        if rot is not None or count is not None or want_var:
            var = rmc.set_line_options(len(E), count=count, rot=rot, want_var=want_var)
        try:
            rr = _orig(r, u, E, phi_cv, seed=seed, **kw)[:, 0]
        finally:
            rmc.set_line_options(-1)
        if want_var:
            evaluate.var = var
        # weight: defect over the expected state density n |Fs| / (W V dE 4 pi)
        w = rr * W * V[reg] * dE * 4.0 * np.pi / (n * np.abs(Fs.ravel()[cell]))
        return w

    res = {}
    modes = opt['modes'].split(',')
    M0 = int(kw['M'])
    line_tab = {}

    def lkey(cell, E):
        reg = cell // Fs.shape[1]
        mat = np.clip(np.asarray(lr.region_mat)[reg], 0, 1)
        eb = np.clip(np.floor(8.0 * (np.log10(np.maximum(E, 1e-5)) + 5.0)).astype(np.int64), 0, 99)
        return mat * 100 + eb

    def line_counts(cell, E):
        f = line_tab['f'][lkey(cell, E)]
        m = M0 * f / np.mean(f)
        return np.clip(np.round(m), int(opt.get('mmin', 4)), int(opt.get('mmax', 64))).astype(np.int32)

    if any(m_ in ('iidA', 'rqmcA') for m_ in modes):
        # pilot: per-cell sigma / |D| from 4 blocks of 2^14 states
        K = 200
        d2, v, c = np.zeros(K), np.zeros(K), np.zeros(K)
        for q in range(4):
            rng = np.random.default_rng([555, q])
            r, u, E, cell, okf = place(lr, Fs, 2 ** 14, pedges, rng, 'iid')
            w = evaluate(r, u, E, cell, 2 ** 14, 424242 + q, want_var=True)
            var = evaluate.var
            reg = cell // Fs.shape[1]
            j = cell % Fs.shape[1]
            D = w * (2 ** 14) * np.abs(Fs.ravel()[cell]) / (W * V[reg] * (pedges[j + 1] - pedges[j]) * 4 * np.pi)
            key = lkey(cell, E)
            d2 += np.bincount(key, weights=D ** 2 - var, minlength=K)
            v += np.bincount(key, weights=var * M0, minlength=K)
            c += np.bincount(key, minlength=K)
        sig = np.sqrt(np.maximum(v / np.maximum(c, 1), 0))
        dd = np.sqrt(np.maximum(d2 / np.maximum(c, 1), 1e-6 * sig ** 2 + 1e-300))
        f = np.where(c > 20, sig / dd, np.nan)
        f = np.where(np.isfinite(f), f, np.nanmedian(f))
        line_tab['f'] = f
        res['line_f'], res['line_c'] = f, c
        print('line pilot: sigma/|D| quartiles', np.nanpercentile(f[c > 20], [10, 25, 50, 75, 90]).round(3),
              'cells', int((c > 20).sum()), flush=True)
    if 'rate' in opt['tests']:
        R = int(opt['R'])
        for mexp in [int(x) for x in opt['mlist'].split(',')]:
            n = 2 ** mexp
            for mode in modes:
                Y1 = np.zeros((R, len(fuel)))
                Y2 = np.zeros((R, len(fuel)))
                acc = []
                tev = []
                t0 = time.time()
                for rep in range(R):
                    rng = np.random.default_rng([mexp, rep, hash(mode) % 1000])
                    U = qmc.Sobol(10, scramble=True, seed=rng).random(n) if mode.startswith('rqmc') else None
                    pm = 'rqmc' if mode.startswith('rqmc') else ('iid' if mode in ('iidA', 'iid32', 'iid8') or mode.startswith('iidmu') else mode)
                    rmc.set_mu_is(int(mode[5:]) if mode.startswith('iidmu') else 0)
                    r, u, E, cell, okf = place(lr, Fs, n, pedges, rng, pm, U[:, :7] if U is not None else None)
                    acc.append(okf)
                    nn = len(cell)
                    rot = U[:, 7:10] if mode == 'rqmcL' else None
                    cnt = line_counts(cell, E) if mode in ('iidA', 'rqmcA') else None
                    if mode in ('iid32', 'iid8'):
                        cnt = np.full(len(E), int(mode[3:]), np.int32)
                    t1 = time.time()
                    w1 = evaluate(r, u, E, cell, n, 1000003 * rep + 7 * mexp + 1, rot=rot, count=cnt)
                    tev.append(time.time() - t1)
                    # second evaluation: other line seeds (and, for rqmcL, the
                    # rotation shifted modulo 1, an independent uniform rotation)
                    rot2 = (rot + 0.5) % 1.0 if rot is not None else None
                    w2 = evaluate(r, u, E, cell, n, 1000003 * rep + 7 * mexp + 5, rot=rot2, count=cnt)
                    sd = 99991 * rep + mexp
                    Y1[rep] = response(r, u, E, w1, k, sd)[fuel]
                    Y2[rep] = response(r, u, E, w2, k, sd)[fuel]
                res[f'rate_{mode}_{mexp}_Y1'] = Y1
                res[f'rate_{mode}_{mexp}_Y2'] = Y2
                v = Y1.var(0, ddof=1).mean()
                vl = (0.5 * (Y1 - Y2)).var(0, ddof=1).mean() * 2.0 / 2.0
                rmc.set_mu_is(0)
                res[f'rate_{mode}_{mexp}_t'] = np.array(tev)
                print(f'rate n=2^{mexp} {mode:5s} var(Y) {v:.4e}  line part {0.5 * (Y1 - Y2).var(0, ddof=1).mean():.4e}'
                      f'  accept {np.mean(acc):.3f}  eval {np.mean(tev):.2f}s  {time.time() - t0:.0f}s', flush=True)
                np.savez(OUT, **res)
    if 'dump' in opt['tests']:
        # per-state data for an offline allocation analysis: defect estimate
        # with M lines and its line variance, density, and the first-flight
        # response of each state flown alone (unit weight)
        n = 2 ** int(opt.get('dump_m', 14))
        rng = np.random.default_rng([999, 1])
        r, u, E, cell, okf = place(lr, Fs, n, pedges, rng, 'iid')
        t1 = time.time()
        w = evaluate(r, u, E, cell, n, 31337, want_var=True)
        var = evaluate.var
        te = time.time() - t1
        reg = cell // Fs.shape[1]
        j = cell % Fs.shape[1]
        fac = W * V[reg] * (pedges[j + 1] - pedges[j]) * 4.0 * np.pi / (n * np.abs(Fs.ravel()[cell]))
        G = np.zeros((len(E), len(fuel)))
        for i in range(len(E)):
            B = rmc.Bank(r=r[i:i + 1], u=u[i:i + 1], E=E[i:i + 1], w=np.ones(1), tag=np.zeros(1, np.int32))
            o, st, aux = rmc.propagate_aux(B, 1, k, seed=900000 + i, children=False, region_tally=True)
            o.free()
            B.free()
            G[i] = aux['region_nf_ev'][fuel]
        np.savez(opt.get('dump_out', OUT.replace('.npz', '_dump.npz')), w=w, var=var, fac=fac, G=G, E=E,
                 reg=reg, mat=np.asarray(lr.region_mat)[reg], cell=cell, t_eval=te, n=n, M=int(kw['M']),
                 r=r, imp=(lr._imp_cells.ravel()[cell] if getattr(lr, '_imp_cells', None) is not None
                           and lr._imp_cells.size == Fs.size else np.ones(len(E))))
        print(f'dump: {len(E)} states, eval {te:.1f}s, response {time.time() - t1 - te:.1f}s', flush=True)
    if 'seq' in opt['tests']:
        R, N, n = int(opt['seq_R']), int(opt['seq_N']), 2 ** int(opt['seq_m'])
        for mode in opt['seq_modes'].split(','):
            Y = np.zeros((R, N, len(fuel)))
            t0 = time.time()
            for rep in range(R):
                rng = np.random.default_rng([77, rep, hash(mode) % 1000])
                eng = qmc.Sobol(7, scramble=True, seed=rng) if mode == 'rqmcs' else None
                for g in range(N):
                    if mode == 'rqmc':
                        U = qmc.Sobol(7, scramble=True, seed=rng).random(n)
                        pm = 'rqmc'
                    elif mode == 'rqmcs':
                        U = eng.random(n)
                        pm = 'rqmc'
                    else:
                        U, pm = None, mode
                    r, u, E, cell, okf = place(lr, Fs, n, pedges, rng, pm, U)
                    w = evaluate(r, u, E, cell, n, 7000003 * rep + 13 * g + 3)
                    Y[rep, g] = response(r, u, E, w, k, 5000011 * rep + g)[fuel]
                print(f'seq {mode} rep {rep} {time.time() - t0:.0f}s', flush=True)
            res[f'seq_{mode}'] = Y
            np.savez(OUT, **res)
            ref = Y.mean((0, 1))
            line = []
            for Nn in (1, 2, 4, 8, 16, 32, 64):
                if Nn > N:
                    break
                run = Y[:, :Nn].mean(1)
                line.append('%d:%.3e' % (Nn, run.var(0, ddof=1).mean()))
            print(f'seq {mode}: var of running mean ' + ' '.join(line), flush=True)
    res['fuel'] = fuel
    np.savez(OUT, **res)


def _wrap(x, u, E, phi_cv, M=16, J=64, a=(1.0, 1.0), b_s=1.0, rr_tau=2.0, rr_p=0.5,
          seed=1, slot=1, hybrid=False):
    if not hybrid:
        return _orig(x, u, E, phi_cv, M, J, a, b_s, rr_tau, rr_p, seed, slot, hybrid)
    _calls[0] += 1
    if _calls[0] < int(opt['at']):
        return _orig(x, u, E, phi_cv, M, J, a, b_s, rr_tau, rr_p, seed, slot, hybrid)
    fr = sys._getframe(1).f_locals
    lr, Fs, pedges = fr['self'], fr['Fs'], fr['pedges']
    kw = dict(M=M, J=J, a=a, b_s=b_s, rr_tau=rr_tau, rr_p=rr_p, slot=slot, hybrid=True)
    print('rqmc lab at hybrid call', _calls[0], 'cells', Fs.size, flush=True)
    lab(lr, Fs, pedges, phi_cv, kw)
    print('rqmc lab done', flush=True)
    os._exit(0)


rmc.backward_residual_s = _wrap
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(here))
sys.argv = [os.path.join(os.path.dirname(here), 'stage8.py')] + rest
import runpy  # noqa: E402
runpy.run_path(sys.argv[0], run_name='__main__')
