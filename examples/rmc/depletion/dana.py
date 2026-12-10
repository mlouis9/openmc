"""Analysis of the depletion campaign: python dana.py LAT [--out FILE.json]

RMC twin runs ($LAT/rmc/t_*.json, or partial rows + snapshots) against the
analog replicas ($LAT/ana/{node,step}_*.json). For every quantity of
interest (QOI) and each of node, step and step - node:
  estimate, per-run variance (per-generation linearized ratio, integrated
  autocorrelation), between-seed spread, analog replica variance, the
  figure of merit of each and their ratio with a bootstrap interval, and the
  chi-square of RMC against analog.
"""
import glob
import json
import os
import sys

import h5py
import numpy as np
from scipy.linalg import expm

sys.path.insert(0, '/home/claude/vwork/r9')
from noise import tau_int  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
# The cloud machine's speed changes between sessions (restarts): every time is
# normalized to the sessions before the 9 December 19:44 restart by the ratio
# of the water analog replica's active time (the same job in every session)
import time as _time
_B = [_time.mktime(_time.strptime(x, '%Y-%m-%d %H:%M')) for x in
      ('2026-12-08 16:20', '2026-12-08 19:25', '2026-12-08 22:56', '2026-12-08 23:16', '2026-12-09 19:44',
       '2026-12-10 03:02', '2030-01-01 00:00')]


def session_of(t):
    for i in range(len(_B) - 1):
        if _B[i] <= t < _B[i + 1]:
            return i
    return len(_B) - 2


_SF = None


def speed_factor(t):
    """Speed of the session of time t relative to the first sessions (0-3): the
    ratio of the analog replicas' active times, averaged over the lattices that
    have replicas in both (every replica is the same job within a lattice)."""
    global _SF
    if _SF is None:
        S = {}
        for lat in ('water', 'fast', 'g126', 'gd'):
            for f in glob.glob(f'{HERE}/{lat}/ana/node_*.json') + glob.glob(f'{HERE}/{lat}/ana/step_*.json'):
                S.setdefault(lat, {}).setdefault(session_of(os.path.getmtime(f)), []).append(
                    json.load(open(f))['time_active'])
        _SF = {}
        sessions = sorted({k for v in S.values() for k in v})
        for s_ in sessions:
            r_ = []
            for lat, d in S.items():
                ref = sum((v for k, v in d.items() if k <= 3), [])
                if len(ref) >= 3 and len(d.get(s_, [])) >= 2:
                    r_.append(np.mean(ref) / np.mean(d[s_]))
            _SF[s_] = float(np.mean(r_)) if (r_ and s_ > 3) else 1.0
    return _SF.get(session_of(t), 1.0)


RNG = np.random.default_rng(12345)


# ------------------------------------------------------------------ loading
def load_rmc(path):
    """One twin run: per-generation numerators/denominators of both states."""
    base = path[:-5] if path.endswith('.json') else path
    if os.path.exists(base + '.json'):
        r = json.load(open(base + '.json'))['replicas'][0]
        q, qt, rows = r['ray_qoi'], r['twin']['ray_qoi'], r['rows']
        partial = False
        log = open(base + '.log').read() if os.path.exists(base + '.log') else ''
    else:
        rows = [json.loads(l) for l in open(base + '.rows.jsonl')]
        q = json.load(open(base + '.qoi.json'))
        qt = json.load(open(base + '.qoi.json.twin'))
        partial = True
        log = open(base + '.log').read() if os.path.exists(base + '.log') else ''
    out = dict(name=os.path.basename(base), partial=partial, rows=rows, log=log)
    mt = os.path.getmtime(base + '.json') if os.path.exists(base + '.json') else os.path.getmtime(base + '.rows.jsonl')
    out['speed'] = speed_factor(mt)
    for tag, qq in (('r', q), ('t', qt)):
        F = np.array(qq['F_gen'])
        Y = (np.array(qq['L_gen']) + np.array(qq['D_gen']) + np.array(qq['B_gen'])) * F[:, None]
        rs = qq['resp']
        X = (np.array(rs['L_gen']) + np.array(rs['D_gen']) + np.array(rs['B_gen'])) * F[:, None, None]
        out[tag] = dict(F=F, Y=Y, X=X, labels=rs['labels'],
                        parts={k: np.array(rs[k + '_gen']) * F[:, None, None] for k in 'LDB'},
                        Yparts={k: np.array(qq[k + '_gen']) * F[:, None] for k in 'LDB'})
    n = len(out['r']['F'])
    act = rows[-n:]
    # convergence transient: the first S active generations are treated as
    # inactive (DANA_SKIP, per lattice)
    S = int(os.environ.get('DANA_SKIP', '0'))
    if S > 0:
        for tag in ('r', 't'):
            o = out[tag]
            o['F'], o['Y'], o['X'] = o['F'][S:], o['Y'][S:], o['X'][S:]
            o['parts'] = {k: v[S:] for k, v in o['parts'].items()}
            o['Yparts'] = {k: v[S:] for k, v in o['Yparts'].items()}
        act = act[S:]
        n -= S
    out['bal_r'] = np.array([[x['f'], x['loss']] for x in act])
    out['bal_t'] = np.array([[x['twin']['f'], x['twin']['loss']] for x in act])
    out['time_gen'] = np.array([x['time'] for x in act]) * out['speed']
    out['rows_act'] = act
    out['n_inactive'] = len(rows) - n
    return out


def load_analog(d, state):
    R = []
    for f in sorted(glob.glob(f'{d}/{state}_*.json')):
        a = json.load(open(f))
        sf = speed_factor(os.path.getmtime(f))
        for k in ('time_active', 'time_total', 'time_inactive', 'wall'):
            if k in a:
                a[k] = a[k] * sf
        R.append(a)
    return R


def field_regions(lat):
    with h5py.File(f'{HERE}/{lat}/lat/cc/rmc_field.h5') as f:
        mat = f['regions/material_id'][()]
        mb = f['regions/mesh_bin'][()]
    idx = np.flatnonzero(mat == 1)
    return idx, mb[idx]


# ------------------------------------------------------------------ QOIs
def qoi_parts(Y, X, labels):
    """Numerators and the common denominator of every QOI per generation (or
    per replica): Y [n, R] nu-fission, X [n, R, NX] micro response rates.
    Returns dict name -> (num [n, m], den [n, m])."""
    n, R = Y.shape
    tot = Y.sum(1)                                     # fuel nu-fission
    out = {'pin_nf': (Y, np.repeat(tot[:, None], R, 1))}
    for j, lab in enumerate(labels):
        out['reg:' + lab] = (X[:, :, j], np.repeat(tot[:, None], R, 1))
    # pin-integrated one-group micro cross sections and rates per unit nu-fission
    jf = labels.index('flux')
    phi = X[:, :, jf].sum(1)
    for j, lab in enumerate(labels):
        if lab == 'flux':
            continue
        out['sig1g:' + lab] = (X[:, :, j].sum(1, keepdims=True), phi[:, None])
    return out


def ratio_stats(num, den):
    """Ratio-of-sums estimate over generations and its variance from the
    linearized per-generation series with the integrated autocorrelation
    (tau averaged over components)."""
    Q = num.sum(0) / den.sum(0)
    z = (num - Q * den) / den.mean(0)
    n = len(z)
    taus = np.array([max(1.0, tau_int(z[:, j])) for j in range(z.shape[1])]) if n >= 8 else np.ones(z.shape[1])
    tau = float(np.mean(taus))
    return Q, z, tau


def rel_rms(var, ref):
    ok = np.abs(ref) > 0
    return float(np.mean(var[ok] / ref[ok] ** 2))


# ------------------------------------------------------------------ depletion step
CHAIN = None


def chain():
    global CHAIN
    if CHAIN is None:
        sys.path.insert(0, HERE)
        import chain as ch
        CHAIN = ch
    return CHAIN


def burn_matrix(nucs, rates):
    """A [n, n] of the small chain: rates {(nuc, 'f'|'a'): per-atom rate 1/s}."""
    ch = chain()
    ix = {n: i for i, n in enumerate(nucs)}
    A = np.zeros((len(nucs), len(nucs)))
    for n in nucs:
        i = ix[n]
        ra = rates.get((n, 'a'), 0.0)
        rf = rates.get((n, 'f'), 0.0)
        A[i, i] -= ra
        tgt = ch.CAPTURE.get(n)
        if tgt in ix:
            A[ix[tgt], i] += ra - rf
        if n in ch.DECAY:
            hl, d = ch.DECAY[n]
            lam = np.log(2) / hl
            A[i, i] -= lam
            if d in ix:
                A[ix[d], i] += lam
        if n in ch.YIELDS and rf > 0:
            for p, y in ch.YIELDS[n].items():
                if p in ix:
                    A[ix[p], i] += y * rf
    return A


def eos(N0, nucs, X_r, X_t, labels, V, mHM, dt_days, P=40.0):
    """End-of-step densities, rates averaged over node and step (each
    normalized to the power density P W/gHM with its own composition)."""
    ch = chain()

    def rates(X, N):
        F = sum(N[n] * X[labels.index(f'{n}:f')] * ch.Q_F[n] for n in ch.Q_F if f'{n}:f' in labels and n in N)
        c = P * mHM / (F * 1.602176634e-19)
        out = {}
        for j, lab in enumerate(labels):
            if lab == 'flux':
                continue
            nuc, k = lab.split(':')
            out[(nuc, k)] = c * X[j] * 1e-24 / V
        return out

    N1 = dict(N0)
    for n_, v_ in STEP_COMP.items():
        N1[n_] = v_
    A0 = burn_matrix(nucs, rates(X_r, N0))
    A1 = burn_matrix(nucs, rates(X_t, N1))
    n0 = np.array([N0.get(n, 0.0) for n in nucs])
    return expm(0.5 * (A0 + A1) * dt_days * 86400.0) @ n0


STEP_COMP = {}


# ------------------------------------------------------------------ main
def analyze(lat, rmc_glob=None):
    D = f'{HERE}/{lat}'
    idx, mb = field_regions(lat)
    import re
    cands = [p[:-5] for p in glob.glob(f'{D}/rmc/t_*.json') if re.search(r't_\d+\.json$', p)]
    cands += [p[:-11] for p in glob.glob(f'{D}/rmc/t_*.rows.jsonl')]
    if os.environ.get('DANA_SEEDS'):
        want = set(os.environ['DANA_SEEDS'].split(','))
        cands = [c for c in cands if c.split('t_')[-1] in want]
    runs = [load_rmc(p) for p in sorted(set(cands))
        if os.path.exists(p + '.json') or (os.path.exists(p + '.qoi.json.twin') and os.path.exists(p + '.rows.jsonl'))]
    runs = [r for r in runs if len(r['r']['F']) >= 8]
    AN = {st: load_analog(f'{D}/ana', st) for st in ('node', 'step')}
    labels = runs[0]['r']['labels']
    node = json.load(open(f'{D}/node.json'))
    step = json.load(open(f'{D}/step.json'))
    STEP_COMP.clear()
    STEP_COMP.update(step)

    # analog per-replica arrays in the RMC layout
    def an_arrays(reps, comp):
        nucs = reps[0]['nuclides']
        Ys, Xs, ks, ts, tt = [], [], [], [], []
        for a in reps:
            nr = np.array(a['nuc_rates'])[mb]          # [R, nuc, (f, a)]
            tr = np.array(a['tot_rates'])[mb]          # [R, (nf, flux)]
            X = np.zeros((len(mb), len(labels)))
            for j, lab in enumerate(labels):
                if lab == 'flux':
                    X[:, j] = tr[:, 1]
                    continue
                nuc, k = lab.split(':')
                if nuc in nucs:
                    X[:, j] = nr[:, nucs.index(nuc), 0 if k == 'f' else 1] / comp[nuc]
            Ys.append(tr[:, 0])
            Xs.append(X)
            ks.append(a['k'])
            ts.append(a['time_active'])
            tt.append(a['time_total'])
        return np.array(Ys), np.array(Xs), np.array(ks), np.array(ts), np.array(tt)

    A = {}
    for st, comp in (('node', node), ('step', step)):
        if AN[st]:
            A[st] = an_arrays(AN[st], comp)
    nA = min(len(A.get('node', [[]])[0]), len(A.get('step', [[]])[0])) if len(A) == 2 else 0

    # QOI per analog replica (ratio within each replica)
    def an_q(Y, X):
        parts = qoi_parts(Y, X, labels)
        return {k: v[0] / v[1] for k, v in parts.items()}

    res = dict(lat=lat, labels=labels, n_seeds=len(runs), n_analog=nA, seeds=[r['name'] for r in runs],
               n_active=[len(r['r']['F']) for r in runs], partial=[r['partial'] for r in runs])
    qA = {st: an_q(A[st][0], A[st][1]) for st in A}
    for st in A:
        qA[st]['k'] = A[st][2][:, None]
    # analog k, times
    if nA:
        res['analog'] = dict(k_node=float(A['node'][2].mean()), k_node_sd=float(A['node'][2].std(ddof=1)),
                             k_step=float(A['step'][2].mean()), k_step_sd=float(A['step'][2].std(ddof=1)),
                             t_active=float(np.mean(np.r_[A['node'][3], A['step'][3]])),
                             t_total=float(np.mean(np.r_[A['node'][4], A['step'][4]])))

    # RMC per seed
    per = []
    for r in runs:
        d = {}
        pr = qoi_parts(r['r']['Y'], r['r']['X'], labels)
        pt = qoi_parts(r['t']['Y'], r['t']['X'], labels)
        for key in pr:
            Qr, zr, tr = ratio_stats(*pr[key])
            Qt, zt, tt_ = ratio_stats(*pt[key])
            zd = zt - zr
            n = len(zr)
            td = float(np.mean([max(1.0, tau_int(zd[:, j])) for j in range(zd.shape[1])])) if n >= 8 else 1.0
            d[key] = dict(Qr=Qr, Qt=Qt, vr=zr.var(0, ddof=1) * tr / n, vt=zt.var(0, ddof=1) * tt_ / n,
                          vd=zd.var(0, ddof=1) * td / n, tau=(tr, tt_, td),
                          sr=zr.var(0, ddof=1), st=zt.var(0, ddof=1), sd=zd.var(0, ddof=1), n=n)
        # k from the balance
        for tag in ('r', 't'):
            b = r['bal_' + tag]
            k = b[:, 0].sum() / b[:, 1].sum()
            z = (b[:, 0] - k * b[:, 1]) / b[:, 1].mean()
            d['k_' + tag] = (k, z)
        zr, zt = d['k_r'][1], d['k_t'][1]
        n = len(zr)
        kd = dict(Qr=np.array([d['k_r'][0]]), Qt=np.array([d['k_t'][0]]))
        for nm, z in (('vr', zr), ('vt', zt), ('vd', zt - zr)):
            kd[nm] = np.array([z.var(ddof=1) * max(1.0, tau_int(z)) / n])
        kd['tau'] = (max(1.0, tau_int(zr)), max(1.0, tau_int(zt)), max(1.0, tau_int(zt - zr)))
        # the fixed constants' own error (common to every run on the field)
        try:
            cr_ = json.load(open(f'{D}/lat/cr.json'))
            ct_ = json.load(open(f'{D}/lat/ct.json'))
            act = r['rows_act']
            c_i = {}
            for tag, cc, kk, a_key in (('r', cr_, d['k_r'][0], None), ('t', ct_, d['k_t'][0], 'twin')):
                rr = [x[a_key] if a_key else x for x in act]
                abar = np.array([np.mean([x['a_s'] for x in rr]), np.mean([x['a_f'] for x in rr])])
                lbar = np.mean([x['loss'] for x in rr])
                Xs, Ls = np.array(cc['X_s']), np.array(cc['L_s'])
                c_i[tag] = (Xs @ abar - kk * (Ls @ abar)) / lbar
            ns_ = len(c_i['r'])
            kd['vc'] = (float(c_i['r'].var(ddof=1) / ns_), float(c_i['t'].var(ddof=1) / ns_),
                        float((c_i['t'] - c_i['r']).var(ddof=1) / ns_))
        except Exception as ex_:  # noqa: BLE001
            kd['vc'] = (0.0, 0.0, 0.0)
        d['k'] = kd
        d['T'] = float(r['time_gen'].sum())
        d['t_gen'] = float(r['time_gen'].mean())
        per.append(d)

    # summary per QOI class
    keys = [k for k in per[0] if k not in ('T', 't_gen', 'k_r', 'k_t')]
    T_R = np.array([p['T'] for p in per])
    res['rmc_T_active'] = T_R.tolist()
    res['rmc_t_gen'] = [p['t_gen'] for p in per]
    out = {}
    for key in keys:
        Qr = np.array([p[key]['Qr'] for p in per])          # [s, m]
        Qt = np.array([p[key]['Qt'] for p in per])
        ref = Qr.mean(0)
        e = {}
        QQ = dict(r=Qr, t=Qt, d=Qt - Qr)
        for nm, Q in QQ.items():
            V = np.array([p[key]['v' + nm] for p in per])   # within-run variance per seed [s, m]
            if key == 'k':
                V = V + np.array([[p['k']['vc']['rtd'.index(nm)]] for p in per])
            e2_seed = np.array([rel_rms(V[s], ref) for s in range(len(per))])
            # FOM per seed (relative rms over components, normalized by the node value)
            fom = 1.0 / (e2_seed * T_R)
            spread = rel_rms(Q.var(0, ddof=1), ref) if len(per) > 1 else np.nan
            e[nm] = dict(est=Q.mean(0).tolist() if Q.shape[1] <= 64 else None,
                         e2_within=float(e2_seed.mean()), e2_between=float(spread),
                         spread_over_within=float(spread / e2_seed.mean()) if len(per) > 1 else None,
                         fom=fom.tolist(), T=float(T_R.mean()))
        # analog
        if nA and key in qA.get('node', {}):
            aN, aS = qA['node'][key], qA['step'][key]
            TA = res['analog']['t_active']
            vN, vS = aN.var(0, ddof=1), aS.var(0, ddof=1)
            for nm, v, cost, mean in (('r', vN, TA, aN.mean(0)), ('t', vS, TA, aS.mean(0)),
                                      ('d', vN + vS, 2 * TA, aS.mean(0) - aN.mean(0))):
                e2a = rel_rms(v, ref)
                foma = 1.0 / (e2a * cost)
                e[nm]['analog_e2'] = e2a
                e[nm]['analog_fom'] = foma
                e[nm]['analog_cost'] = cost
                e[nm]['ratio'] = float(np.mean(e[nm]['fom']) / foma)
                if len(per) > 1:
                    e[nm]['ratio_between'] = float(1.0 / (e[nm]['e2_between'] * T_R.mean()) / foma)
                # the reported ratio: for quantities with many components (regional
                # rates) the larger of the per-generation and between-seed variance
                # (the latter sees the run-level noise of the accumulated low-order
                # flux; pooled over regions it is well determined from 3 seeds), for
                # scalars the per-generation variance (2 degrees of freedom between)
                multi = QQ[nm].shape[1] > 1 and len(per) >= 3
                e2b = max(e[nm]['e2_within'], e[nm]['e2_between']) if multi else e[nm]['e2_within']
                e[nm]['e2_best'] = e2b
                e[nm]['ratio_best'] = float(1.0 / (e2b * T_R.mean()) / foma)
                # bootstrap over seeds and replicas
                bs = []
                for _ in range(2000):
                    si = RNG.integers(0, len(per), len(per))
                    ai = RNG.integers(0, nA, nA)
                    if nm == 'd':
                        va = aN[ai].var(0, ddof=1) + aS[RNG.integers(0, nA, nA)].var(0, ddof=1)
                    else:
                        va = (aN if nm == 'r' else aS)[ai].var(0, ddof=1)
                    fr = np.mean(np.array(e[nm]['fom'])[si])
                    e2b = rel_rms(va, ref)
                    if e2b > 0:
                        bs.append(fr * e2b * cost)
                e[nm]['ratio_ci'] = [float(np.percentile(bs, 16)), float(np.percentile(bs, 84))]
                e[nm]['ratio_best_ci'] = [x * e[nm]['e2_within'] / e[nm]['e2_best'] for x in e[nm]['ratio_ci']]
                # chi-square of RMC (seed mean, within-run variance / s) against analog mean
                Qm = QQ[nm].mean(0)
                Vm = np.array([p[key]['v' + nm] for p in per]).mean(0) / len(per)
                dz = (Qm - mean) / np.sqrt(Vm + v / nA)
                e[nm]['chi2_dof'] = float(np.mean(dz ** 2))
                e[nm]['z_mean'] = float(np.mean(dz))
                if QQ[nm].shape[1] <= 64:
                    e[nm]['analog_est'] = mean.tolist()
        out[key] = e
    res['qoi'] = out

    # depletion step: end-of-step densities per seed (RMC) and per replica pair (analog)
    try:
        dep_nucs = [n for n in chain().NUCS if n in node]
        V = np.pi * 0.4096 ** 2 * 2.0
        mHM = sum(node.get(n, 0.0) for n in ('U234', 'U235', 'U236', 'U238', 'Np239', 'Pu239', 'Pu240', 'Pu241')) \
            * 1e24 * V * 238.0 / 6.02214076e23
        dt = 2.0 * 1e3 / 40.0 if lat != 'gd' else 1.0 * 1e3 / 40.0
        NE_R, NE_A = [], []
        for r in runs:
            Xr = r['r']['X'].sum(0).sum(0)
            Xt = r['t']['X'].sum(0).sum(0)
            NE_R.append(eos(node, dep_nucs, Xr, Xt, labels, V, mHM, dt))
        for i in range(nA):
            NE_A.append(eos(node, dep_nucs, A['node'][1][i].sum(0), A['step'][1][i].sum(0), labels, V, mHM, dt))
        NE_R, NE_A = np.array(NE_R), np.array(NE_A)
        # within-run variance of N_EOS by the delta method over generations (jackknife in blocks)
        vR = []
        for r in runs:
            n = len(r['r']['F'])
            nb = 8
            blocks = np.array_split(np.arange(n), nb)
            jk = []
            for b in blocks:
                keep = np.setdiff1d(np.arange(n), b)
                jk.append(eos(node, dep_nucs, r['r']['X'][keep].sum(0).sum(0), r['t']['X'][keep].sum(0).sum(0),
                              labels, V, mHM, dt))
            jk = np.array(jk)
            vR.append((nb - 1) / nb * ((jk - jk.mean(0)) ** 2).sum(0))
        vR = np.array(vR)
        TA = res['analog']['t_active'] if nA else np.nan
        dd = {}
        for j, n_ in enumerate(dep_nucs):
            m = NE_R[:, j].mean()
            fr = 1.0 / ((vR[:, j] / m ** 2) * T_R)
            va = NE_A[:, j].var(ddof=1) / m ** 2 if nA else np.nan
            fa = 1.0 / (va * 2 * TA) if nA else np.nan
            dd[n_] = dict(N0=node.get(n_, 0.0), rmc=float(m), rmc_rel_within=float(np.sqrt(vR[:, j].mean()) / m),
                          rmc_rel_between=float(NE_R[:, j].std(ddof=1) / m) if len(runs) > 1 else None,
                          analog=float(NE_A[:, j].mean()) if nA else None,
                          analog_rel=float(np.sqrt(va)) if nA else None,
                          fom_ratio=float(np.mean(fr) / fa) if nA else None)
        res['eos'] = dd
    except Exception as ex:  # noqa: BLE001
        res['eos_error'] = repr(ex)
    return res, runs, A, (idx, mb)


if __name__ == '__main__':
    lat = sys.argv[1]
    res, *_ = analyze(lat)
    out = sys.argv[sys.argv.index('--out') + 1] if '--out' in sys.argv else f'{HERE}/{lat}/dana.json'
    json.dump(res, open(out, 'w'), indent=1, default=float)
    for key in ('k', 'pin_nf', 'reg:U235:f', 'reg:Pu239:f', 'reg:U238:a', 'reg:Xe135:a', 'sig1g:U235:f',
                'sig1g:U238:a', 'sig1g:Xe135:a', 'reg:Gd155:a', 'reg:Gd157:a'):
        if key not in res['qoi']:
            continue
        e = res['qoi'][key]
        print(f'{key:16s}', ' | '.join(
            f"{nm}: rmc {np.sqrt(e[nm]['e2_within']) * 100:.3f}% (btw {np.sqrt(e[nm]['e2_between']) * 100 if e[nm]['e2_between'] == e[nm]['e2_between'] else 0:.3f}%)"
            + (f" an {np.sqrt(e[nm]['analog_e2']) * 100:.3f}% ratio {e[nm]['ratio']:.2f} [{e[nm]['ratio_ci'][0]:.2f},{e[nm]['ratio_ci'][1]:.2f}] chi2 {e[nm]['chi2_dof']:.2f}"
               if 'ratio' in e[nm] else '') for nm in 'rtd'))
    if 'eos' in res:
        for n_, v in res['eos'].items():
            print(f"  EOS {n_:6s} {v['N0']:.4e} -> {v['rmc']:.4e} rmc {100 * v['rmc_rel_within']:.4f}% an {v['analog']:.4e} {100 * v['analog_rel']:.4f}% fom {v['fom_ratio']}")


# ------------------------------------------------------------------ costs
import re as _re


def costs(run):
    """Per-run cost items: setup (from the log) and per-generation components
    (rows), and the C++ profile line if present."""
    log = run['log']
    c = {}
    m = _re.search(r'cone correction: .* built in ([0-9.]+) s', log)
    c['cone_table'] = float(m.group(1)) if m else 0.0
    m = _re.search(r'shape importance table built in ([0-9.]+) s', log)
    c['shape_importance'] = float(m.group(1)) if m else 0.0
    cf = [float(x) for x in _re.findall(r'const-fixed: wrote .* \(([0-9.]+) s\)', log)]
    c['const_node'] = cf[0] if len(cf) > 0 else 0.0
    c['const_twin'] = cf[1] if len(cf) > 1 else 0.0
    m = _re.search(r'responses: \d+ \(([0-9.]+) s', log)
    c['resp_tables'] = float(m.group(1)) if m else 0.0
    rows = run['rows']
    act = run['rows_act']
    c['n_inactive'] = run['n_inactive']
    c['n_active'] = len(act)
    sp = run.get('speed', 1.0)
    for k_ in ('cone_table', 'shape_importance', 'const_node', 'const_twin', 'resp_tables'):
        c[k_] *= sp
    c['t_inactive'] = float(sum(x['time'] for x in rows[:run['n_inactive']])) * sp
    c['t_active'] = float(sum(x['time'] for x in act)) * sp
    g = lambda k: float(np.mean([x.get(k, 0.0) for x in act])) * sp
    c['gen_total'] = g('time')
    c['gen_residual_node'] = g('time_residual')
    c['gen_residual_twin'] = float(np.mean([x['twin']['time_residual'] for x in act])) * sp
    c['gen_flights'] = g('time_flights')
    c['gen_cancel'] = g('time_cancel')
    m = _re.search(r'^PROF (.*)$', log, _re.M)
    if m:
        c['prof'] = {k: float(v.split('s/')[0]) * sp for k, v in _re.findall(r'(\w+) ([0-9.]+s/\d+)', m.group(1))}
    m = _re.search(r'^X2T (.*)$', log, _re.M)
    if m:
        c['x2t'] = {k: float(v) for k, v in _re.findall(r'(\w+) ([0-9.]+)', m.group(1))}
    return c
