"""Analysis of the variational estimator runs (patch 0097).

    python gates/vr_analyze.py RUN.json [--analog DIR] [--C0 FILE.json] [--out OUT.json]

Per active generation n of a run with --vr-adjoint (diag['vr']):

  plain           y_n = R0_n + T_n,                    R = sum y / sum f
  variational     y_n + c_n,  c_n = A_n + E_n - M_n    (the add-back <u, r>, the bank's
                  expected children importance and its own importance: <s_dag, dQ> - T)
  martingale      y_n + m_n,  m_n = -[(M(C) - E) + dM(cancel) + dM(comb)], which has
                  conditional mean zero exactly (the scaling increment is left out)

with R0_n = a_n . C (the frozen field's first-flight capture, C from the precompute and
the in-run field tallies), T_n the bank's expected flight capture, f_n the production.
Variances are of the linearized ratio z_n = (y_n - R f_n) / mean f, asymptotic per
generation (batch means and Sokal), relative to R. The telescoping identity
A + E - M = (M_{n+1} - M_n) - (M(C) - E) - dM(cancel) - dM(scale) - dM(comb) is checked
generation by generation."""
import os
import argparse
import glob
import json
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from noise import tau_int  # noqa: E402


def asym(x, nbs=(10, 20)):
    x = np.asarray(x, float)
    n = len(x)
    out = {}
    for nb in nbs:
        m = (n // nb) * nb
        bm = x[:m].reshape(nb, -1).mean(1)
        k = m // nb
        out[f'bm{nb}'] = float(bm.var(ddof=1) * k)
        e = k * (bm - bm.mean()) ** 2
        out[f'se{nb}'] = float(e.std(ddof=1) * np.sqrt(nb) / (nb - 1))
    out['best'] = 0.5 * (out['bm10'] + out['bm20'])
    out['se'] = 0.5 * (out['se10'] + out['se20'])
    t = tau_int(x)
    t = t[0] if isinstance(t, tuple) else t
    out['tau'] = float(t)
    out['sokal'] = float(x.var(ddof=1) * 2 * t)
    out['per_gen'] = float(x.var(ddof=1))
    return out


def load(path):
    d = json.load(open(path))
    if isinstance(d, list):
        return d[0]
    for key in ('replicas', 'results'):
        if key in d:
            return d[key][0]
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run')
    ap.add_argument('--analog', default='/home/claude/vwork/g30/anacap')
    ap.add_argument('--C0', default=None, help='json with mean[4], se[4] of better R0 constants')
    ap.add_argument('--active', type=int, default=120)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    r = load(a.run)
    rows = [x for x in r['rows'] if x.get('vr') and x['vr'].get('pass')]
    rows = rows[-a.active:]
    N = len(rows)
    V = [x['vr'] for x in rows]
    P = [v['pass'] for v in V]
    f = np.array([v['f'] for v in V])
    A_ = np.array([v['a'] for v in V])
    # R0 constants: precompute plus the in-run field tallies (points-weighted)
    c0 = r['vr']['C0']
    fld = np.array([v['field'][:4] for v in V])
    n_pre = c0['batches'] * c0['points']
    n_run = 20000 * len(fld)
    C = (np.array(c0['mean']) * n_pre + fld.mean(0) * n_run) / (n_pre + n_run)
    # standard error of C: the precompute's batches and the in-run spread, combined
    se_run = fld.std(0, ddof=1) / np.sqrt(len(fld))
    se_pre = np.array(c0['se'])
    C_se = np.sqrt((se_pre * n_pre) ** 2 + (se_run * n_run) ** 2) / (n_pre + n_run)
    if a.C0:
        c_ = json.load(open(a.C0))
        C, C_se = np.array(c_['mean']), np.array(c_['se'])
    R0 = A_[:, 0] * C[0] + A_[:, 1] * C[1]
    T = np.array([p['T_c'] for p in P])
    Tp = np.array([p['T_p'] for p in P])
    PB = np.array([v.get('P_B') or 0.0 for v in V])
    inj = np.array([v['inj']['all'] for v in V])
    inj0 = np.array([v['inj']['p0'] for v in V])
    Eu = np.array([p['E_u'] for p in P])
    Eu0 = np.array([p['E_u0'] for p in P])
    Mb = np.array([p['M_bank'] for p in P])
    Mb0 = np.array([p['M_bank0'] for p in P])
    ch = np.array([v['children']['all'] for v in V])
    ca = np.array([v['cancelled']['all'] for v in V])
    sc = np.array([v['scaled']['all'] for v in V])
    co = np.array([v['combed']['all'] for v in V])
    bk = np.array([v['bank']['all'] for v in V])
    y = R0 + T
    Rp = y.sum() / f.sum()
    fm = f.mean()
    Rr = r['vr']['R']
    c = inj + Eu - Mb
    c0v = inj0 + Eu0 - Mb0
    mart = -((ch - Eu) + (ca - inj - ch) + (co - sc))
    # telescoping closure (per generation): inj + E - M = (co - bk) - (ch - E) - dcancel - dscale - dcomb
    rhs = (co - bk) - (ch - Eu) - (ca - inj - ch) - (sc - ca) - (co - sc)
    clos = float(np.abs(c - rhs).max())

    def zrel(yy):
        RR = yy.sum() / f.sum()
        return (yy - RR * f) / fm / RR, RR
    est = {}
    cases = [('plain', y), ('variational_p1', y + c), ('variational_p0', y + c0v), ('martingale_p1', y + mart)]
    if 'E_ut' in P[0]:
        ct = np.array([v['inj']['tr'] for v in V]) + np.array([p['E_ut'] for p in P]) - \
            np.array([p['M_bankt'] for p in P])
        cases.append(('variational_trace', y + ct))
    zs = {}
    for name, yy in cases:
        z, RR = zrel(yy)
        zs[name] = z
        s = asym(z)
        est[name] = dict(R=float(RR), var=s)
    # paired ratio to the plain estimator on the same sample path: batch-means variances
    # over the same batches, jackknife over batches (10 and 20 batches averaged)
    for name in zs:
        if name == 'plain':
            continue
        rs, ses = [], []
        for nb in (10, 20):
            m = (len(zs['plain']) // nb) * nb
            bp = zs['plain'][:m].reshape(nb, -1).mean(1)
            bv = zs[name][:m].reshape(nb, -1).mean(1)
            r_ = bv.var(ddof=1) / bp.var(ddof=1)
            jk = np.array([np.delete(bv, i).var(ddof=1) / np.delete(bp, i).var(ddof=1) for i in range(nb)])
            rs.append(r_)
            ses.append(float(np.sqrt((nb - 1) / nb * ((jk - jk.mean()) ** 2).sum())))
        est[name]['ratio_to_plain'] = float(np.mean(rs))
        est[name]['ratio_se'] = float(np.mean(ses))
    # decomposition by term (relative to R, per generation, linearized with the plain R)
    Zs = {'R0 (frozen field, amplitude only)': (R0 - Rp * (f - PB)) / fm / Rp,
          '<u,r> (add-back, injection)': inj / fm / Rp,
          '<s_dag,dQ> (bank, P1)': np.array([p['S_dag'] for p in P]) / fm / Rp,
          'production EV - collision': Rp * (Tp - PB) / fm / Rp,
          'bank plain T - R T_p': (T - Rp * Tp) / fm / Rp}
    terms = {k: asym(v) for k, v in Zs.items()}
    Xc = np.array([Zs[k] for k in list(Zs)[:4]])
    cov = np.cov(Xc)
    # increments' means in units of their standard errors (zero-mean checks)
    zm = {}
    for nm, x in (('injection u-sum A', inj), ('children noise M(C)-E', ch - Eu), ('cancel', ca - inj - ch),
                  ('scale', sc - ca), ('comb', co - sc), ('control c', c), ('martingale m', mart)):
        s_ = asym(x / fm / Rp)
        zm[nm] = dict(mean=float(np.mean(x / fm / Rp)), z=float(np.mean(x) / np.sqrt(max(s_['best'], 1e-300) / len(x))),
                      var=s_['best'])
    # per-particle second moments of the bank's terms
    w2 = {k: float(np.mean([p[k] for p in P])) for k in ('w2aZ2', 'w2s2', 'w2s02', 'w2st2', 'w2aZ2_fresh', 'w2s2_fresh',
                                                         'w2aZ2_aged', 'w2s2_aged', 'w2st2_fresh', 'w2st2_aged')
          if k in P[0]}
    if 'S_dagt' in P[0]:
        Zs['<s_dag,dQ> (bank, traced)'] = np.array([p['S_dagt'] for p in P]) / fm / Rp
        Zs['<u,r> traced'] = np.array([v['inj']['tr'] for v in V]) / fm / Rp
    Zs['<s_dag,dQ> (bank, P0)'] = np.array([p['S_dag0'] for p in P]) / fm / Rp
    Zs['<u,r> P0'] = inj0 / fm / Rp
    terms = {k: asym(v) for k, v in Zs.items()}
    tt = np.array([p.get('time_trace', 0.0) for p in P])
    W = np.array([x['W_abs'] for x in rows])
    t_gen = np.array([x['time'] for x in rows])
    t_pass = np.array([p['time'] for p in P])
    t_field = np.array([v['field'][4] for v in V])
    # analog
    an = sorted(glob.glob(a.analog + '/ref_*.json'))
    ana = None
    if an:
        RA = np.array([json.load(open(x))['R'] for x in an])
        TA = np.array([json.load(open(x))['time_active'] for x in an])
        ana = dict(n=len(RA), R=float(RA.mean()), R_se=float(RA.std(ddof=1) / np.sqrt(len(RA))),
                   relvar=float(RA.var(ddof=1) / RA.mean() ** 2), t_active=float(TA.mean()))
    out = dict(run=a.run, n_active=N, R_lo=Rr, C=C.tolist(), C_se=C_se.tolist(),
               R0_constant_relsd=float(np.sqrt((A_.mean(0)[0] * C_se[0]) ** 2 + (A_.mean(0)[1] * C_se[1]) ** 2) / fm / Rp),
               estimators=est, terms=terms, term_cov=cov.tolist(), term_names=list(Zs)[:4], zero_mean=zm,
               telescoping_max_abs=clos, w2=w2, W_abs=float(W.mean()), t_gen=float(t_gen.mean()),
               t_pass=float(t_pass.mean()), t_field=float(t_field.mean()), t_trace=float(tt.mean()), analog=ana)
    # FOM against analog: the variational needs the pass; the plain does not
    if ana:
        # costs: the plain estimator needs neither the pass nor the traces; the table
        # variants need the pass without the traces; the traced one needs the traces
        tp = out['t_gen'] - out['t_pass']
        for nm, e in est.items():
            if nm == 'plain':
                t_ = tp
            elif nm == 'variational_trace':
                t_ = out['t_gen']
            else:
                t_ = out['t_gen'] - out['t_trace']
            e['t'] = t_
            e['fom_correction_only'] = ana['relvar'] * ana['t_active'] / (e['var']['best'] * t_)
            tot = e['var']['best'] + out['R0_constant_relsd'] ** 2 * N
            e['fom_with_R0_constant'] = ana['relvar'] * ana['t_active'] / (tot * t_)
    js = json.dumps(out, indent=1)
    if a.out:
        open(a.out, 'w').write(js)
    print(js)


if __name__ == '__main__':
    main()
