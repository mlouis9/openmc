"""Analysis of the patch-0098/0099 variational runs (with --lane: the traced lane trial importance): U-238 capture per unit production, RESOLVE
tandem adjoint, R_0 from the rays' active-averaged L + D.

    python gates/vr2_analyze.py RUN.json [--analog DIR] [--out OUT.json]

Per active generation n (rows with diag['vr'] and the ray QOI's per-generation series):

  plain (production)   y_n = L_n + D_n + B_n          B the bank's expected-value path tally
  plain (pass)         y_n = L_n + D_n + T_n          T the bank's expected flight capture
  variational          y_n + c_n,  c_n = A_n + E_n - M_n
                       A = sum_inj w u (<u, r>), E = sum_bank w E[u(children)],
                       M = sum_bank w u(z), so that T + E - M = <s_dag, dQ> + R T_p

with L the low part at the final accumulated ray flux and D the rays' CE-minus-low
difference of generation n, all over f_n. Variances are of the linearized ratio
z_n = (y_n - R f_n) / mean f, asymptotic per generation (batch means), relative to R.
The terms are R_0 = L + D, <u, r> and <s_dag, dQ> = S_dag (the pass's GPT-source sum),
against the plain bank term T - R T_p."""
import argparse
import glob
import json
import sys

import numpy as np

sys.path.insert(0, '/home/claude/ommc/examples/rmc/gates')
from vr_analyze import asym, load  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run')
    ap.add_argument('--analog', default='/home/claude/vwork/g30/anau238')
    ap.add_argument('--out', default=None)
    ap.add_argument('--lane', action='store_true', help='patch 0099: u_t on lines (tr, E_t, M_t)')
    ap.add_argument('--r0', default='mg', choices=['mg', 'lane'], help='R_0 from the MG lifts or the RESOLVE lanes')
    ap.add_argument('--snap', action='store_true', help='RUN is a stem: RUN.rows.jsonl and RUN.qoi.json')
    a = ap.parse_args()
    if a.snap:
        rows_ = [json.loads(x) for x in open(a.run + '.rows.jsonl')]
        r = dict(rows=rows_, ray_qoi=json.load(open(a.run + '.qoi.json')), vr=dict(R=0.3545901728130852))
    else:
        r = load(a.run)
    q = r['ray_qoi']
    N = q['n_active']
    if a.r0 == 'lane':
        q = dict(q, L_gen=q['Ll_gen'], D_gen=q['Dl_gen'])
    rows = [x for x in r['rows'] if x.get('vr') and x['vr'].get('pass')][-N:]
    V = [x['vr'] for x in rows]
    P = [v['pass'] for v in V]
    f = np.array([v['f'] for v in V])
    F = np.array(q['F_gen'])
    if not np.allclose(F, f, rtol=1e-10):
        raise SystemExit('ray QOI and vr rows are not aligned')
    L = np.array(q['L_gen']).sum(1) * f
    D = np.array(q['D_gen']).sum(1) * f
    B = np.array(q['B_gen']).sum(1) * f
    T = np.array([p['T_c'] for p in P])
    Tp = np.array([p['T_p'] for p in P])
    if a.lane:
        inj = np.array([v['inj']['tr'] for v in V])
        Eu = np.array([p['E_t'] for p in P])
        Mb = np.array([p['M_t'] for p in P])
        Sd = np.array([p['S_t'] for p in P])
    else:
        inj = np.array([v['inj']['all'] for v in V])
        Eu = np.array([p['E_u'] for p in P])
        Mb = np.array([p['M_bank'] for p in P])
        Sd = np.array([p['S_dag'] for p in P])
    fm = f.mean()
    y_prod = L + D + B
    y_pass = L + D + T
    c = inj + Eu - Mb
    Rp = y_prod.sum() / f.sum()

    def zrel(yy):
        RR = yy.sum() / f.sum()
        return (yy - RR * f) / fm / RR, RR
    est, zs = {}, {}
    for name, yy in (('plain', y_prod), ('plain_pass', y_pass), ('variational', y_pass + c)):
        z, RR = zrel(yy)
        zs[name] = z
        est[name] = dict(R=float(RR), var=asym(z))
    for name in ('plain_pass', 'variational'):
        rs, ses = [], []
        for nb in (10, 20):
            m = (len(zs['plain']) // nb) * nb
            bp = zs['plain'][:m].reshape(nb, -1).mean(1)
            bv = zs[name][:m].reshape(nb, -1).mean(1)
            rs.append(bv.var(ddof=1) / bp.var(ddof=1))
            jk = np.array([np.delete(bv, i).var(ddof=1) / np.delete(bp, i).var(ddof=1) for i in range(nb)])
            ses.append(float(np.sqrt((nb - 1) / nb * ((jk - jk.mean()) ** 2).sum())))
        est[name]['ratio_to_plain'] = float(np.mean(rs))
        est[name]['ratio_se'] = float(np.mean(ses))
    # terms, relative to R per generation
    Zs = {'L (low, final ray flux)': (L - Rp * f) / fm / Rp,
          'D (rays CE minus low)': D / fm / Rp,
          'bank B (production EV tally)': B / fm / Rp,
          'bank T - R T_p (plain, pass)': (T - Rp * Tp) / fm / Rp,
          '<u,r> (injection)': inj / fm / Rp,
          '<s_dag,dQ> (bank pass)': Sd / fm / Rp,
          'control c = <u,r> + E - M': c / fm / Rp}
    terms = {k: asym(v) for k, v in Zs.items()}
    w2 = {k: float(np.mean([p[k] for p in P])) for k in
          ('w2aZ2', 'w2s2', 'w2aZ2_fresh', 'w2s2_fresh', 'w2aZ2_aged', 'w2s2_aged', 'w2st2_sub',
           'w2aZ2_sub', 'w2st2_sub_fresh', 'w2aZ2_sub_fresh', 'w2st2_sub_aged', 'w2aZ2_sub_aged') if k in P[0]}
    if a.lane:
        Zs['flat control (0098) for comparison'] = np.array([v['inj']['all'] + p['E_u'] - p['M_bank']
                                                             for v, p in zip(V, P)]) / fm / Rp
        Zs['flat <s_dag,dQ> (0098)'] = np.array([p['S_dag'] for p in P]) / fm / Rp
        Zs['traced children deviation'] = np.array([p['E_dev'] for p in P]) / fm / Rp
        terms.update({k: asym(Zs[k]) for k in ('flat control (0098) for comparison', 'flat <s_dag,dQ> (0098)',
                                               'traced children deviation')})
        zf, _ = zrel(y_pass + np.array([v['inj']['all'] + p['E_u'] - p['M_bank'] for v, p in zip(V, P)]))
        zs['variational_flat'] = zf
        est['variational_flat'] = dict(R=float((y_pass + np.array([v['inj']['all'] + p['E_u'] - p['M_bank']
                                                                   for v, p in zip(V, P)])).sum() / f.sum()),
                                       var=asym(zf))
    zm = {}
    for nm, x in (('control c', c), ('<u,r>', inj)):
        s_ = asym(x / fm / Rp)
        zm[nm] = dict(mean=float(np.mean(x / fm / Rp)),
                      z=float(np.mean(x) / fm / Rp / np.sqrt(max(s_['best'], 1e-300) / len(x))))
    W = np.array([x['W_abs'] for x in rows])
    t_gen = np.array([x['time'] for x in rows])
    t_pass = np.array([p['time'] for p in P])
    al = q.get('alloc') or []
    out = dict(run=a.run, n_active=N, R_lo=r.get('vr', {}).get('R'), r0=a.r0, estimators=est, terms=terms, w2=w2, zero_mean=zm,
               W_abs=float(W.mean()), t_gen=float(t_gen.mean()), t_pass=float(t_pass.mean()),
               K_mean=float(np.mean(q['K_hist'])), K_last=int(q['K_hist'][-1]),
               alloc_last=al[-1] if al else None,
               share_D_var=float(np.mean([x['var_share_D'] for x in al[-20:]])) if al else None,
               share_D_cost=float(np.mean([x['cost_share_D'] for x in al[-20:]])) if al else None,
               means=dict(L=float(L.sum() / f.sum()), D=float(D.sum() / f.sum()), B=float(B.sum() / f.sum()),
                          T=float(T.sum() / f.sum())))
    an = sorted(glob.glob(a.analog + '/ref_*.json'))
    if an:
        RA = np.array([json.load(open(x))['R'] for x in an])
        TA = np.array([json.load(open(x))['time_active'] for x in an])
        ana = dict(n=len(RA), R=float(RA.mean()), R_se=float(RA.std(ddof=1) / np.sqrt(len(RA))),
                   relvar=float(RA.var(ddof=1) / RA.mean() ** 2), t_active=float(TA.mean()))
        out['analog'] = ana
        for nm, e in est.items():
            t_ = out['t_gen'] - (out['t_pass'] if nm == 'plain' else 0.0)
            e['t'] = t_
            e['fom_vs_analog'] = ana['relvar'] * ana['t_active'] / (e['var']['best'] * t_)
            e['dev_vs_analog_sigma'] = float((e['R'] - ana['R']) / np.sqrt(
                ana['R_se'] ** 2 + e['var']['best'] / N * e['R'] ** 2))
    js = json.dumps(out, indent=1)
    if a.out:
        open(a.out, 'w').write(js)
    print(js)


if __name__ == '__main__':
    main()
