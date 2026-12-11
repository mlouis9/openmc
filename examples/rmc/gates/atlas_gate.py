"""Gate A table of the response atlas (patch 0101): per response, the martingale budget of
the production estimator predicted from the laboratory, inj (structural injection, stratified
over the add-back's placement cells), flights (one-flight conditional variance of the bank,
sum w_b^2 Var_1), comb (systematic comb in random order, Bernoulli remainders; and the
stratified proxy in the run's own order as a high value), D (the ray difference term, measured
where the response has a ray low part), against the measured variance and the analog.

    python gates/atlas_gate.py ATLAS_DIR MEASURED.json OUT.json"""
import glob
import json
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit('/', 1)[0])
import atlas as at
import atlas_report as ar

A, measf, outf = sys.argv[1:4]
meas = json.load(open(measf))
tab = dict(np.load(f'{A}/tables.npz'))
st = np.load(f'{A}/states2.npz', allow_pickle=True)
names = [str(x) for x in st['names']]
fl = at.predict_flights([f'{A}/flights2.npz'])
cb = np.load(f'{A}/comb3.npz', allow_pickle=True)
dr = np.load(f'{A}/directions2.npz', allow_pickle=True)
an, tA_run, nrep = ar.analog(tab, glob.glob(f'{A}/analog/rep*.npz'))


def inj_terms(ix):
    out = []
    for g in st['gens']:
        X, idx, w, org = st[f'g{g}_X'], st[f'g{g}_idx'], st[f'g{g}_w'], st[f'g{g}_org']
        W = np.abs(w).sum()
        n = len(idx)
        sg = np.sign(w[idx])
        Xm = X.mean(0)[:, ix]
        gg = (X[0] * X[1])[:, ix]
        mm = (X ** 2).mean(0)[:, ix]
        aw = np.abs(w[idx])[:, None]
        iid = W * (aw * gg).mean(0)
        cell = at.strata(st, g, org)
        ck = cell[idx]
        corr = 0.0
        for c in np.unique(ck):
            kk = ck == c
            y = sg[kk, None] * Xm[kk]
            corr = corr + (W / n) ** 2 * (y.sum(0) ** 2 - (y ** 2).sum(0)) / (cell == c).sum()
        out.append([iid.mean(), (iid - corr).mean(), (W * (aw * mm).mean(0)).mean(),
                    (W * np.sqrt(np.maximum(mm, 0)).mean(0)).mean()])
    o = np.array(out)
    return o.mean(0), o.std(0, ddof=1) / np.sqrt(len(o))


def dir_keep(ix):
    K = int(dr['K'])
    gb, e2 = [], []
    for g in dr['gens']:
        X, idx, w = dr[f'g{g}_X'][..., ix], dr[f'g{g}_idx'], dr[f'g{g}_w']
        aw = np.abs(w[idx])[:, None]
        gb.append((aw * X[0, :, :K].mean(1) * X[1, :, :K].mean(1)).mean(0).mean())
        e2.append((aw * (X[0, :, :K] * X[1, :, :K]).mean(1)).mean(0).mean())
    return float(np.mean(gb) / np.mean(e2))


def analog_v(key):
    if key in meas['runs'] and 'v_A' in meas['runs'][key]:
        return meas['runs'][key]['v_A'], meas['runs'][key]['t_A'], 'reference'
    x = np.array([a[key] for a in an])
    return float(x.var(ddof=1) / x.mean() ** 2), meas['t_A'], f'{nrep} atlas replicas'


rows = []
keys = ['shape'] + [n for n in names if not n.startswith('shape_')]
for key in keys:
    ix = [i for i, n in enumerate(names) if n.startswith('shape_')] if key == 'shape' else [names.index(key)]
    (iid, strat, Sw2m, Swrm), (iid_se, strat_se, _, _) = inj_terms(ix)
    flights = float(np.mean(fl['var1'][ix]))
    comb_b = float(np.mean([cb[f'g{g}_bernoulli'][ix].mean() for g in cb['gens']]))
    comb_o = float(np.mean([cb[f'g{g}_strat_order'][ix].mean() for g in cb['gens']]))
    m = meas['runs'].get(key, {})
    D = m.get('D')
    bank = max(strat, 0.0) + flights + comb_b
    bank_hi = iid + flights + comb_o
    vA, tA, src = analog_v(key)
    tg = m.get('t_gen', meas['t_gen_default'])
    r = dict(response=key, inj_iid=float(iid), inj_strat=float(strat), inj_strat_se=float(strat_se),
             flights=flights, comb=comb_b, comb_order_proxy=comb_o, D=D, var_bank=bank, var_bank_hi=bank_hi,
             s_inj=float(Sw2m / iid) if iid > 0 else None, dir_keep=dir_keep(ix), v_A=vA, t_A=tA, v_A_source=src,
             t_gen=tg, fom_bank_ceiling=vA * tA / (bank * tg))
    if D is not None:
        r['var_pred'] = bank + D
        r['var_pred_hi'] = bank_hi + D
        r['fom_pred'] = vA * tA / ((bank + D) * tg)
    if 'var' in m:
        r.update(var_meas=m['var'], var_meas_lo=m['var_lo'], var_meas_hi=m['var_hi'],
                 ratio=r['var_pred'] / m['var'], ratio_hi=r['var_pred_hi'] / m['var'],
                 fom_meas=vA * tA / (m['var'] * tg))
    rows.append(r)
json.dump(dict(rows=rows, analog_replicas=nrep), open(outf, 'w'), indent=1)
print(f'{"response":16s} {"inj":>8s} {"flights":>8s} {"comb":>8s} {"D":>8s} {"pred":>8s} {"meas":>8s} {"p/m":>5s} '
      f'{"v_A":>8s} {"FOMceil":>7s} {"dirkeep":>7s}')
for r in rows:
    print(f'{r["response"]:16s} {r["inj_strat"]:8.2e} {r["flights"]:8.2e} {r["comb"]:8.2e} '
          f'{(r["D"] or 0):8.2e} {r.get("var_pred", r["var_bank"]):8.2e} {r.get("var_meas", float("nan")):8.2e} '
          f'{r.get("ratio", float("nan")):5.2f} {r["v_A"]:8.2e} {r["fom_bank_ceiling"]:7.3f} {r["dir_keep"]:7.2f}')
