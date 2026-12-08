"""Correlated (common-random-number) differences between two compositions.

RMC: pairs of stage8 runs with the same seed base and different RMC_ENRICH.
Analog: pairs of gates/analog_crn.py runs with the same seed.

For the eigenvalue and the normalized pin shape it reports the error of the
difference t - r estimated from the per-generation difference series (CRN), against
the error the same difference would have from two independent runs of the same
length, sqrt(err_r^2 + err_t^2), with each error = sd * sqrt(tau / n). The variance
ratio of the two is the CRN gain at equal cost. With times it also gives the
efficiency of the difference, 1 / (err^2 * cost of the pair), RMC against analog.

Usage:
  python crn_pair.py rmc R1.json T1.json [R2.json T2.json ...]
  python crn_pair.py analog DIR E_R E_T
  python crn_pair.py twin RUN1.json [RUN2.json ...]   (RMC_TWIN runs: r and t in one population)
"""
import glob
import json
import sys

import numpy as np


def tau_int(X):
    X = np.atleast_2d(X.T).T if X.ndim == 1 else X
    X = X - X.mean(0)
    n = X.shape[0]
    v = (X ** 2).mean(0)
    v = np.where(v > 0, v, 1.0)
    t = 1.0
    for lag in range(1, n // 3):
        r = np.mean((X[:-lag] * X[lag:]).mean(0) / v)
        if r <= 0:
            break
        t += 2 * r
    return t


def err(X):
    """Error of the mean of each column: sd sqrt(tau / n), tau common to the columns."""
    X = X if X.ndim == 2 else X[:, None]
    n = X.shape[0]
    return X.std(0, ddof=1) * np.sqrt(max(tau_int(X), 1.0) / n), tau_int(X)


def shape(Y):
    return Y / Y.sum(1, keepdims=True)


def compare(kr, kt, Yr, Yt, label):
    """kr, kt: per-generation k; Yr, Yt: per-generation regional rates (n x J)."""
    n = min(len(kr), len(kt))
    kr, kt, Yr, Yt = kr[:n], kt[:n], Yr[:n], Yt[:n]
    dk = kt - kr
    e_d, t_d = err(dk)
    e_r, t_r = err(kr)
    e_t, t_t = err(kt)
    e_ind = np.sqrt(e_r ** 2 + e_t ** 2)
    rho = np.corrcoef(kr, kt)[0, 1]
    Sr, St = shape(Yr), shape(Yt)
    m = Sr.mean(0)
    dS = (St - Sr) / m
    pe_d, pt_d = err(dS)
    pe_r, _ = err(Sr / m)
    pe_t, _ = err(St / m)
    pe_ind = np.sqrt(pe_r ** 2 + pe_t ** 2)
    out = dict(label=label, n=n, dk_pcm=1e5 * float(dk.mean()), dk_err_crn=1e5 * float(e_d[0]),
               dk_err_ind=1e5 * float(e_ind[0]), k_gain=float((e_ind[0] / e_d[0]) ** 2),
               rho_k=float(rho), tau_dk=float(t_d), tau_k=(float(t_r), float(t_t)),
               sd_k_gen=1e5 * float(kr.std(ddof=1)), sd_dk_gen=1e5 * float(dk.std(ddof=1)),
               dS_rms_pct=100 * float(np.sqrt(np.mean(dS.mean(0) ** 2))),
               pin_err_crn=100 * float(np.sqrt(np.mean(pe_d ** 2))),
               pin_err_ind=100 * float(np.sqrt(np.mean(pe_ind ** 2))),
               pin_gain=float(np.mean(pe_ind ** 2) / np.mean(pe_d ** 2)), tau_dS=float(pt_d),
               dS=dS.mean(0).tolist(), dS_err=pe_d.tolist())
    return out


def rmc_series(path):
    r = json.load(open(path))['replicas'][0]
    q = r['ray_qoi']
    na = q['n_active']
    rows = r['rows'][-na:]
    k = np.array([x['k_balance'] for x in rows])
    Y = np.array(q['L_gen']) + np.array(q['D_gen']) + np.array(q['B_gen'])
    t = float(np.mean([x['time'] for x in rows]))
    ng = len(r['rows'])
    kf = r.get('const_balance', {}).get('k_final')
    return k, Y, t, ng, kf


def twin_series(path):
    """The r and t series of one twin run (two weights per particle)."""
    r = json.load(open(path))['replicas'][0]
    q, qt = r['ray_qoi'], r['twin']['ray_qoi']
    na = q['n_active']
    rows = r['rows'][-na:]
    kr = np.array([x['k_balance'] for x in rows])
    kt = np.array([x['twin']['k_balance'] for x in rows])
    Yr = np.array(q['L_gen']) + np.array(q['D_gen']) + np.array(q['B_gen'])
    Yt = np.array(qt['L_gen']) + np.array(qt['D_gen']) + np.array(qt['B_gen'])
    t = float(np.mean([x['time'] for x in rows]))
    kfr = r.get('const_balance', {}).get('k_final')
    return kr, kt, Yr, Yt, t, len(r['rows']), kfr, r['twin']['k_final']


def main():
    mode = sys.argv[1]
    res = []
    if mode == 'rmc':
        p = sys.argv[2:]
        for a, b in zip(p[0::2], p[1::2]):
            kr, Yr, tr, ngr, kfr = rmc_series(a)
            kt, Yt, tt, ngt, kft = rmc_series(b)
            o = compare(kr, kt, Yr, Yt, a.split('/')[-1] + ' vs ' + b.split('/')[-1])
            o.update(t_gen=(tr, tt), gens=(ngr, ngt), cost_pair=tr * ngr + tt * ngt,
                     dk_final_pcm=None if kfr is None or kft is None else 1e5 * (kft - kfr))
            res.append(o)
    elif mode == 'twin':
        for a in sys.argv[2:]:
            kr, kt, Yr, Yt, t, ng, kfr, kft = twin_series(a)
            o = compare(kr, kt, Yr, Yt, a.split('/')[-1] + ' (twin)')
            o.update(t_gen=t, gens=ng, cost_pair=t * ng, dk_final_pcm=1e5 * (kft - kfr))
            res.append(o)
    else:
        d, er, et = sys.argv[2:5]
        for fr in sorted(glob.glob(f'{d}/ana_e{er}_s*.json')):
            s = fr.split('_s')[-1][:-5]
            ft = f'{d}/ana_e{et}_s{s}.json'
            A, B = json.load(open(fr)), json.load(open(ft))
            o = compare(np.array(A['k_gen']), np.array(B['k_gen']), np.array(A['pins']),
                        np.array(B['pins']), f'analog seed {s}')
            o.update(t_batch=(A['time_active'] / len(A['k_gen']), B['time_active'] / len(B['k_gen'])),
                     cost_pair=A['time_total'] + B['time_total'])
            res.append(o)
    for o in res:
        print(json.dumps({k: v for k, v in o.items() if k not in ('dS', 'dS_err')}))
    json.dump(res, open(f'crn_{mode}.json', 'w'))


if __name__ == '__main__':
    main()
