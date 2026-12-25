"""Lab: how much does the add-back proposal's importance matter for regional capture?
Production draws add-back states from q ~ |r| * m_shape, where m_shape is the pin
FISSION-shape importance (shape_importance.py). The ledger response is regional U-238
capture. Compare, on the exact angular slab (theory_lab lab v2), the injection variance
of the sum of regional relative variances for several proposals."""
import os
import sys, time, json
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))   # theory_lab
from rmc_lab.angular import AngularSlab, LowOrderAng, PRESETS2

t0 = time.time()
L = AngularSlab(PRESETS2['g30slab'])
q, kinf = L.fission_source()
Q, C = L.forward(q)
st = L.sig_t
nf = len(L.fuel)
iso = lambda a: np.repeat(a[:, :, None], L.Nm, axis=2)
Hc, Hf = [], []
for j in L.fuel:
    m = np.zeros(L.Nc, bool); m[j] = True
    Hc.append(iso(L.Sc['U238'] / st * m[:, None]))
    Hf.append(iso(L.nu_sig_f / st * m[:, None]))
H = np.array(Hc + Hf)                       # 2*nf responses
g, Kg = L.adjoint(H)
M, _ = L.adjoint(H * H + 2 * H * Kg)
R = np.array([(q * g[i]).sum() for i in range(2 * nf)])
print(f'built ({time.time()-t0:.0f} s); regional capture R', np.round(R[:nf] / R[:nf].sum(), 4))
gc, gf = g[:nf], g[nf:]
Mc = M[:nf]
Rc, Rf = R[:nf], R[nf:]
# capture per production, per region (ratio): (h_c,i - R_c,i/P h_P)/P with P total production
P = Rf.sum(); gP = gf.sum(0); MP = None
gr = np.array([(gc[i] - Rc[i] / P * gP) / P for i in range(nf)])
Rr = Rc / P
# pin fission-shape importance as built by shape_importance.py (one life = fixed-source adjoint here)
Y = Rf; S = Y / Y.sum()
d = np.array([(gf[i] - S[i] * gf.sum(0)) / Y[i] for i in range(nf)])
m_shape = np.sqrt((d ** 2).mean(0))
out = {}
for fname, kw in {'prod-like': dict(weighting='P0', regions=np.concatenate([[0,0,0,1,1,2,2], 3 + np.arange(len(L.mod)) // 2]), lift='region'),
                  'iso-exact': dict(weighting='EQ', regions=None, lift='region')}.items():
    lo = LowOrderAng(L, Q, C, q, **kw)
    r = lo.residual(q)
    ar = np.abs(r)
    W = ar.sum()
    def J(qd, imp2, RR):
        qd = qd / qd.sum()
        ok = qd > 0
        v = []
        for i in range(nf):
            dR = (r * (gc[i] if imp2 is None else imp2[1][i])).sum()
            s2 = (r[ok] ** 2 * imp2[0][i][ok] / qd[ok]).sum() - dR ** 2
            v.append(s2 / RR[i] ** 2)
        return np.array(v)
    res = {}
    for kind, (sec, first, RR) in {'capture, injection (g^2)': ([gc[i] ** 2 for i in range(nf)], gc, Rc),
                                   'capture, injection+transport (M)': (list(Mc), gc, Rc),
                                   'capture per production, injection': ([gr[i] ** 2 for i in range(nf)], gr, Rr)}.items():
        imp2 = (sec, first)
        props = {'|r| (flat)': ar,
                 '|r| m_shape (production: fission-shape importance)': ar * m_shape,
                 '|r| sqrt(sum g_i^2/R_i^2) (capture regional, first moment)': ar * np.sqrt(sum(first[i] ** 2 / RR[i] ** 2 for i in range(nf))),
                 '|r| sqrt(sum sec_i/R_i^2) (optimal for the sum)': ar * np.sqrt(sum(sec[i] / RR[i] ** 2 for i in range(nf)))}
        row = {}
        for pn, qd in props.items():
            v = J(qd, imp2, RR)
            row[pn] = dict(sum=float(v.sum()), per_region=v.tolist())
        # per-region floor (each region with its own optimal proposal)
        fl = [((ar * np.sqrt(sec[i])).sum() ** 2 - (r * first[i]).sum() ** 2) / RR[i] ** 2 for i in range(nf)]
        row['per-region optimum (not simultaneously attainable)'] = dict(sum=float(np.sum(fl)), per_region=fl)
        res[kind] = row
        base = row['|r| m_shape (production: fission-shape importance)']['sum']
        print(f'{fname:9s} {kind}:')
        for pn, v in row.items():
            print(f'    {pn:62s} sum {v["sum"]:.4e}  vs production {v["sum"]/base:.3f}')
    out[fname] = res
json.dump(out, open('proposal_mismatch.json', 'w'), indent=1)
print(f'done ({time.time()-t0:.0f} s)')
