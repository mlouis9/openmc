"""Lab, third pass: production-like proposal q = 0.5 norm(|Q0| m) + 0.5 norm(|r| m) (base on the field's
emission, adaptive half on the residual), m a coarse table floored at 0.02 of its mean, for
m = pin fission-shape importance (production), capture-per-production importance, a 50/50 multi-response
table, and none. Reports the sum of regional relative injection variances for regional capture per
production AND for the regional fission shape (the depletion set needs both)."""
import os
import sys, time, json
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))   # theory_lab
from rmc_lab.angular import AngularSlab, LowOrderAng, PRESETS2
t0 = time.time()
L = AngularSlab(PRESETS2['g30slab'])
q, kinf = L.fission_source(); Q, C = L.forward(q)
st = L.sig_t; nf = len(L.fuel)
iso = lambda a: np.repeat(a[:, :, None], L.Nm, axis=2)
Hc, Hf = [], []
for j in L.fuel:
    m = np.zeros(L.Nc, bool); m[j] = True
    Hc.append(iso(L.Sc['U238'] / st * m[:, None])); Hf.append(iso(L.nu_sig_f / st * m[:, None]))
H = np.array(Hc + Hf)
g, Kg = L.adjoint(H); M, _ = L.adjoint(H * H + 2 * H * Kg)
R = np.array([(q * g[i]).sum() for i in range(2 * nf)])
gc, gf, Rc, Rf = g[:nf], g[nf:], R[:nf], R[nf:]
P = Rf.sum(); gP = gf.sum(0)
gr = np.array([(gc[i] - Rc[i] / P * gP) / P for i in range(nf)]); Rr = Rc / P
S = Rf / Rf.sum()
d = np.array([(gf[i] - S[i] * gf.sum(0)) / Rf[i] for i in range(nf)])       # fission-shape score
m2_shape = (d ** 2).mean(0)
m2_capr = sum(gr[i] ** 2 / Rr[i] ** 2 for i in range(nf)) / nf
xe = L.x_edges; xm = 0.5 * (xe[1:] + xe[:-1])
redges = np.array([0, 0.10, 0.17, 0.2048, 0.30, 0.6, 1.2, 10])
cls = np.clip(np.searchsorted(redges, xm, side='right') - 1, 0, len(redges) - 2)
ebin = np.floor(np.log10(L.grid.E / 1e-5) * 4).astype(int)
V3 = (L.V[:, None, None] * L.grid.du[None, :, None] * np.ones((1, 1, L.Nm)))
def coarse(m2):
    out = np.zeros_like(m2)
    for c in np.unique(cls):
        for b in np.unique(ebin):
            sel = (cls == c)[:, None, None] & (ebin == b)[None, :, None] & np.ones((1, 1, L.Nm), bool)
            ww = V3[sel]
            out[sel] = (m2[sel] * ww).sum() / ww.sum()
    m = np.sqrt(out)
    return np.maximum(m, 0.02 * m.mean())
tabs = {'none': np.ones_like(m2_shape), 'pin fission shape (production)': coarse(m2_shape),
        'capture per production': coarse(m2_capr),
        'multi-response 50/50': coarse(0.5 * m2_shape / m2_shape.mean() + 0.5 * m2_capr / m2_capr.mean())}
out = {}
for fname, kw in {'prod-like': dict(weighting='P0', regions=np.concatenate([[0,0,0,1,1,2,2], 3 + np.arange(len(L.mod)) // 2]), lift='region'),
                  'iso-exact': dict(weighting='EQ', regions=None, lift='region')}.items():
    lo = LowOrderAng(L, Q, C, q, **kw); r = lo.residual(q); ar = np.abs(r); aQ = np.abs(lo.Q0)
    def J(qd, first, RR):
        qd = qd / qd.sum(); ok = qd > 0
        return np.array([((r[ok] ** 2 * first[i][ok] ** 2 / qd[ok]).sum() - (r * first[i]).sum() ** 2) / RR[i] ** 2 for i in range(nf)])
    res = {}
    for tn, m in tabs.items():
        qa = aQ * m; qb = ar * m
        qd = 0.5 * qa / qa.sum() + 0.5 * qb / qb.sum()
        vc = J(qd, gr, Rr)                  # regional capture per production
        vf = J(qd, d, np.ones(nf))          # regional fission shape (d already relative)
        res[tn] = dict(capture=vc.sum(), shape=vf.sum())
    ref = res['pin fission shape (production)']
    print(f'{fname}:')
    for tn, v in res.items():
        print(f'   {tn:32s} capture/prod {v["capture"]:.4e} (x{v["capture"]/ref["capture"]:.3f})   fission shape {v["shape"]:.4e} (x{v["shape"]/ref["shape"]:.3f})')
    out[fname] = res
json.dump(out, open('proposal_mismatch3.json', 'w'), indent=1)
print(f'({time.time()-t0:.0f} s)')
