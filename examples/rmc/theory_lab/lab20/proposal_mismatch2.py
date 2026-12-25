"""Lab, second pass: production-like (coarse, defensive) proposals for the add-back states."""
import os
import sys, time, json
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))   # theory_lab
from rmc_lab.angular import AngularSlab, LowOrderAng, PRESETS2

t0 = time.time()
L = AngularSlab(PRESETS2['g30slab'])
q, kinf = L.fission_source()
Q, C = L.forward(q)
st = L.sig_t; nf = len(L.fuel)
iso = lambda a: np.repeat(a[:, :, None], L.Nm, axis=2)
Hc, Hf = [], []
for j in L.fuel:
    m = np.zeros(L.Nc, bool); m[j] = True
    Hc.append(iso(L.Sc['U238'] / st * m[:, None])); Hf.append(iso(L.nu_sig_f / st * m[:, None]))
H = np.array(Hc + Hf)
g, Kg = L.adjoint(H)
M, _ = L.adjoint(H * H + 2 * H * Kg)
R = np.array([(q * g[i]).sum() for i in range(2 * nf)])
gc, gf, Mc, Rc, Rf = g[:nf], g[nf:], M[:nf], R[:nf], R[nf:]
P = Rf.sum(); gP = gf.sum(0)
gr = np.array([(gc[i] - Rc[i] / P * gP) / P for i in range(nf)]); Rr = Rc / P
S = Rf / Rf.sum()
d = np.array([(gf[i] - S[i] * gf.sum(0)) / Rf[i] for i in range(nf)])
m2_shape = (d ** 2).mean(0)
m2_cap = sum(gc[i] ** 2 / Rc[i] ** 2 for i in range(nf)) / nf
m2_capr = sum(gr[i] ** 2 / Rr[i] ** 2 for i in range(nf)) / nf
# production-like coarse table: radial classes (slab: fuel inner/outer/rim, moderator near/mid/far) x 4 bins per decade
xe = L.x_edges; xm = 0.5 * (xe[1:] + xe[:-1])
redges = np.array([0, 0.10, 0.17, 0.2048, 0.30, 0.6, 1.2, 10])
cls = np.clip(np.searchsorted(redges, xm, side='right') - 1, 0, len(redges) - 2)
ebin = np.floor(np.log10(L.grid.E / 1e-5) * 4).astype(int)
def coarse(m2, w):
    """cell average of m2 weighted by w (uniform in position and direction within the cell)"""
    out = np.zeros_like(m2)
    for c in np.unique(cls):
        for b in np.unique(ebin):
            sel = (cls == c)[:, None, None] & (ebin == b)[None, :, None] & np.ones((1, 1, L.Nm), bool)
            ww = w[sel]
            if ww.sum() > 0:
                out[sel] = (m2[sel] * ww).sum() / ww.sum()
    return out
V3 = (L.V[:, None, None] * L.grid.du[None, :, None] * np.ones((1, 1, L.Nm)))
lo = LowOrderAng(L, Q, C, q, weighting='P0', regions=np.concatenate([[0,0,0,1,1,2,2], 3 + np.arange(len(L.mod)) // 2]), lift='region')
r = lo.residual(q); ar = np.abs(r)
tab_shape = coarse(m2_shape, V3); tab_cap = coarse(m2_cap, V3); tab_capr = coarse(m2_capr, V3)
def J(qd, sec, first, RR):
    qd = qd / qd.sum(); ok = qd > 0
    return np.array([((r[ok] ** 2 * sec[i][ok] / qd[ok]).sum() - (r * first[i]).sum() ** 2) / RR[i] ** 2 for i in range(nf)])
flat = ar / ar.sum()
def mix(a, lam):
    a = a / a.sum(); return lam * a + (1 - lam) * flat
props = {
  'flat |r|': flat,
  'shape exact, pure': ar * np.sqrt(m2_shape),
  'shape coarse table, pure': ar * np.sqrt(tab_shape),
  'shape coarse table, 50% defensive': mix(ar * np.sqrt(tab_shape), 0.5),
  'shape coarse table, 70% defensive (30% flat)': mix(ar * np.sqrt(tab_shape), 0.7),
  'capture coarse table, pure': ar * np.sqrt(tab_cap),
  'capture coarse table, 70% (30% flat)': mix(ar * np.sqrt(tab_cap), 0.7),
  'capture-per-production coarse table, pure': ar * np.sqrt(tab_capr),
  'capture-per-production coarse, 70% (30% flat)': mix(ar * np.sqrt(tab_capr), 0.7),
  'capture exact (sum of regions), pure': ar * np.sqrt(m2_cap),
}
res = {}
for kind, (sec, first, RR) in {'capture, injection': ([gc[i] ** 2 for i in range(nf)], gc, Rc),
                               'capture, injection+transport': (list(Mc), gc, Rc),
                               'capture per production, injection': ([gr[i] ** 2 for i in range(nf)], gr, Rr)}.items():
    rows = {pn: J(qd, sec, first, RR) for pn, qd in props.items()}
    ref = rows['shape coarse table, 50% defensive'].sum()
    print(kind)
    for pn, v in rows.items():
        print(f'   {pn:50s} sum {v.sum():.4e}  / shape-50%-defensive {v.sum()/ref:.3f}   median region {np.median(v/rows["shape coarse table, 50% defensive"]):.3f}')
    res[kind] = {pn: v.tolist() for pn, v in rows.items()}
json.dump(res, open('proposal_mismatch2.json', 'w'), indent=1)
print(f'done ({time.time()-t0:.0f} s)')
