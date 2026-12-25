"""Lab: what the field levers are worth AFTER the add-back importance is matched to capture.
Production-like proposal q = 0.5 norm(|Q0| m) + 0.5 norm(|r| m) with the coarse capture-per-production table m.
Fields: prod-like (P0 merged), + region P1, with the thermal (< 0.625 eV) moderator emission exact
(a thermal stored-basis/POD field), with the epithermal (4 eV - 5.53 keV) moderator emission exact, both."""
import os
import sys, time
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
g, Kg = L.adjoint(H)
R = np.array([(q * g[i]).sum() for i in range(2 * nf)])
gc, gf, Rc, Rf = g[:nf], g[nf:], R[:nf], R[nf:]
P = Rf.sum(); gP = gf.sum(0)
gr = np.array([(gc[i] - Rc[i] / P * gP) / P for i in range(nf)]); Rr = Rc / P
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
            out[sel] = (m2[sel] * V3[sel]).sum() / V3[sel].sum()
    mm = np.sqrt(out); return np.maximum(mm, 0.02 * mm.mean())
mcap = coarse(m2_capr)
Nm = L.Nm
Pl = np.polynomial.legendre.legvander(L.mu, Nm - 1); Qb, _ = np.linalg.qr(Pl)
if Qb[:, 0].sum() < 0: Qb = -Qb
proj = lambda A, Lm: (A @ Qb[:, :Lm + 1]) @ Qb[:, :Lm + 1].T
pairs = np.concatenate([[0, 0, 0, 1, 1, 2, 2], 3 + np.arange(len(L.mod)) // 2])
prod = LowOrderAng(L, Q, C, q, weighting='P0', regions=pairs, lift='region')
hi = proj(Q, 1) - proj(Q, 0); P1r = np.zeros_like(hi)
for Rr_ in np.unique(pairs):
    cells = np.nonzero(pairs == Rr_)[0]; tot = hi[cells].sum(0); V = L.V[cells]
    P1r[cells] = tot[None] * (V / V.sum())[:, None, None]
E = L.grid.E
th = (E < 0.625); ep = (E >= 4.0) & (E < 5530.0)
mod = np.zeros(L.Nc, bool); mod[L.mod] = True
def with_exact(Q0, emask, cmask, full=False):
    out = Q0.copy(); sel = cmask[:, None] & emask[None, :]
    src = Q if full else proj(Q, 0)
    out[sel] = src[sel]; return out
def evaluate(name, Q0, mtab):
    r = q + L.apply_B(Q0) - Q0; ar = np.abs(r); aQ = np.abs(Q0)
    qa = aQ * mtab; qb = ar * mtab; qd = 0.5 * qa / qa.sum() + 0.5 * qb / qb.sum()
    v = np.array([((r ** 2 * gr[i] ** 2 / qd).sum() - (r * gr[i]).sum() ** 2) / Rr[i] ** 2 for i in range(nf)])
    return v.sum(), ar.sum()
base = prod.Q0 + P1r
rows = [('prod-like + P1 (production analogue)', base),
        ('  + thermal moderator isotropic exact', with_exact(base, th, mod)),
        ('  + thermal moderator exact incl. angle', with_exact(base, th, mod, True)),
        ('  + epithermal moderator isotropic exact', with_exact(base, ep, mod)),
        ('  + epithermal moderator exact incl. angle', with_exact(base, ep, mod, True)),
        ('  + both, exact incl. angle', with_exact(with_exact(base, th, mod, True), ep, mod, True)),
        ('  + all moderator isotropic exact', with_exact(base, np.ones_like(th), mod)),
        ('  + fuel isotropic exact', with_exact(base, np.ones_like(th), ~mod))]
mshape_coarse = None
ref = None
print('capture-per-production regional injection variance (sum over 7 fuel regions), capture table proposal:')
for name, Q0 in rows:
    v, nr = evaluate(name, Q0, mcap)
    if ref is None: ref = v
    print(f'  {name:46s} {v:.4e}  (x{v/ref:.3f})  |r|_1 {nr:.3f}')
print(f'({time.time()-t0:.0f} s)')
