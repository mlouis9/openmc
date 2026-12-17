"""Where variance is produced, on the g30 slab (laboratory v2): energy profiles of the analog
variance source Q * Gamma and of the residual's injection and transport second moments, for
capture per neutron produced. Writes _cache/variance_profiles.npz for the book's figures.

    PYTHONPATH=. python3 variance_profiles.py
"""
import numpy as np

from rmc_lab.angular import AngularSlab, LowOrderAng, PRESETS2

L = AngularSlab(PRESETS2["g30slab"])
q, kinf = L.fission_source()
Q, C = L.forward(q)
resp = L.responses()
RC = float((C * resp["U238 capture, fuel"]).sum())
RP = float((C * resp["nu-fission (production)"]).sum())
H = ((resp["U238 capture, fuel"] - RC / RP * resp["nu-fission (production)"]) / RP)[None]
g, Kg = L.adjoint(H)
M, _ = L.adjoint(H * H + 2 * H * Kg)
Gam = np.maximum(L.pmap(H * H + 2 * H * Kg + L.kmap(g * g)) - g * g, 0.0)[0]
g, M = g[0], M[0]
nf = len(L.fuel)
pairs = np.concatenate([[0, 0, 0, 1, 1, 2, 2], 3 + np.arange(len(L.mod)) // 2])
lo = LowOrderAng(L, Q, C, q, weighting="P0", regions=pairs, lift="region")
r = lo.residual(q)
nr = np.abs(r).sum()
Qabs, _ = L.forward(np.abs(r))
out = dict(E=L.grid.E, du=L.grid.du, x_edges=L.x_edges, nf=nf, k=kinf,
           analog_src=(Q * Gam).sum(-1), analog_inj=(q * (M - g * g)).sum(-1),
           res_inj=nr * (np.abs(r) * g * g).sum(-1), res_tr=nr * (Qabs * Gam).sum(-1),
           Q=Q.sum(-1), absr=np.abs(r).sum(-1), g_iso=g.mean(-1),
           sig_t=L.sig_t, vA=float((q * M).sum()), R=RC / RP, norm_r=nr)
np.savez_compressed("_cache/variance_profiles.npz", **out)
print("k", kinf, "analog <q,M>", out["vA"], "sum Q*Gam", out["analog_src"].sum(), "|r|_1", nr)
