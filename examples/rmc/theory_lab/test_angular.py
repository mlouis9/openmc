"""Validation of laboratory v2 (rmc_lab/angular.py): conservation, kinematics, fixed point,
forward-adjoint agreement and the adjoint kernel computed two ways.

    PYTHONPATH=. python3 test_angular.py      (about 40 s)
"""
import numpy as np

from rmc_lab.angular import AngularSlab, PRESETS2

L = AngularSlab(PRESETS2["g30slab"])
assert L.cp_err < 1e-12, L.cp_err                                   # first-collision probabilities sum to 1
for k in L.kernels:
    assert np.abs(k["Aang"].sum(2) - 1).max() < 1e-12              # direction redistribution conserves
    assert k["Tk"].sum(axis=(1, 2)).max() < 1 + 1e-12               # energy transfer loses only at the cutoff
kc = [k for k in L.kernels if k["name"] == "C12"][0]
w = kc["Tk"][1500].sum(1)
mix = np.einsum("k,kab->ab", w / w.sum(), kc["Aang"])
mubar = mix[-1] @ L.mu / L.mu[-1]
assert abs(mubar - 2 / (3 * 11.9)) < 2e-3, mubar                    # mean lab cosine of carbon
q, kinf = L.fission_source()
Q, C = L.forward(q)
fp = np.abs(Q - q - L.apply_B(Q)).sum() / Q.sum()
assert fp < 1e-12, fp
resp = L.responses()
H = np.array([resp[n] for n in resp])
g, Kg = L.adjoint(H)
for j, n in enumerate(resp):
    a, b = (q * g[j]).sum(), (C * H[j]).sum()
    assert abs(a - b) <= 1e-10 * abs(b), (n, a, b)
kk = L.kmap(g)
assert np.abs(kk - Kg).max() <= 1e-12 * np.abs(Kg).max()
assert np.abs(L.pmap(H + Kg) - g).max() <= 1e-12 * np.abs(g).max()
print(f"all checks pass: k_inf {kinf:.4f}, fixed point {fp:.1e}, carbon mean cosine {mubar:.4f}")
