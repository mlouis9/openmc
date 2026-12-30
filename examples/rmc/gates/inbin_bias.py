"""Bias of adding the control's emission back flat in energy inside each field bin.

The injected residual subtracts the collision K phi~ of the control with its exact energy shape (the backward lines) and
adds it back from a table that is flat inside each energy bin (T3 + T4, data_term.py). The two differ by a source that has
no net weight in any bin and that no estimator sees. This gate evaluates its first-flight response in U-238 capture and
fission for the graphite pin's fresh fuel: narrow-resonance flux in the fuel, 1/E in the moderator, elastic scattering
isotropic in the centre of mass, rational escape. The error falls with the square of the sub-bin width.

    python3 gates/inbin_bias.py XS_NEUTRON_DIR FIELD_DIR [SUB_BINS ...]
"""
import os
import sys

import h5py
import numpy as np

XD, FD, NS = sys.argv[1], sys.argv[2], [int(v) for v in sys.argv[3:]] or [1, 2, 4, 8]
DENS = {'U235': 7.281410195595094e-4, 'U238': 2.246308438167699e-2, 'O16': 4.638455131735888e-2}
DENS_C, RF = 0.08523471094462945, 0.4096
RESP = {'U-238 capture': (102, 0.3511), 'U-238 fission': (18, 0.0143)}         # reaction, rate per neutron produced


def xs(nuc, mt):
    with h5py.File(os.path.join(XD, nuc + '.h5')) as f:
        g = f[nuc]
        e, r = g['energy/294K'][()], g[f'reactions/reaction_{mt:03d}/294K/xs']
        y = np.zeros(e.size)
        y[int(r.attrs.get('threshold_idx', 0)):] = r[()]
        return e, y, float(g.attrs['atomic_weight_ratio'])


on = lambda d, E: np.interp(E, d[0], d[1])
with h5py.File(os.path.join(FD, 'rmc_lifts.h5')) as f:
    fe, ge, h = f['fine_edges'][()], f['group_edges'][()], f['h_s'][()]
with h5py.File(os.path.join(FD, 'rmc_field.h5')) as f:
    mid = f['regions/material_id'][()]
    Q = f['regions/Q_s'][()].reshape(mid.size, -1)
with h5py.File(os.path.join(FD, 'rmc_volumes.h5')) as f:
    V = f['V_A'][()]
h = h.reshape(mid.size, -1)
gof = np.clip(np.searchsorted(ge, np.sqrt(np.maximum(fe[:-1], 1e-6) * fe[1:]), side='right') - 1, 0, ge.size - 2)
fuel = mid == (1 if (mid == 1).sum() < (mid == 2).sum() else 2)
content = {m: (h * Q[:, gof] * V[:, None])[s].sum(0) for m, s in (('fuel', fuel), ('moderator', ~fuel))}
data = {n: {mt: xs(n, mt) for mt in ((2, 102, 18) if n[0] == 'U' else (2,))} for n in DENS}
c_el = xs('C0', 2)
sub = lambda ns: np.append((fe[:-1, None] + np.diff(fe)[:, None] * np.arange(ns) / ns).ravel(), fe[-1])
out = {}
for g in range(ge.size - 1):
    lo, hi = max(ge[g], 1.0001e-5), ge[g + 1] * (1 - 1e-12)
    G = np.unique(np.concatenate([sub(max(16, max(NS)))] + [d[mt][0] for d in data.values() for mt in d] + [c_el[0]]))
    G = G[(G >= lo) & (G <= min(hi / 0.70, 1.99e7))]
    n = np.maximum(np.ceil(np.diff(np.log(G)) / 2e-4).astype(int), 1)
    i = np.repeat(np.arange(n.size), n)
    G = np.append(G[i] * (G[i + 1] / G[i]) ** ((np.arange(i.size) - np.repeat(np.cumsum(n) - n, n)) / n[i]), G[-1])
    m, dE = np.sqrt(G[:-1] * G[1:]), np.diff(G)
    S = {k: N * on(data[k][2], m) for k, N in DENS.items()}
    St = sum(S.values()) + sum(DENS[k] * (on(data[k][102], m) + on(data[k][18], m)) for k in ('U235', 'U238'))
    Pc = 1 / (St + 1 / (2 * RF))

    def K(Sg, A, phi):
        al = ((A - 1) / (A + 1)) ** 2
        I = np.append(0, np.cumsum(Sg * phi / m * dE))
        return (np.interp(np.minimum(m / al, G[-1]), G, I) - np.interp(m, G, I)) / (1 - al)
    shape = {'fuel': sum(K(S[k], data[k][2][2], Pc / m) for k in DENS), 'moderator': K(DENS_C * on(c_el, m), c_el[2], 1 / m)}
    ok = m < hi
    for where, q in shape.items():
        b = np.searchsorted(fe, m, side='right') - 1
        mass = np.bincount(b[ok], (q * dE)[ok], fe.size - 1)
        exact = q * np.where(mass > 0, content[where] * np.diff(fe) / np.where(mass > 0, mass, 1), 0)[b]
        for ns in NS:
            se = sub(ns)
            j = np.searchsorted(se, m, side='right') - 1
            w = np.bincount(j[ok], dE[ok], se.size - 1)
            flat = (np.bincount(j[ok], (exact * dE)[ok], se.size - 1) / np.where(w > 0, w, 1))[j]
            for r, (mt, R) in RESP.items():
                u = DENS['U238'] * on(data['U238'][mt], m) * Pc
                out.setdefault((r, where, ns), []).append(((flat - exact) * u * dE)[ok].sum() / R)
print('first-flight response of (flat - exact), relative to the response; moderator emission as if it all entered the fuel (upper bound)')
for (r, where, ns), v in sorted(out.items()):
    print(f'{r:14s} {where:9s} {ns:3d} sub-bins  total {1e4 * sum(v):+7.2f}e-4   by group ' + ' '.join(f'{1e4 * x:+.2f}' for x in v))
