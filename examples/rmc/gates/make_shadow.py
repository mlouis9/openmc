"""Elastic resonance shadow of the fuel for the add-back proposal
(long_ray._shadow_prop, --hybrid-shadow).

    S(E') = sum_j N_j int_{E'}^{E'/alpha_j} sigma_el,j(E) / ((1 - alpha_j) E) dE

is the elastic in-scatter density at E' of a flat flux per unit energy, with
plateaus of width 1 - alpha_j below each resonance of nuclide j. Written on a
logarithmic grid as an npz with arrays E and S.

Usage: python gates/make_shadow.py OUT.npz [XS_DIR]
"""
import sys
import numpy as np
import openmc.data

out = sys.argv[1]
xs = sys.argv[2] if len(sys.argv) > 2 else '/home/claude/xs_noinel/neutron'
# UO2 at 10.4 g/cm3, 3.1 at.% U-235 (the pincell's fuel)
NU = 10.4 * 0.6022 / (0.968 * 238.05 + 0.0314 * 235.04 + 2 * 15.999)
N = {'U238': NU * 0.9682, 'U235': NU * 0.0314, 'O16': NU * 2.0}
A = {'U238': 236.006, 'U235': 233.025, 'O16': 15.858}
E = np.exp(np.linspace(np.log(0.5), np.log(2e4), 400000))
u = np.log(E)
S = np.zeros_like(E)
for nuc, n in N.items():
    d = openmc.data.IncidentNeutron.from_hdf5(f'{xs}/{nuc}.h5')
    T = list(d.temperatures)[0]
    sg = d[2].xs[T](E)
    al = ((A[nuc] - 1) / (A[nuc] + 1)) ** 2
    c = np.concatenate([[0.0], np.cumsum(0.5 * (sg[1:] + sg[:-1]) * np.diff(u))])
    hi = np.interp(u - np.log(al), u, c, right=np.nan)
    S += np.nan_to_num(n * (hi - c) / (1 - al))
np.savez(out, E=E, S=S)
print('wrote', out)
