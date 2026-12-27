"""Whole-fuel check: field response, control mean and their sum, from the same quadrature, two resolutions."""
import numpy as np, json, lab2d as l2
L = l2.Lab2D()
adj = dict(np.load('_ring_adj.npz'))
cc2 = dict(np.load('_best_L2.npz'))
d = json.load(open('_rva_dwr.json'))
fuel = L.mat == 0
u = adj['imp'].sum(0)                                   # whole-fuel isotropic adjoint (sum of rings)
c = np.sqrt(4 * np.pi)
import glob
for f in sorted(glob.glob('_pipsi_CC2_*.npy')):
    Pi = np.load(f)
    Lt = c * (L.area[fuel, None] * L.sigc8[None, :] * Pi[fuel, :, 0]).sum()
    Ls = c * (L.area[fuel, None] * L.sigc8[None, :] * cc2['psi'][fuel, :, 0]).sum()
    em = L.emission(Pi - cc2['psi'])[..., 0]
    dwr = 3.5463 * (L.area[:, None] * u * em).sum()
    print(f'{f}: L_tot(quad) {Lt:.5f}  L_tot(stored psi) {Ls:.5f}  DWR {dwr:+.5f}  L+DWR {Lt + dwr:.5f}')
