"""Precompute for rmc_vs_analog: the fields' own ring captures L_j (deterministic) and proposals."""
import numpy as np, time, lab2d as l2, rmc_vs_analog as rv
L = l2.Lab2D(); B = rv.Bench(L)
m0 = dict(np.load('_best_L0.npz'), L=0, nk=1)
cc2 = dict(np.load('_best_L2.npz'), L=2, nk=4)
c4 = dict(np.load('_best_L4.npz'), L=4, nk=9)
F0 = L.lowmg(m0)
imp = np.load('_imp_c8.npy')
out = {}
for nm, f in (('F0', F0), ('CC2', cc2)):
    t = time.time()
    Lj = B.field_capture(f)
    out[f'L_{nm}'] = Lj
    print(nm, 'L_j', np.round(Lj, 5), 'total', Lj.sum(), f'{time.time() - t:.0f} s', flush=True)
    t = time.time()
    out[f'P_{nm}'] = B.proposal(f, c4, imp)
    print(nm, f'proposal {time.time() - t:.0f} s', flush=True)
np.savez('_rva_prep.npz', **out)
