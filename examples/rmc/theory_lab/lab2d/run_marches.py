import numpy as np, lab2d as l2, time, sys
L = l2.Lab2D()
for Lh in [int(a) for a in sys.argv[1:]]:
    t = time.time()
    f = L.march(Lh, verbose=False)
    np.savez(f'_m{Lh}.npz', psi=f['psi'], qs=f['qs'], qf=f['qf'])
    print(f'L={Lh}: {time.time() - t:.0f} s', flush=True)
