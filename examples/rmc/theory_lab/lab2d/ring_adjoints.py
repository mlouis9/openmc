"""Isotropic importance of each fuel ring's U-238 capture (adjoint sweeps), and the post-collision source
S_t(shell, e) = Sigma_s(shell, e) * sum_e' T(e->e') imp_t(shell, e') whose forward line integral gives a state's
importance after its first collision."""
import numpy as np, time, lab2d as l2
L = l2.Lab2D()
NT = 8
rt = L.RF * np.sqrt(np.arange(1, NT + 1) / NT)
redge = np.concatenate([[0], rt])
frac = np.zeros((NT, L.NS))
for s in range(L.NS):
    if L.mat[s] != 0:
        continue
    a0, a1 = L.rin[s], L.rs[s]
    for t in range(NT):
        lo, hi = max(a0, redge[t]), min(a1, redge[t + 1])
        if hi > lo:
            frac[t, s] = (hi ** 2 - lo ** 2) / (a1 ** 2 - a0 ** 2)
imps = []
for t in range(NT):
    t0 = time.time()
    resp = np.zeros((L.NS, L.grid.n))
    resp[:, :] = frac[t][:, None] * L.sigc8[None, :]
    imps.append(L.adjoint_march(resp))
    print(f'ring {t}: {time.time() - t0:.0f} s', flush=True)
imps = np.array(imps)
# post-collision source
ne = L.grid.n
S = np.zeros((NT, L.NS, ne))
for t in range(NT):
    A = np.zeros((L.NS, ne))
    for g in range(len(L.T)):
        Tg = L.T[g]
        W = Tg.shape[1]
        for w in range(W):
            A[:, :ne - w] += L.gsigs[g][:, :ne - w] * Tg[None, :ne - w, w, 0] * imps[t][:, w:]
    S[t] = A                                     # = Sigma_s * E[importance after scattering] (per unit flux)
np.savez('_ring_adj.npz', imp=imps, S=S, frac=frac)
