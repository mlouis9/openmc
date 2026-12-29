"""The injection's coarse law for balance.py, from the cell logs of replicas.

    python3 gates/balance_law.py OUT.npz PACK.npz [PACK.npz ...]

With the production amplitudes (b_s = 1, b_f = k_field / k, a = b / f with the fission part over the new k) the
injection's net per cell depends on two numbers of the generation, a_s and k, and is linear in them over the
narrow range a run visits. The packs hold cells_inj [replica, generation, 84], cells_a, cells_b, cells_k
(RMC_CELL_LOG); the fit is least squares over all generations after the first ten. Also stored: the bank's mean production and net loss per generation (the oracle's
constants). The standard errors are printed: the table's error enters a balanced run as a bias of about its size
times the response to one unit of net (about 0.4 of the whole-fuel rate).
"""
import sys

import numpy as np

import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import cells  # noqa: E402

out, packs = sys.argv[1], sys.argv[2:]
NE, NR = cells.NE, cells.NR
fuel = cells.R_EDGES[1:] <= 0.4096 + 1e-9
Y, A, K, F, KN = [], [], [], [], []
PB = []
for p in packs:
    d = np.load(p, allow_pickle=True)
    if d['cells_inj'].shape[-1] != cells.NC:
        raise SystemExit(f'{p}: {d["cells_inj"].shape[-1]} cells, cells.py has {cells.NC}')
    inj = d['cells_inj'].astype(float).reshape(*d['cells_inj'].shape[:2], 2, NE, NR)
    g = np.zeros(inj.shape[:2] + (2 * (NE + 1),))
    for c, sel in enumerate((fuel, ~fuel)):
        g[..., c * (NE + 1):c * (NE + 1) + NE] = inj[:, :, 0][..., sel].sum(-1)
        g[..., c * (NE + 1) + NE] = inj[:, :, 1][..., sel].sum((-1, -2))
    Y.append(g[:, 10:]); A.append(d['cells_a'].astype(float)[:, 10:]); K.append(d['cells_k'].astype(float)[:, 10:])
    PB.append(d['cells_P_B'].astype(float)); F.append(d['cells_f'].astype(float)); KN.append(d['cells_k_next'].astype(float))
Y = np.concatenate(Y); A = np.concatenate(A); K = np.concatenate(K)
PB, F, KN = np.concatenate(PB), np.concatenate(F), np.concatenate(KN)
k0 = float(K.mean())
X = np.stack([np.ones(K.size), A[..., 0].ravel() - 1, K.ravel() - k0], 1)
y = Y.reshape(-1, Y.shape[-1])
C, *_ = np.linalg.lstsq(X, y, rcond=None)
e = y - X @ C
cov = np.linalg.inv(X.T @ X)
se = np.sqrt(cov[0, 0] * e.var(0))
# the bank's mean loss: the running k is sum f / sum loss from the balance's reset, so loss_n = f_n / k-increments
sf = np.cumsum(F[:, 40:], 1)
loss = sf[:, -1] / KN[:, -1]                    # summed over the balance window
aL = None
a_mean = A.reshape(-1, 2).mean(0)
np.savez(out, C=C, C_se=se, k0=k0, P_B=PB[:, 40:].mean(), loss=float(loss.mean() / (F.shape[1] - 40)), a_mean=a_mean,
         sd=e.std(0), E_EDGES=cells.E_EDGES, n=len(y), A_B=np.nan)
print(f'{len(y)} generations, k0 {k0:.5f}, mean a {a_mean}, P_B {PB[:, 40:].mean():.6f} (rep se '
      f'{PB[:, 40:].mean(1).std(ddof=1) / np.sqrt(len(PB)):.1e}), f {F[:, 40:].mean():.6f}, loss {loss.mean() / (F.shape[1] - 40):.6f}')
lab = [f'{"fuel" if c < NE + 1 else "mod "} {"s E%d" % (c % (NE + 1)) if c % (NE + 1) < NE else "f   "}' for c in range(2 * (NE + 1))]
# the bank's net loss: the balance's loss less the field's (constants of the frozen field)
if os.environ.get('CONST'):
    import json
    cst = json.load(open(os.environ['CONST']))
    AB = np.load(out)
    keep = {k: AB[k] for k in AB.files}
    L = keep['a_mean'][0] * (cst['L'][0] + cst.get('cone_L', 0.0)) + keep['a_mean'][1] * cst['L'][1]
    Xf = keep['a_mean'][0] * (cst['X'][0] + cst.get('cone_X', 0.0)) + keep['a_mean'][1] * cst['X'][1]
    if os.environ.get('P1JSON'):
        # the current-carrying part's own first-flight constants, from any run's output
        j = json.load(open(os.environ['P1JSON']))
        p1 = j['replicas'][0]['p1']
        L += keep['a_mean'][0] * p1['L']
        Xf += keep['a_mean'][0] * p1['X']
        print(f'current part: X {p1["X"]:.6f} +- {p1["X_se"]:.1e}, L {p1["L"]:.6f} +- {p1["L_se"]:.1e}')
    keep['A_B'] = keep['loss'] - L
    np.savez(out, **keep)
    print(f'field production {Xf:.6f} loss {L:.6f}; bank production {keep["P_B"]:.6f} (f - field {F[:, 40:].mean() - Xf:.6f}), loss {keep["A_B"]:.6f}')
print('cell        net at a = 1   se        per-gen sd   d/da_s   d/dk')
for c in range(len(lab)):
    print(f'{lab[c]}   {C[0, c]:+.5f}   {se[c]:.1e}   {e[:, c].std():.5f}   {C[1, c]:+.3f}   {C[2, c]:+.3f}')
print('sum: net %+.5f se %.1e, per-gen sd %.5f' % (C[0].sum(), np.sqrt(cov[0, 0]) * e.sum(1).std(), e.sum(1).std()))
