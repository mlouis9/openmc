"""What drives the bank's coarse content, and how much of a response it carries (28 Dec, round 24's basis).

    python gates/coarse_drive.py RUNS.npz [RUNS.npz ...]

RUNS.npz: summarize.py hand-offs with the cell log (hpc_c16cGF.npz, hpc_c21pGF.npz). Uses the identities of the
cell log, bank_{n+1} = combed_n and scaled_n = s_n (children_n + inj_n), and prints for the bank's net signed weight
(all cells) and per coarse cell:
  - the persistence lambda of the net weight under the flights (children = lambda x bank + flight noise);
  - the injection's net and per-cell variance split into the part fixed by the amplitudes and k (the normalization
    loop's (a - b) Q^F term) and the intrinsic sampling part;
  - each drive integrated through the bank (lambda) over the run, against the run's whole-fuel response;
  - the same-generation R^2 of the bank tally on the incoming bank's 84-cell content (regions, whole fuel)."""
import sys

import numpy as np


def one(path):
    d = np.load(path, allow_pickle=True)
    F = d['F_gen'].astype(float)
    n, T = F.shape
    a = slice(d['cells_bank'].shape[1] - T, d['cells_bank'].shape[1])
    y = sum(d[k].astype(float) for k in ('B_gen', 'Dl_gen', 'Ll_gen'))
    Rw = (y.sum(2) * F).sum(1) / F.sum(1)
    cb = d['cells_bank'][:, a, 0].astype(float)
    ci = d['cells_inj'][:, a].astype(float)
    cc = d['cells_children'][:, a].astype(float)
    A = d['cells_a'][:, a].astype(float)
    k = d['cells_k'][:, a].astype(float)
    bank, inj, ch = cb.sum(-1), ci.sum(-1), cc.sum(-1)
    lam = float((ch * bank).sum() / (bank ** 2).sum())
    print(f'{path.rsplit("/", 1)[-1]}: {n} replicas x {T} active generations')
    print(f'  bank: |W| {d["cells_bank"][:, a, 1].astype(float).sum(-1).mean():.3f}, net {bank.mean():+.4f} '
          f'(sd {bank.std():.4f}); flights keep lambda = {lam:.5f} of the net per generation '
          f'(memory 1/(1-lambda) = {1 / (1 - lam):.0f} generations)')
    X = np.stack([np.ones(A[..., 0].size), A[..., 0].ravel() - 1, A[..., 1].ravel() - 1, k.ravel() - k.mean()], 1)
    c, *_ = np.linalg.lstsq(X, inj.ravel(), rcond=None)
    ia = (X[:, 1:] @ c[1:]).reshape(inj.shape)
    iu = inj - c[0] - ia
    Ci = np.linalg.lstsq(X, ci.reshape(-1, ci.shape[-1]), rcond=None)[0]
    Ri = ci.reshape(-1, ci.shape[-1]) - X @ Ci
    print(f'  injection net per generation: sd {inj.std():.4f}, of which fixed by (a_s, a_f, k) R^2 '
          f'{1 - iu.var() / inj.var():.3f}; intrinsic sd {iu.std():.4f}. Per cell: amplitude share of the variance '
          f'{1 - Ri.var(0).sum() / ci.reshape(-1, ci.shape[-1]).var(0).sum():.3f}')
    e = ch - lam * bank
    comb = d['cells_combed'][:, a].astype(float).sum(-1) - d['cells_scaled'][:, a].astype(float).sum(-1)
    print(f'  other drives of the net, sd per generation: flights {e.std():.4f}, comb {comb.std():.4f}')

    def integ(u):
        x, s = np.zeros_like(u), np.zeros(u.shape[0])
        for t in range(u.shape[1]):
            x[:, t] = s
            s = lam * s + u[:, t]
        return x.mean(1)
    for nm, u in (('amplitude-driven injection', ia), ('intrinsic injection', iu), ('flights', e)):
        r = np.corrcoef(integ(u), Rw)[0, 1]
        print(f'  {nm:28s} integrated through the bank: corr with the run\'s whole-fuel R {r:+.3f}')
    print(f'  bank net, run mean: corr with whole-fuel R {np.corrcoef(bank.mean(1), Rw)[0, 1]:+.3f}')
    Xb = cb.reshape(-1, cb.shape[-1])
    Xc = Xb - Xb.mean(0)
    G = Xc.T @ Xc
    for nm, Y in (('regions (median)', (d['B_gen'].astype(float) * F[:, :, None]).reshape(-1, 60)),
                  ('whole fuel', (d['B_gen'].astype(float).sum(2) * F).reshape(-1, 1))):
        Yc = Y - Y.mean(0)
        C = np.linalg.solve(G + 1e-6 * np.trace(G) / G.shape[0] * np.eye(G.shape[0]), Xc.T @ Yc)
        r2 = 1 - (Yc - Xc @ C).var(0) / Yc.var(0)
        print(f'  same-generation R^2 of the bank tally on the 84-cell content: {nm} {np.median(r2):.3f}')


for p in sys.argv[1:]:
    one(p)
