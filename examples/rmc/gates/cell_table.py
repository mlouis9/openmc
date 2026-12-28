"""Target table of the coarse rebalance (cellrebal.py, round 24) from independent replicas.

    python gates/cell_table.py OUT.npz RUNS.npz [RUNS.npz ...]

RUNS.npz are summarize.py hand-offs (hpc_<cfg>GF.npz or hpc_<cfg>.npz) of configurations whose
bank dynamics are the target configuration's (c16c and c21p: P1 changes the score, not the
transport). The target of cell c is the mean over replicas and active generations of the scaled
population's signed weight in c (the population at the rebalance point). Each set's table is
printed against the pooled one (chi-square of the difference in units of batch-means standard
errors), so a set whose code or field differs shows up before its table is used.

Writes target84, target12 (tag x energy band), their standard errors, the cell edges and the
replica count."""
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit('/gates/', 1)[0])
import cells  # noqa: E402


def one(path, nb=8):
    d = np.load(path, allow_pickle=True)
    T = d['F_gen'].shape[1]
    sc = d['cells_scaled'][:, -T:, :].astype(float)          # replicas x active generations x cells
    n = sc.shape[0]
    # batch means over generations (the slow mode correlates generations over ~40)
    S = sc[:, : (T // nb) * nb].reshape(n, nb, T // nb, -1).mean(2).reshape(n * nb, -1)
    return sc.mean((0, 1)), S.std(0, ddof=1) / np.sqrt(len(S)), n


def main():
    out, paths = sys.argv[1], sys.argv[2:]
    sets = [one(p) for p in paths]
    w = np.array([s[2] for s in sets], float)
    mu = sum(s[0] * s[2] for s in sets) / w.sum()
    se = np.sqrt(sum((s[1] * s[2]) ** 2 for s in sets)) / w.sum()
    for i, (p, (m, e, n)) in enumerate(zip(paths, sets)):
        if len(sets) < 2:
            break
        # against the pooled table of the other sets
        o = [s for j, s in enumerate(sets) if j != i]
        wo = sum(s[2] for s in o)
        mo = sum(s[0] * s[2] for s in o) / wo
        eo = np.sqrt(sum((s[1] * s[2]) ** 2 for s in o)) / wo
        v = e ** 2 + eo ** 2
        z = (m - mo)[v > 0] / np.sqrt(v[v > 0])          # cells the bank visits
        print(f'cell table: {p.rsplit("/", 1)[-1]}: {n} replicas, chi2/dof vs the others {np.mean(z ** 2):.2f}, '
              f'max |z| {np.abs(z).max():.1f}')
    NE, NR = cells.NE, cells.NR
    mu12 = mu.reshape(2, NE, NR).sum(2).ravel()
    se12 = np.sqrt((se.reshape(2, NE, NR) ** 2).sum(2)).ravel()     # an upper bound if cells correlate positively
    np.savez(out, target84=mu, se84=se, target12=mu12, se12=se12, NC=cells.NC, E_EDGES=cells.E_EDGES,
             R_EDGES=cells.R_EDGES, n=int(w.sum()), sources=np.array(paths))
    print(f'cell table: {int(w.sum())} replicas, net signed {mu.sum():+.4f}, sum |t| {np.abs(mu).sum():.4f}, '
          f'median se/|t| {np.median(se / np.maximum(np.abs(mu), 1e-300)):.3f} -> {out}')


if __name__ == '__main__':
    main()
