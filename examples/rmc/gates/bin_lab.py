"""Is a lane table that is constant per grid bin accurate at the energies inside the bin? (RMC_LAB=bin_lab)"""
import os
import numpy as np
import lane_lab as ll


def run(backend, state, cfg):
    rmc = backend.rmc
    ql = backend.ray_qoi.ql
    ll.MAT = MAT = np.asarray(ql['region_mat'])
    fuel = np.asarray(backend.fuel_index)
    fi = np.full(MAT.size, -1); fi[fuel] = np.arange(len(fuel))
    mats = ql['mats']; fm = int(MAT[fuel[0]])
    d = np.load(os.environ['BL_SNAP'])
    rng = np.random.default_rng(3)
    test = ll.rays(rmc, rng, 12, -1.5, 1.5, 40., 60.)
    regs = np.unique(np.concatenate([t[1] for t in test]))
    for g in (0, 5, 6, 7):
        e = d[f'grid_{g}']; C = d[f'C_{g}']; El = d[f'E_{g}']
        w = np.diff(np.log(np.maximum(e, 1e-5)))
        print(f'BIN group {g}: {w.size} bins, lethargy width median {np.median(w):.2e} max {w.max():.2e}')
        def ev(E):
            st = np.array([rmc.xs_total(mats[m], E) for m in sorted(mats)]); Q = np.zeros((MAT.size, E.size))
            for r in regs:
                rr = np.full(E.size, r); Q[r] = rmc.field_evaluate(rr, E, 's') + rmc.field_evaluate(rr, E, 'f')
            return np.concatenate([ll.sweep_ce(t, st, Q, fi, len(fuel)) for t in test])
        n = 4000
        u = np.log(max(e[0], 1e-5)) + (np.arange(n) + rng.random(n)) / n * np.log(e[-1] / max(e[0], 1e-5))
        E = np.exp(u); ib = np.clip(np.searchsorted(e, E, side='right') - 1, 0, w.size - 1)
        mid = np.sqrt(np.maximum(e[ib], 1e-5) * e[ib + 1])
        I, Im, B = ev(E), ev(mid), ev(El)
        sc = rmc.xs_capture(mats[fm], E); scm = rmc.xs_capture(mats[fm], mid)
        app = B @ C[ib].T / E
        W = sc * E
        tot = (I.sum(0) * W).mean()
        r = lambda x: (np.sqrt(((x) ** 2).sum(0) / 1) * W).mean() / (np.sqrt((I ** 2).sum(0)) * W).mean()
        st = rmc.xs_total(mats[fm], E); stm = rmc.xs_total(mats[fm], mid)
        print(f'BIN   table at E against exact at E: {r(app - I):.2e}; table at the midpoint against exact there: {r((B @ C[ib].T / mid - Im)):.2e}; '
              f'exact at E against exact at the midpoint: {r(I - Im):.2e}; |ln st(E)/st(mid)| mean {np.abs(np.log(st / stm)).mean():.2e} max {np.abs(np.log(st / stm)).max():.2e}')
        print(f'BIN   capture integral, table less exact, relative {((app - I).sum(0) * W).mean() / tot:+.2e}')
