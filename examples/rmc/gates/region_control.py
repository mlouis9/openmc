"""Exact injection control for every fuel region's capture (round 10).

The whole-fuel control (gates/impulse_control.py, hpc_control.py) uses the impulse response g[t, c] of the
whole-fuel capture ratio R = sum_n (c.m_n + ell a_n + D0) / sum_n f_n to an injection in cell c at generation
t, from the empirical linear model of gates/openloop_model.py fitted on independent iid runs (the table).
A region's capture R_j = sum_n (B_j + L_j + D_j)_n / sum_n f_n has the same structure with its own
coefficients: B_j,n = c_j . m_n, L_j,n = ell_j a_s,n, D_j,n = D0_j, fitted on the same table runs. Propagating
the model once per injection with all regions' numerators gives g[t, c, j], and the control for region j is
Z_j = sum_{t,c} g[t, c, j] e_inj[t, c], with e_inj the run's own injection innovations (zero mean given the
past, exactly, when the table comes from runs with the same field): R_j - Z_j is unbiased for every region.

    python gates/region_control.py LAW.npz PACK.npz [PACK.npz ...]
prints, per pack, the whole-fuel and per-region (median, [10%, 90%]) controlled/uncontrolled variance ratios;
regional_Z(...) is used by gates/region_compare.py --law.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hpc_control as hc  # noqa: E402
import impulse_control as ic  # noqa: E402
import openloop_model as om  # noqa: E402


def regional_raw(path):
    """Per run: (active generations x regions) raw B, L, D (as runs_of's sums, per region)."""
    d = np.load(path)
    F = d['F_gen']
    return [dict(B=d['B_gen'][r] * F[r][:, None], Ll=d['Ll_gen'][r] * F[r][:, None],
                 D=d['Dl_gen'][r] * F[r][:, None]) for r in range(len(d['R']))]


def regional_fit(law_runs, law_raw):
    A = [r['act0'] for r in law_runs]
    m = np.concatenate([r['m'][a:] for r, a in zip(law_runs, A)])
    a0 = np.concatenate([r['a'][a:, 0] for r, a in zip(law_runs, A)])
    B = np.concatenate([x['B'] for x in law_raw])
    Ll = np.concatenate([x['Ll'] for x in law_raw])
    D = np.concatenate([x['D'] for x in law_raw])
    cj, *_ = np.linalg.lstsq(m, B, rcond=None)            # C x J
    ellj = (Ll * a0[:, None]).sum(0) / (a0 ** 2).sum()    # J
    D0j = D.mean(0)                                       # J
    return cj, ellj, D0j


def impulse_regional(M, cj, ellj, D0j, T, eps=1e-4):
    """As impulse_control.impulse, for the numerators of every region at once: g[t, c, j]."""
    C, K, X, Lc = M['C'], M['K'], M['X'], M['Lc']
    ft = np.arange(C) >= C // 2
    st = M['st']
    J = cj.shape[1]
    g = np.zeros((T, C, J))
    for n0 in range(T):
        Bn = C + 1
        m = np.tile(st['m30'].mean(0), (Bn, 1))
        a = np.tile(st['a30'].mean(0), (Bn, 1))
        k = np.full(Bn, st['k30'].mean())
        SF, SL = np.full(Bn, st['SF29'].mean()), np.full(Bn, st['SL29'].mean())
        num, den = np.zeros((Bn, J)), np.zeros(Bn)
        for t in range(T):
            inj = M['i0'] + np.outer(a[:, 0] - M['abar'][0], M['Qa']) + np.outer(k - M['kbar'], M['Qk'])
            f = a @ X + m @ M['p']
            num += np.outer(a[:, 0], ellj) + D0j[None, :] + m @ cj
            den += f
            cand = inj + m @ K.T
            if t == n0:
                cand[1:] += eps * np.eye(C)
            loss = a @ Lc + m @ M['lb']
            SF += f
            SL += loss
            kn = SF / SL
            s_s, s_f = 1.0 / f, k / (kn * f)
            m = np.where(ft[None, :], cand * s_f[:, None], cand * s_s[:, None])
            a = np.column_stack([1.0 / f, st['kfield'] / (kn * f)])
            k = kn
        R = num / den[:, None]
        g[n0] = (R[1:] - R[0]) / eps
    return g


def regional_Z(law_path, pack_path, _cache={}):
    """(runs x regions) control Z_j for every run of PACK, with the table from LAW; and the runs' R_j."""
    if law_path not in _cache:
        lr = hc.runs_of(law_path)[0]
        M = om.fit(lr)
        _cache[law_path] = (M, regional_fit(lr, regional_raw(law_path)))
    M, (cj, ellj, D0j) = _cache[law_path]
    runs = hc.runs_of(pack_path)[0]
    raw = regional_raw(pack_path)
    T = len(runs[0]['B'])
    g = impulse_regional(M, cj, ellj, D0j, T)
    Z = np.array([np.einsum('tc,tcj->j', ic.innovations(r, M)['inj'], g) for r in runs])
    Rj = np.array([(x['B'] + x['Ll'] + x['D']).sum(0) / r['f'][r['act0']:].sum() for x, r in zip(raw, runs)])
    return Z, Rj


if __name__ == '__main__':
    law = sys.argv[1]
    for p in sys.argv[2:]:
        Z, Rj = regional_Z(law, p)
        keep = Rj.mean(0) > 1e-3 * Rj.mean(0).max()
        v0 = Rj[:, keep].var(0, ddof=1)
        v1 = (Rj - Z)[:, keep].var(0, ddof=1)
        r = v1 / v0
        R, Rc = Rj.sum(1), (Rj - Z).sum(1)
        sh = ((Rj - Z)[:, keep].mean(0) - Rj[:, keep].mean(0)) / np.sqrt(v0 / len(Rj))
        print(f'{os.path.basename(p)}: whole (sum of regions) ratio {Rc.var(ddof=1) / R.var(ddof=1):.3f}; per region '
              f'median {np.median(r):.3f} [{np.quantile(r, 0.1):.2f}, {np.quantile(r, 0.9):.2f}]; mean shift per region '
              f'{sh.mean():+.2f} sd (spread {sh.std():.2f})')
