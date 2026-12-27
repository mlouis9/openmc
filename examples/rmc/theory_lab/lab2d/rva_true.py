"""The importance control against the true importance, and where CC2's non-orthogonality comes from.

(1) True importance, noise-free: two independent correction histories per state give (Y1 - u)(Y2 - u), an
    unbiased estimate of (G_true - u)^2, so the perfect-lineage information needs no adjoint approximation.
    (Y1 - u)^2 instead gives depth-first (one uncancelled history per state).
(2) Orthogonality diagnostics: in-span moments of r by energy class, material and harmonic (relative to the
    class's absolute residual), and the evaluator's kernel against the table kernel (plain minus controlled
    estimate at M = 512, whose mean is K^ psi_c - K psi_c)."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '2')
import json, sys
import numpy as np, lab2d as l2, rmc_vs_analog as rv
import rva_ceiling_lib as cl

NS = 40000
NT = rv.NT
L, B, a, R, vA, F0, cc2, c4, imp, prep, adj = cl.setup()
ne = L.grid.n
U = np.load('_dual_tables_23824.npz')['U']
out = {}
for nm, f in (('F0', F0), ('CC2', cc2)):
    st, pb, h1, G, r1, r2 = cl.sample(L, B, f, nm, NS, imp, adj)
    vc = np.load(f'_ceil_{nm}_{NS}.npz')['vc']
    Y1, t1 = B.corrections(st, 11); Y2, _ = B.corrections(st, 12)
    r2nf = np.maximum(r1 * r2, 0); rbar = 0.5 * (r1 + r2)
    cell = st['cell']; sh = cell // ne; eb = cell % ne
    Ptab = prep[f'P_{nm}']
    ptab = 0.7 * Ptab[cell] / (L.area[sh] * 4 * np.pi) + 0.3 * pb
    z = np.load('_dual_tables_23824.npz'); D2 = z['D2']
    res = {'t_history_us': t1 * 1e6}
    dT = ((rbar / pb)[:, None] * 0.5 * (Y1 + Y2)).mean(0) / R
    dG = ((rbar / pb)[:, None] * G).mean(0) / R
    res['delta/R true'] = dT.tolist(); res['delta/R G-proxy'] = dG.tolist()
    print(f'\n{nm}: delta/R true {np.round(dT, 4)}\n     G-proxy    {np.round(dG, 4)}')
    for il, (cname, nkl) in enumerate((('no control', 0), ('control L=0', 1), ('control L=2', 4), ('control L=4', 9))):
        u = np.stack([L.local_value(U[j][..., :nkl], st) for j in range(NT)], -1) if nkl else np.zeros_like(G)
        Dc = np.sqrt(np.maximum(D2[il][sh, eb], 0))
        pD = ptab * Dc / (ptab * Dc / pb).mean(); pD = 0.8 * pD + 0.2 * ptab
        for pname, p in (('table', ptab), ('table x cell defect', pD)):
            for ename, E2 in (('noise-free', r2nf), ('M=16 table control', r2nf + vc / 16)):
                for lname, S2 in (('true G, perfect lineage', (Y1 - u) * (Y2 - u)),
                                  ('G-proxy', (G - u) ** 2),
                                  ('depth-first history', 0.5 * ((Y1 - u) ** 2 + (Y2 - u) ** 2))):
                    terms = E2[:, None] * S2 / (p * pb)[:, None]
                    dd = ((rbar / pb)[:, None] * (0.5 * (Y1 + Y2) - u)).mean(0)
                    v = terms.mean(0) - dd ** 2
                    info = vA / (v / R ** 2)
                    top = np.sort(np.abs(terms), 0)[-20:].sum(0) / np.abs(terms).sum(0)
                    key = f'{cname} | {pname} | {ename} | {lname}'
                    res[key] = info.tolist(); res[key + ' | top20'] = top.tolist()
                    print(f'  {key:95s} median {np.median(info):9.1f}  top20 {np.median(top):.2f}', flush=True)
    # ---- in-span moments of r by class: sum r Y_k / sum |r| (same sample), with standard errors
    r = np.hypot(st['x'], st['y'])
    erx, ery = st['x'] / r, st['y'] / r
    aa = st['om'][:, 0] * erx + st['om'][:, 1] * ery
    bb = -st['om'][:, 0] * ery + st['om'][:, 1] * erx
    Yk = l2.harm(aa, bb, st['om'][:, 2], 4)
    eg = np.searchsorted(l2.PROD_GE, L.grid.E[st['e']]) - 1
    fuel = L.mat[sh] == 0
    mom = {}
    for m, mn in ((True, 'fuel'), (False, 'mod')):
        for g, gl in enumerate(l2.PROD_LAB):
            sel = (fuel == m) & (eg == g)
            if sel.sum() < 200:
                continue
            A = (np.abs(rbar[sel]) / pb[sel]).sum()
            row = []
            for k in range(4):
                v = rbar[sel] * Yk[sel, k] / pb[sel] / np.sqrt(4 * np.pi) * 4 * np.pi
                row.append((float(v.sum() / A), float(v.std() * np.sqrt(sel.sum()) / A)))
            mom[f'{mn} {gl}'] = row
            print(f'  in-span moments {mn:4s} {gl:4s} (n={sel.sum():5d}): ' +
                  '  '.join(f'k{k} {mv:+.3f}±{se:.3f}' for k, (mv, se) in enumerate(row)))
    res['moments'] = mom
    # ---- kernel consistency (plain minus controlled at M = 512 on 2000 states)
    sub = {k: (v[:2000] if hasattr(v, '__len__') and len(v) == len(pb) else v) for k, v in st.items()}
    l2.LIB.set_strat(1)
    A = L.residuals([f], sub, 512, c4, seed=77)
    d = A['plain'][:, 0] - A['ctrl'][:, 0]
    se = np.sqrt(A['var_plain'][:, 0] / 512 + A['var_ctrl'][:, 0] / 512)
    w = 1 / pb[:2000]
    res['kernel: sum d/pb over sum |r|/pb'] = float((d * w).sum() / (np.abs(rbar[:2000]) * w).sum())
    res['kernel: rms (d/se)'] = float(np.sqrt(np.mean((d / np.maximum(se, 1e-300)) ** 2)))
    print(f'  kernel check: net (plain - ctrl) / |r| = {res["kernel: sum d/pb over sum |r|/pb"]:+.4f}, '
          f'rms z = {res["kernel: rms (d/se)"]:.2f}')
    out[nm] = res
json.dump(out, open('_rva_true.json', 'w'), indent=1)
