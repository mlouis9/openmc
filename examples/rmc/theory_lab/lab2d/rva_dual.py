"""The collision-consistent field's orthogonality as an importance control.

With the CC field r = K(I - Pi)psi~, and for every function u in the span of the field's basis (shell x bin x
CYL harmonic of degree <= L_field, piecewise constant in position within a shell), <u, r> = <K^+ u, (I - Pi) psi~>
= 0 exactly in this laboratory, because K^+ maps that span onto itself (local kernel, bin-reset energies,
Funk-Hecke on each harmonic). A state's score can therefore be replaced by s_j(z) - u_j(z) for any table u_j in
the span, response by response, with no change in the estimator's mean. The best u_j is the projection Pi G_j
of the response's importance onto the span (a reduced adjoint at the field's resolution, one per response).

This script computes Pi_L G_j by quadrature (same area and direction quadrature as the field's march), checks the
orthogonality on the ceiling sample, and recomputes the information per state for every proposal and evaluator
with and without the control. Writes _rva_dual.json and _dual_tables.npz."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '2')
import ctypes, json, sys, time
import numpy as np, lab2d as l2, rmc_vs_analog as rv
import rva_ceiling_lib as cl

NS = 40000
NR, NPH, NPOL, NAZ = (int(v) for v in os.environ.get('QUAD', '2,3,8,24').split(','))
L, B, a, R, vA, F0, cc2, c4, imp, prep, adj = cl.setup()
NT = rv.NT
ns, ne = L.NS, L.grid.n

# ---------------------------------------------------------------- Pi_L G_j by quadrature
tabf = f'_dual_tables_{NR}{NPH}{NPOL}{NAZ}.npz'
if os.path.exists(tabf):
    z = np.load(tabf); U = z['U']; D2 = z['D2']
else:
    Sq = l2._march_setup(L, 4, NR, NPH, NPOL, NAZ)
    npnt, nd, nk = Sq['npnt'], Sq['nd'], Sq['nk']
    a_, b_, c_, wd = L.local_dirs(NPOL, NAZ)
    Yk = l2.harm(a_, b_, c_, nk)                                  # (nd, nk), orthonormal on the sphere
    proj = Sq['proj']                                              # wd * Yk
    Wsh = Sq['Wsh']                                                # (ns, npnt) area average per shell
    shell_of = Wsh.argmax(0)
    xs, ys, om = Sq['xs'], Sq['ys'], Sq['om']
    n = len(xs)
    Q = np.ascontiguousarray((adj['S'] / l2.YC[0])[..., None])
    U = np.zeros((NT, ns, ne, nk))
    D2 = np.zeros((4, ns, ne))                                     # sum_j <(G_j - u^L_j)^2>/R_j^2 per cell, L = none, 0, 2, 4
    h1 = np.zeros((n, NT))
    t0 = time.time()
    for e in range(ne):
        ee = np.full(n, e, np.int32)
        rv.MC.firstflight_run(n, np.ascontiguousarray(xs), np.ascontiguousarray(ys), np.ascontiguousarray(om), ee, h1)
        L._bind(Q)
        G = (h1 + L.trace(xs, ys, -om, ee)).reshape(npnt, nd, NT) / R[None, None, :]
        mom = np.einsum('pdj,dk->pkj', G, proj)                    # (npnt, nk, NT)
        cellm = np.einsum('sp,pkj->skj', Wsh, mom)                 # (ns, nk, NT)
        U[:, :, e, :] = np.transpose(cellm, (2, 0, 1)) * R[:, None, None]
        wpt = Wsh[shell_of, np.arange(npnt)]                       # area weight within its shell (sums to 1)
        for il, nkl in enumerate((0, 1, 4, 9)):
            rec = np.einsum('skj,dk->sdj', cellm[:, :nkl], Yk[:, :nkl]) if nkl else 0.0
            dev = G - (rec[shell_of] if nkl else 0.0)              # (npnt, nd, NT)
            m2 = ((dev ** 2).sum(-1) * wd[None, :]).sum(1) / (4 * np.pi)
            D2[il, :, e] = np.bincount(shell_of, wpt * m2, minlength=ns)
        if e % 200 == 0:
            print(f'  projection bin {e}/{ne}  {time.time() - t0:.0f} s', flush=True)
    np.savez(tabf, U=U, D2=D2)

# ---------------------------------------------------------------- information with and without the control
out = {}
for nm, f in (('F0', F0), ('CC2', cc2)):
    st, pb, h1, G, r1, r2 = cl.sample(L, B, f, nm, NS, imp, adj)
    z = np.load(f'_ceil_{nm}_{NS}.npz'); vc = z['vc']
    r2nf = np.maximum(r1 * r2, 0); rbar = 0.5 * (r1 + r2); rabs = np.sqrt(r2nf)
    evals = {'noise-free': r2nf, 'M=4 table control': r2nf + vc / 4, 'M=16 table control': r2nf + vc / 16}
    Ptab = prep[f'P_{nm}']
    cell = st['cell']; sh = cell // ne; eb = cell % ne
    ptab = 0.7 * Ptab[cell] / (L.area[sh] * 4 * np.pi) + 0.3 * pb
    res = {}
    for il, (cname, nkl) in enumerate((('no control', 0), ('control L=0', 1), ('control L=2', 4), ('control L=4', 9))):
        u = np.stack([L.local_value(U[j][..., :nkl], st) for j in range(NT)], -1) if nkl else 0.0 * G
        S = G - u
        # orthogonality: mean of r u / pb against its standard error (relative to R)
        ru = (rbar / pb)[:, None] * u
        orth = ru.mean(0) / R; orth_se = ru.std(0) / np.sqrt(len(pb)) / R
        delta = ((rbar / pb)[:, None] * S).mean(0)
        # practical proposals: the pilot |r| table times the cell's importance defect (direction-blind)
        Dc = np.sqrt(np.maximum(D2[il][sh, eb], 0))
        pD = ptab * Dc / (ptab * Dc / pb).mean(); pD = 0.8 * pD + 0.2 * ptab
        Gm = np.sqrt(((S / R) ** 2).sum(1))
        pdir = ptab * Gm / (ptab * Gm / pb).mean(); pdir = 0.8 * pdir + 0.2 * ptab
        props = {'table': ptab, 'table x cell defect': pD, 'table x own importance': pdir}
        row = {'orth/R': orth.tolist(), 'orth se/R': orth_se.tolist(), 'delta/R': (delta / R).tolist()}
        for ename, E2 in evals.items():
            for pname, p in props.items():
                terms = E2[:, None] * S ** 2 / (p * pb)[:, None]
                v = terms.mean(0) - delta ** 2
                top = np.sort(terms, 0)[-20:].sum(0) / terms.sum(0)
                row[f'{pname} | {ename}'] = (vA / (v / R ** 2)).tolist()
                row[f'{pname} | {ename} | top20 share'] = top.tolist()
        A1 = (rabs * Gm / pb).mean()
        A2 = ((rabs / pb)[:, None] * S ** 2 / np.maximum(Gm, 1e-300)[:, None]).mean(0)
        row['multi-ring optimum | noise-free'] = (vA / ((A1 * A2 - delta ** 2) / R ** 2)).tolist()
        Iabs = ((rabs / pb)[:, None] * np.abs(S)).mean(0)
        row['per-ring floor | noise-free'] = (vA / ((Iabs ** 2 - delta ** 2) / R ** 2)).tolist()
        res[cname] = row
        print(f'\n{nm} {cname}: |orth|/se median {np.median(np.abs(orth) / orth_se):.2f}, delta/R {np.round(delta / R, 4)}')
        for k, v in row.items():
            if 'share' in k or '/R' in k:
                continue
            sh20 = row.get(k + ' | top20 share')
            extra = f'  top20 {np.median(sh20):.2f}' if sh20 is not None else ''
            print(f'  {k:45s} median {np.median(v):9.1f}{extra}   rings {np.round(v, 1)}')
        sys.stdout.flush()
    out[nm] = res
json.dump(out, open('_rva_dual.json', 'w'), indent=1)
