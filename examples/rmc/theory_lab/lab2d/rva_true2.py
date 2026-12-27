"""True-importance information with and without the importance control, from K independent correction histories
per state split in two halves: (Ybar_a - u)(Ybar_b - u) estimates (G_true - u)^2 without bias, with the history
noise reduced K/2-fold in each half. Also returns how much of G_true the projected proxy captures."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '2')
import json, sys
import numpy as np, lab2d as l2, rmc_vs_analog as rv
import rva_ceiling_lib as cl

NS = 40000; K = int(os.environ.get('KH', '64'))
NT = rv.NT
L, B, a, R, vA, F0, cc2, c4, imp, prep, adj = cl.setup()
ne = L.grid.n
z = np.load('_dual_tables_23824.npz'); U, D2 = z['U'], z['D2']
out = {}
for nm, f in (('CC2', cc2), ('F0', F0)):
    st, pb, h1, G, r1, r2 = cl.sample(L, B, f, nm, NS, imp, adj)
    vc = np.load(f'_ceil_{nm}_{NS}.npz')['vc']
    Ya = np.zeros((len(pb), NT)); Yb = np.zeros((len(pb), NT)); Y2a = np.zeros((len(pb), NT))
    for k in range(K // 2):
        y, _ = B.corrections(st, 1000 + k); Ya += y; Y2a += y * y
        y, _ = B.corrections(st, 5000 + k); Yb += y
    Ya /= K // 2; Yb /= K // 2
    sh_var = (Y2a / (K // 2) - Ya ** 2) * (K // 2) / (K // 2 - 1)        # per-history variance estimate (half a)
    np.savez(f'_ytrue_{nm}.npz', Ya=Ya, Yb=Yb, sh=sh_var)
    r2nf = np.maximum(r1 * r2, 0); rbar = 0.5 * (r1 + r2)
    cell = st['cell']; sh = cell // ne; eb = cell % ne
    ptab = 0.7 * prep[f'P_{nm}'][cell] / (L.area[sh] * 4 * np.pi) + 0.3 * pb
    Yt = 0.5 * (Ya + Yb)
    res = {}
    # how well the proxy predicts the truth: weighted R^2 of G_true on G-proxy (weights r^2/pb^2)
    w = r2nf / pb ** 2
    num = (w[:, None] * ((Ya - G) * (Yb - G))).sum(0); den = (w[:, None] * Ya * Yb).sum(0)
    res['unexplained share of G_true^2 by proxy'] = (num / den).tolist()
    print(f'{nm}: weighted share of G_true^2 not equal to the proxy: {np.round(num / den, 3)}', flush=True)
    for il, (cname, nkl) in enumerate((('no control', 0), ('control L=0', 1), ('control L=2', 4), ('control L=4', 9))):
        u = np.stack([L.local_value(U[j][..., :nkl], st) for j in range(NT)], -1) if nkl else np.zeros_like(G)
        Dc = np.sqrt(np.maximum(D2[il][sh, eb], 0))
        pD = ptab * Dc / (ptab * Dc / pb).mean(); pD = 0.8 * pD + 0.2 * ptab
        dd = ((rbar / pb)[:, None] * (Yt - u)).mean(0)
        for pname, p in (('table', ptab), ('table x cell defect', pD)):
            for ename, E2 in (('noise-free', r2nf), ('M=4 table control', r2nf + vc / 4), ('M=16 table control', r2nf + vc / 16)):
                for lname, S2 in (('true G (perfect lineage)', (Ya - u) * (Yb - u)),
                                  ('depth-first', (Ya - u) * (Yb - u) + sh_var)):
                    terms = E2[:, None] * S2 / (p * pb)[:, None]
                    v = terms.mean(0) - dd ** 2
                    se = terms.std(0) / np.sqrt(len(pb))
                    info = vA / (v / R ** 2)
                    key = f'{cname} | {pname} | {ename} | {lname}'
                    res[key] = info.tolist(); res[key + ' | rel se of v'] = (se / v).tolist()
                    print(f'  {key:92s} median {np.median(info):9.1f}  (v rel se {np.median(se / v):.2f})', flush=True)
    out[nm] = res
json.dump(out, open('_rva_true2.json', 'w'), indent=1)
