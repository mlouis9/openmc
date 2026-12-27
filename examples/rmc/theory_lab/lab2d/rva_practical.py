"""The importance control with practical ingredients, against the true importance (perfect lineage).

Controls u_j: the projected proxy (L = 0, 2), the adjoint march's isotropic importance (what a production adjoint
sweep at the field's resolution gives), the same averaged over 4 bins and over 34 coarse groups (still in the
field's span, so still exact in this laboratory), and 0.8 x the adjoint march (a 20% amplitude error).
Proposals: pilot |r| table x cell importance defect (direction-blind), and a noise-aware version
p ~ sqrt(E[r^2 + sigma^2/M | shell, group]) x defect, cross-fitted on the other half of the sample.
Information from (Ybar_a - u)(Ybar_b - u) with 32 + 32 histories per state (_ytrue_*.npz); FOM against analog
at perfect lineage = information / (cost of a state in analog histories)."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '2')
import json
import numpy as np, lab2d as l2, rmc_vs_analog as rv
import rva_ceiling_lib as cl

NS = 40000; NT = rv.NT
L, B, a, R, vA, F0, cc2, c4, imp, prep, adj = cl.setup()
ne, ns = L.grid.n, L.NS
z = np.load('_dual_tables_23824.npz'); U, D2 = z['U'], z['D2']
T_AN, T_HIST = 20.1, 12.5                    # us per analog history, per correction history (measured)
T_EV = {'noise-free': 0.0, 'M=4 table control': 25.0, 'M=16 table control': 92.0}
st, pb, h1, G, r1, r2 = cl.sample(L, B, cc2, 'CC2', NS, imp, adj)
vc = np.load(f'_ceil_CC2_{NS}.npz')['vc']
y = np.load('_ytrue_CC2.npz'); Ya, Yb = y['Ya'], y['Yb']
r2nf = np.maximum(r1 * r2, 0); rbar = 0.5 * (r1 + r2)
cell = st['cell']; sh = cell // ne; eb = cell % ne
ptab = 0.7 * prep['P_CC2'][cell] / (L.area[sh] * 4 * np.pi) + 0.3 * pb
gi34 = np.minimum(np.arange(ne) // 36, 33)
gi4 = np.arange(ne) // 4


def coarse(tab, gi):
    out = np.zeros_like(tab)
    for g in np.unique(gi):
        m = gi == g
        out[..., m] = tab[..., m].mean(-1, keepdims=True)
    return out


imp_ad = adj['imp']                                     # (NT, ns, ne) adjoint march, isotropic
uv = {'none': np.zeros_like(G),
      'projected proxy L=0': np.stack([L.local_value(U[j][..., :1], st) for j in range(NT)], -1),
      'projected proxy L=2': np.stack([L.local_value(U[j][..., :4], st) for j in range(NT)], -1),
      'adjoint march (isotropic)': imp_ad[:, sh, eb].T,
      'adjoint march, 4-bin average': coarse(imp_ad, gi4)[:, sh, eb].T,
      'adjoint march, 34 groups': coarse(imp_ad, gi34)[:, sh, eb].T,
      '0.8 x adjoint march': 0.8 * imp_ad[:, sh, eb].T}
rng = np.random.default_rng(3)
half = rng.random(len(pb)) < 0.5
eg = np.searchsorted(np.r_[0, np.cumsum(np.bincount(gi34))], eb, side='right') - 1
out = {}
for uname, u in uv.items():
    Dc = np.sqrt(np.maximum(D2[1 if uname != 'none' else 0][sh, eb], 0))
    pD = ptab * Dc / (ptab * Dc / pb).mean(); pD = 0.8 * pD + 0.2 * ptab
    dd = ((rbar / pb)[:, None] * (0.5 * (Ya + Yb) - u)).mean(0)
    S2 = (Ya - u) * (Yb - u)
    row = {}
    for ename, E2 in (('noise-free', r2nf), ('M=4 table control', r2nf + vc / 4), ('M=16 table control', r2nf + vc / 16)):
        # noise-aware proposal, cross-fitted: table of E[E2/pb^2] per (shell, 34-group) from the other half
        pn = np.zeros(len(pb))
        for h in (True, False):
            tr = half != h
            key = sh * 34 + gi34[eb]
            num = np.bincount(key[tr], E2[tr], minlength=ns * 34)                        # E[E2 | shell, group]
            cnt = np.bincount(key[tr], pb[tr] * 0 + 1, minlength=ns * 34)
            m2 = np.where(cnt > 0, num / np.maximum(cnt, 1), 0)
            val = np.sqrt(np.maximum(m2[key], 0)) * Dc
            pn[~tr] = val[~tr]
        pn = pn / (pn / pb).mean(); pn = 0.8 * pn + 0.2 * pD
        for pname, p in (('table x defect', pD), ('noise-aware x defect', pn)):
            terms = E2[:, None] * S2 / (p * pb)[:, None]
            v = terms.mean(0) - dd ** 2
            info = vA / (v / R ** 2)
            cost = (T_EV[ename] + T_HIST) / T_AN
            row[f'{pname} | {ename}'] = dict(info=info.tolist(), fom=(info / cost).tolist(),
                                             rel_se=(terms.std(0) / np.sqrt(len(pb)) / v).tolist())
            print(f'{uname:32s} | {pname:22s} | {ename:20s} info median {np.median(info):8.1f}  FOM(perfect lineage) '
                  f'{np.median(info / cost):7.1f}  (v rel se {np.median(terms.std(0) / np.sqrt(len(pb)) / v):.2f})', flush=True)
    out[uname] = row
json.dump(out, open('_rva_practical.json', 'w'), indent=1)
