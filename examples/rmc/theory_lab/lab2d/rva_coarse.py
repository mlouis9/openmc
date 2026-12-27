"""Does a coarse control reproduce production's regional result? Production's exact injection control used an
importance on about 84 coarse cells and kept 0.89-0.97 of each region's variance. Here the adjoint march's
importance is averaged over coarse cells (material x 6 energy bands; 7 radial classes x 6 bands) and compared with
the fine control, against the true importance (32 + 32 histories per state), table x defect proposal."""
import os, json
os.environ.setdefault('OMP_NUM_THREADS', '2')
import numpy as np, lab2d as l2, rmc_vs_analog as rv
import rva_ceiling_lib as cl

NS = 40000; NT = rv.NT
L, B, a, R, vA, F0, cc2, c4, imp, prep, adj = cl.setup()
ns, ne = L.NS, L.grid.n
D2 = np.load('_dual_tables_23824.npz')['D2']
st, pb, h1, G, r1, r2 = cl.sample(L, B, cc2, 'CC2', NS, imp, adj)
vc = np.load(f'_ceil_CC2_{NS}.npz')['vc']
y = np.load('_ytrue_CC2.npz'); Ya, Yb = y['Ya'], y['Yb']
r2nf = np.maximum(r1 * r2, 0); rbar = 0.5 * (r1 + r2)
cell = st['cell']; sh = cell // ne; eb = cell % ne
ptab = 0.7 * prep['P_CC2'][cell] / (L.area[sh] * 4 * np.pi) + 0.3 * pb
Dc = np.sqrt(np.maximum(D2[1][sh, eb], 0)); pD = ptab * Dc / (ptab * Dc / pb).mean(); pD = 0.8 * pD + 0.2 * ptab
band = np.clip(np.searchsorted(l2.PROD_GE, L.grid.E) - 1, 0, 5)
rmid = 0.5 * (L.rin + L.rs)
rclass7 = np.where(L.mat == 0, np.where(rmid < 0.7 * L.RF, 0, 1), np.clip(np.digitize(rmid, [L.RF + 0.1, L.RF + 0.3, 0.9, 1.3]) + 2, 2, 6))
imp_ad = adj['imp']


def coarse(cls):
    out = np.zeros_like(imp_ad)
    w = L.area[:, None] * np.ones(ne)[None]
    for c in np.unique(cls):
        for b in range(6):
            m = (cls[:, None] == c) & (band[None, :] == b)
            for j in range(NT):
                out[j][m] = (imp_ad[j][m] * w[m]).sum() / w[m].sum()
    return out


uv = {'none': np.zeros_like(G), 'coarse: material x 6 bands': coarse(L.mat)[:, sh, eb].T,
      'coarse: 7 radial x 6 bands': coarse(rclass7)[:, sh, eb].T, 'fine: adjoint march': imp_ad[:, sh, eb].T}
out = {}
for uname, u in uv.items():
    dd = ((rbar / pb)[:, None] * (0.5 * (Ya + Yb) - u)).mean(0)
    S2 = (Ya - u) * (Yb - u)
    row = {}
    for ename, E2 in (('noise-free', r2nf), ('M=16 table control', r2nf + vc / 16)):
        for pname, p in (('table', ptab), ('table x defect', pD)):
            v = (E2[:, None] * S2 / (p * pb)[:, None]).mean(0) - dd ** 2
            info = vA / (v / R ** 2)
            row[f'{pname} | {ename}'] = info.tolist()
            print(f'{uname:28s} | {pname:15s} | {ename:20s} info median {np.median(info):8.1f}', flush=True)
    out[uname] = row
json.dump(out, open('_rva_coarse.json', 'w'), indent=1)
