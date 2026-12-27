"""Direct replicas of the controlled estimator (no importance-sampling identity): fresh states from the
practical proposals, residuals at M = 16 with the table control, scores = mean of K histories per state
(standing in for a lineage with K-fold reduced history noise), with and without the control. The replica
variance is compared with the identity's prediction from the main sample."""
import os, sys, json, time
os.environ.setdefault('OMP_NUM_THREADS', '2')
import numpy as np, lab2d as l2, rmc_vs_analog as rv
import rva_ceiling_lib as cl

NREP, NPER, K, M = (int(v) for v in os.environ.get('REP', '30,4000,64,16').split(','))
NT = rv.NT
L, B, a, R, vA, F0, cc2, c4, imp, prep, adj = cl.setup()
ns, ne = L.NS, L.grid.n
z = np.load('_dual_tables_23824.npz'); D2 = z['D2']
imp_ad = adj['imp']
# proposal tables on (shell, bin): pilot |r| table x cell defect (control L=0), and the noise-aware version
Pt = prep['P_CC2'].reshape(ns, ne); Pt = Pt / Pt.sum()
q0 = np.abs(cc2['qs'][:, :, 0]) * L.area[:, None] + 1e-30            # the broad table of the main sample
Pb = q0 * np.sqrt(imp + 1e-12 * imp.max()); Pb /= Pb.sum()
Pn0 = 0.7 * Pt + 0.3 * Pb                                            # defensive, as in rva_practical
Pd = Pn0 * np.sqrt(np.maximum(D2[1], 0)); Pd /= Pd.sum()
# noise-aware m2 per (shell, 34-group) from the main sample (fixed before the replicas are drawn)
st0, pb0, _, _, r1, r2 = cl.sample(L, B, cc2, 'CC2', 40000, imp, adj)
vc0 = np.load('_ceil_CC2_40000.npz')['vc']
E20 = np.maximum(r1 * r2, 0) + vc0 / M
gi = np.minimum(np.arange(ne) // 36, 33)
key0 = (st0['cell'] // ne) * 34 + gi[st0['cell'] % ne]
m2 = np.bincount(key0, E20, minlength=ns * 34) / np.maximum(np.bincount(key0, minlength=ns * 34), 1)
Pn = np.sqrt(np.maximum(m2.reshape(ns, 34)[:, gi], 0)) * np.sqrt(np.maximum(D2[1], 0)) * L.area[:, None]
Pn /= Pn.sum()
Ptd = 0.8 * Pd + 0.2 * Pn0
props = {'table x defect': Ptd.ravel(), 'noise-aware x defect': (0.8 * Pn + 0.2 * Ptd).ravel()}
dwr = json.load(open('_rva_dwr.json'))
out = {}
for pname, P in props.items():
    est = {k: [] for k in ('plain', 'controlled', 'plain depth-first', 'controlled depth-first')}
    t0 = time.time()
    for rep in range(NREP):
        st = B.states_from_table(P, NPER, seed=90000 + rep + (0 if pname.startswith('table') else 5000))
        pb = st['dens']
        l2.LIB.set_strat(1)
        A = L.residuals([cc2], st, M, c4, seed=4000 + rep)
        rh = A['ctrl'][:, 0]
        Ys = np.zeros((NPER, NT)); Y1 = None
        for k in range(K):
            y, _ = B.corrections(st, 200000 + 1000 * rep + k); Ys += y
            if k == 0:
                Y1 = y.copy()
        Ys /= K
        u = imp_ad[:, st['cell'] // ne, st['cell'] % ne].T
        w = (rh / pb)[:, None]
        est['plain'].append((w * Ys).mean(0)); est['controlled'].append((w * (Ys - u)).mean(0))
        est['plain depth-first'].append((w * Y1).mean(0)); est['controlled depth-first'].append((w * (Y1 - u)).mean(0))
    print(f'{pname}: {NREP} replicas in {time.time() - t0:.0f} s', flush=True)
    row = {}
    for k, v in est.items():
        v = np.array(v)
        var1 = v.var(0, ddof=1) * NPER                                  # per-state variance
        info = vA / (var1 / R ** 2)
        row[k] = dict(info=info.tolist(), mean=(v.mean(0) / R).tolist(), se=(v.std(0, ddof=1) / np.sqrt(len(v)) / R).tolist())
        print(f'  {k:24s} per-state information median {np.median(info):8.1f}  rings {np.round(info, 1)}', flush=True)
    out[pname] = row
json.dump(out, open(os.environ.get('OUT', '_rva_replica2.json'), 'w'), indent=1)
