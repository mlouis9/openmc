"""General two-collision exact cancellation (any nuclides, any materials, all
energies) on a netted bank snapshot. The bank's particles are the
grandparents (directional records); they are flown twice; candidates are the
elastic grandchildren whose two flights are shorter than s_max and d_max.
usage: python tc2_gate.py SNAP R GROUP S_MAX D_MAX N_BANK CAND_FRAC OUT [WORK]
N_BANK: grandparents used (random subset, weights rescaled); CAND_FRAC:
fraction of eligible candidates reweighted (for capacity runs; the gate
needs 1)."""
import sys, os, time, json
import numpy as np
os.environ.setdefault('RMC_BAND_VARIANT', 'precise')
sys.path.insert(0, __import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), '..'))
import fine_lifts as fl, pipeline, band_field as bfm, cancellation as canc
import openmc.lib.rmc as rmc

snap, R, GS = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
SMAX, DMAX, NB, CF = float(sys.argv[4]), float(sys.argv[5]), int(sys.argv[6]), float(sys.argv[7])
OUT = os.path.abspath(sys.argv[8])
WORK = sys.argv[9] if len(sys.argv) > 9 else '/home/claude/vwork/pincell'
EMIN = 1e-5
S = __import__('os').getcwd() + '/'
if os.environ.get('PROD_FIELD'):
    # the production problem's field files (as gates/x2_bench.py)
    w, files, _ = fl.fine_lift_files(WORK, [200, 200, 200, 200, 200, 4000, 800, 200])
    files['lifts'] = '/home/claude/vwork/lab/relift/lifts_sweep10.h5'
else:
    w, files0, _ = fl.fine_lift_files(WORK, bfm.FINE)
    files = bfm.band_files(files0, 128, 16)
z = np.load(snap)
rng = np.random.default_rng(3)
n0 = len(z['o_w'])
sel = rng.choice(n0, min(NB, n0), replace=False)
bank = dict(r=z['o_r'][sel], u=z['o_u'][sel], E=z['o_E'][sel], w=z['o_w'][sel] * n0 / len(sel),
            tag=z['o_tag'][sel].astype(np.int32))
k = 0.642


def fly(b, seed):
    B = rmc.Bank(r=b['r'], u=b['u'], E=b['E'], w=b['w'], tag=b['tag'].astype(np.int32))
    o, st, aux = rmc.propagate_aux(B, len(b['w']), k, seed=seed, children=True, region_tally=False)
    ch = o.arrays(); o.free(); B.free()
    return ch, aux


with pipeline.ce_session(w.model, w.mesh, S + f'tc2_{GS}'):
    rmc.field_load(files['field'], files['lifts'], files['volumes'])
    if os.environ.get('FAST_PIN'):
        # the production pin-cell tracer (analytic record paths and optical depths)
        rmc.fast_pin_setup([-0.63, 0.63, -0.63, 0.63, -1.0, 1.0], [0.0, 0.0, 0.4096], (12, 12))
    rep = canc.Representation(rmc, files, w.mesh)
    # groups of grandparents: energy decade, zone, position
    reg = np.maximum(rmc.field_locate(bank['r']), 0)
    ORD = os.environ.get('TC2_ORDER', 'default')
    ekey = np.floor(np.log10(bank['E']) * (int(os.environ.get('TC2_PER_DECADE', '0')) or (10 if ORD in ('fine', 'fine_inter') else 2)))
    order = np.lexsort((rng.random(len(sel)), np.round(bank['r'][:, 1], 2), np.round(bank['r'][:, 0], 2),
                        rep.zone[reg], ekey))
    if ORD in ('inter', 'fine_inter'):
        # sign-balanced groups: within each (energy, zone) cell, the
        # positive and the negative records each in position order,
        # merged by cumulative |w| so that neighbours have opposite signs
        cell = ekey * 1000 + rep.zone[reg]
        out = []
        cs = cell[order]
        bounds = np.flatnonzero(np.diff(cs)) + 1
        for blk in np.split(order, bounds):
            pos, neg = blk[bank['w'][blk] > 0], blk[bank['w'][blk] <= 0]
            tp = np.cumsum(np.abs(bank['w'][pos])) / max(np.abs(bank['w'][pos]).sum(), 1e-300)
            tn = np.cumsum(np.abs(bank['w'][neg])) / max(np.abs(bank['w'][neg]).sum(), 1e-300)
            t = np.concatenate([tp, tn]); idx = np.concatenate([pos, neg])
            out.append(idx[np.argsort(t, kind='stable')])
        order = np.concatenate(out)
    print('order', ORD, flush=True)
    gid = np.empty(len(sel), dtype=np.int64)
    gid[order] = np.arange(len(sel)) // GS
    ng = gid.max() + 1
    members_of = [order[g * GS:(g + 1) * GS] for g in range(ng)]
    nb = rep.n_bins()
    D, O, stats = [], [], []
    for i in range(R):
        c1, a1 = fly(bank, 1000 + 31 * i)
        e1 = (a1['mt'] == 2) & (a1['path'] < SMAX) & (a1['E_in'] > EMIN) & (c1['tag'] == 0)
        kids = {kk: v[e1] for kk, v in c1.items()}
        gp = a1['parent'][e1]
        n1 = a1['nuclide'][e1]
        c2, a2 = fly(kids, 2000 + 31 * i)
        p2 = a2['parent']
        e2 = (a2['mt'] == 2) & (a2['path'] < DMAX) & (c2['tag'] == 0)
        # all grandchildren (eligible or not) of the whole second flight, and
        # every child of the first flight: the denominators of eligibility
        W_all2 = float(np.abs(c2['w']).sum())
        cand = np.flatnonzero(e2)
        if CF < 1:
            cand_w = cand[rng.random(cand.size) < CF]
        else:
            cand_w = cand
        g_of = gid[gp[p2[cand_w]]]
        lens = np.array([len(members_of[g]) for g in g_of], dtype=np.int64)
        off = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
        mem = np.concatenate([members_of[g] for g in g_of]) if len(g_of) else np.zeros(0, np.int64)
        regc = rmc.field_locate(c2['r'][cand_w])
        import ctypes
        if os.environ.get('LAB') == '1':
            yl = np.ascontiguousarray(kids['r'][p2[cand_w]] + a2['path'][cand_w][:, None] * kids['u'][p2[cand_w]],
                                      dtype=np.float64).ravel()
            rmc._dll.openmc_rmc_two_collision_set_labels(ctypes.c_int64(yl.size), yl.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
        else:
            rmc._dll.openmc_rmc_two_collision_set_labels(ctypes.c_int64(0), None)
        t0 = time.time()
        num, den = rmc.two_collision_sums_g(c2['r'][cand_w], c2['E'][cand_w], c2['u'][cand_w],
                                            n1[p2[cand_w]], a2['nuclide'][cand_w], regc, off, mem,
                                            bank, SMAX, DMAX, EMIN)
        dt = time.time() - t0
        ok = den > 0
        wg = c2['w'].copy()
        wg[cand_w[ok]] = np.abs(c2['w'][cand_w[ok]]) * num[ok] / den[ok]
        info = dict(children1=int(len(c1['w'])), elig1_W=float(np.abs(c1['w'][e1]).sum() / np.abs(c1['w']).sum()),
                    grandchildren=int(len(c2['w'])), cand=int(cand.size), reweighted=int(ok.sum()),
                    zero_den=int((~ok).sum()), W_all2=W_all2,
                    W_cand=float(np.abs(c2['w'][cand]).sum()),
                    W_ord=float(np.abs(c2['w'][cand_w]).sum()), W_grp=float(np.abs(wg[cand_w]).sum()),
                    time=dt, per_eval_us=1e6 * dt / max(len(mem), 1))
        key = rep.bins(dict(r=c2['r'][cand_w], u=c2['u'][cand_w], E=c2['E'][cand_w],
                            tag=np.zeros(cand_w.size, dtype=np.int32)))
        kk = key >= 0
        ob = np.bincount(key[kk], weights=c2['w'][cand_w][kk], minlength=nb)
        gb = np.bincount(key[kk], weights=wg[cand_w][kk], minlength=nb)
        info['W_bin'] = float(np.abs(ob).sum())
        O.append(ob); D.append(gb - ob)
        stats.append(info)
        print(json.dumps(info), flush=True)
    D, O = np.array(D), np.array(O)
    res = {kk: float(np.mean([s[kk] for s in stats])) for kk in stats[0]}
    if R > 1:
        live = np.abs(O).sum(0) > 0
        md, sd = D[:, live].mean(0), D[:, live].std(0, ddof=1) / np.sqrt(R)
        zz = md / np.where(sd > 0, sd, np.inf)
        tot = D.sum(1)
        res.update(mean_z2=float(np.mean(zz ** 2)), expected_z2=float((R - 1) / (R - 3)) if R > 3 else None,
                   total_diff=float(tot.mean()), total_diff_se=float(tot.std(ddof=1) / np.sqrt(R)),
                   total=float(O.sum(1).mean()))
    res.update(group=GS, s_max=SMAX, d_max=DMAX, n_bank=len(sel), cand_frac=CF)
    print('GATE', json.dumps(res), flush=True)
    json.dump(dict(res=res, stats=stats), open(OUT, 'w'), indent=1)
