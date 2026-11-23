"""Gate of the one-collision kernel with image labels for placed particles
(uniform in their region, flat in their energy bin, isotropic): the T3 data
term's signed cell amplitudes are placed afresh every repetition, flown, and
the elastic children reweighted over groups of placed parents.

    python placed_gate.py R GROUP D_MAX OUT
"""
import sys, os, time, json
import numpy as np
sys.path.insert(0, __import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), '..'))
import h5py
import fine_lifts as fl, pipeline, band_field as bfm, cancellation as canc, long_ray as lrm, data_term as dtm
import openmc.lib.rmc as rmc

R, GS, DMAX, OUT = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), os.path.abspath(sys.argv[4])
WORK = '/home/claude/vwork/e2e/noinel'
S = __import__('os').getcwd() + '/'
w, files0, _ = fl.fine_lift_files(WORK, bfm.FINE)
files = bfm.band_files(files0, 128, 16)
with h5py.File(files['field']) as f:
    k = float(f.attrs['k_mg'])
EMIN = 1e-5
with pipeline.ce_session(w.model, w.mesh, S + f'placed_gate_{GS}'):
    rmc.field_load(files['field'], files['lifts'], files['volumes'])
    ctx = bfm.setup(rmc, files, 128, 16)
    rep = canc.Representation(rmc, files, w.mesh)
    lr = lrm.LongRayResidual(rmc, rep, files, files0, ctx, 128, 16)
    em = dtm.emission(lr.dk, lr.Phi_F, lr.off, lr.region_mat, lr.n_sub, lr.nF)
    T3 = em['el']
    nb = rep.n_bins()
    D, O, stats = [], [], []
    for i in range(R):
        rng = np.random.default_rng(100 + 7919 * i)
        p = lr._place(T3, 40000, lr.sub, 0, rng)
        n = len(p['w'])
        B = rmc.Bank(r=p['r'], u=p['u'], E=p['E'], w=p['w'], tag=p['tag'])
        o, st, aux = rmc.propagate_aux(B, n, k, seed=5000 + 31 * i, children=True, region_tally=False)
        ch = o.arrays(); o.free(); B.free()
        par = aux['parent']
        cand = np.flatnonzero((aux['mt'] == 2) & (aux['E_in'] > EMIN) & (aux['path'] < DMAX) & (ch['tag'] == 0))
        reg = np.maximum(rmc.field_locate(p['r']), 0)
        order = np.lexsort((rng.random(n), reg, np.floor(np.log10(np.maximum(p['pElo'], 1e-6)) * 10)))
        gid = np.empty(n, np.int64)
        gid[order] = np.arange(n) // GS
        ng = (n + GS - 1) // GS
        offs = np.minimum(np.arange(ng + 1) * GS, n).astype(np.int64)
        g = gid[par[cand]]
        coff = np.r_[0, np.cumsum(offs[g + 1] - offs[g])].astype(np.int64)
        cmem = np.concatenate([order[offs[x]:offs[x + 1]] for x in g]).astype(np.int64)
        lw = dict(r=p['r'], w=p['w'], E_lo=p['pElo'], E_hi=p['pEhi'], table=np.full(n, -1, np.int32),
                  region=reg, imu=np.full(n, -1, np.int32), iph=np.zeros(n, np.int32))
        regc = rmc.field_locate(ch['r'][cand])
        yl = p['r'][par[cand]] + aux['path'][cand][:, None] * p['u'][par[cand]]
        rmc.two_collision_set_labels(yl)
        t0 = time.time()
        num, den = rmc.ock_sums(ch['r'][cand], ch['E'][cand], ch['u'][cand], aux['nuclide'][cand], regc,
                                coff, cmem, lw, 1, 1, np.zeros(1), DMAX, EMIN)
        dt = time.time() - t0
        rmc.two_collision_set_labels(None)
        ok = den > 0
        wg = ch['w'].copy()
        wg[cand[ok]] = np.abs(ch['w'][cand[ok]]) * num[ok] / den[ok]
        info = dict(placed=n, W_placed=float(np.abs(p['w']).sum()), cand=int(cand.size),
                    zero_den=int((~ok).sum()), W_cand=float(np.abs(ch['w'][cand]).sum()),
                    W_grp=float(np.abs(wg[cand]).sum()), time=dt)
        key = rep.bins(dict(r=ch['r'][cand], u=ch['u'][cand], E=ch['E'][cand], tag=np.zeros(cand.size, dtype=np.int32)))
        kk = key >= 0
        O.append(np.bincount(key[kk], weights=ch['w'][cand][kk], minlength=nb))
        D.append(np.bincount(key[kk], weights=wg[cand][kk], minlength=nb) - O[-1])
        stats.append(info)
        print(json.dumps(info), flush=True)
    D, O = np.array(D), np.array(O)
    res = {kk: float(np.mean([s[kk] for s in stats])) for kk in stats[0]}
    live = np.abs(O).sum(0) > 0
    md, sd = D[:, live].mean(0), D[:, live].std(0, ddof=1) / np.sqrt(R)
    zz = md / np.where(sd > 0, sd, np.inf)
    tot = D.sum(1)
    res.update(mean_z2=float(np.mean(zz ** 2)), expected_z2=float((R - 1) / (R - 3)),
               total_diff=float(tot.mean()), total_diff_se=float(tot.std(ddof=1) / np.sqrt(R)),
               total=float(O.sum(1).mean()), group=GS)
    print('GATE', json.dumps(res), flush=True)
    json.dump(dict(res=res, stats=stats), open(OUT, 'w'), indent=1)
