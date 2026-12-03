"""Gate of the one-collision kernel with fission births as smooth parents
(table -2: the exact emission law chi(E | E_in) of the fissioning nuclide),
mixed in groups with placed particles (flat in a tenth-decade energy bin):
births of signed weight and placed particles of the opposite sign are flown,
and the elastic children are reweighted over groups of both kinds. The
binned difference between the reweighted and the analog children must
vanish in expectation.

    RMC_PITCH=3.0 RMC_MESH_N=28 python birth_gate.py FIELD_DIR R GROUP D_MAX OUT
"""
import sys, os, time, json
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import pipeline, problems
import openmc.lib.rmc as rmc

FD, R, GS, DMAX, OUT = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]), os.path.abspath(sys.argv[5])
EMIN, K, RF, Z = 1e-5, 1.126, 0.4096, 1.0
model, mesh = problems.graphite_pincell()


def iso(n, rng):
    mu = 2 * rng.random(n) - 1
    ph = 2 * np.pi * rng.random(n)
    st = np.sqrt(1 - mu ** 2)
    return np.column_stack([st * np.cos(ph), st * np.sin(ph), mu])


def in_fuel(n, rng):
    rr = RF * np.sqrt(rng.random(n))
    ph = 2 * np.pi * rng.random(n)
    return np.column_stack([rr * np.cos(ph), rr * np.sin(ph), -Z + 2 * Z * rng.random(n)])


with pipeline.ce_session(model, mesh, os.path.abspath('birth_gate_session')):
    rmc.field_load(f'{FD}/rmc_field.h5', f'{FD}/rmc_lifts.h5', f'{FD}/rmc_volumes.h5')
    D, O, stats = [], [], []
    for i in range(R):
        rng = np.random.default_rng(300 + 7919 * i)
        # fission births: thermal neutrons in the fuel, one flight each
        n0 = 200000
        B = rmc.Bank(r=in_fuel(n0, rng), u=iso(n0, rng), E=np.full(n0, 0.0253), w=np.ones(n0),
                     tag=np.zeros(n0, np.int32))
        o, st, aux = rmc.propagate_aux(B, n0, K, seed=9000 + 17 * i, children=True, region_tally=False)
        ch = o.arrays(); o.free(); B.free()
        b = np.flatnonzero(ch['tag'] == 1)
        nb = b.size
        sgn = np.where(rng.random(nb) < 0.5, 1.0, -1.0)
        births = dict(r=ch['r'][b], u=ch['u'][b], E=ch['E'][b], w=sgn * np.abs(ch['w'][b]),
                      E_f=aux['E_in'][b], nuc_f=aux['nuclide'][b].astype(np.int32))
        # placed particles of the opposite mean sign, flat in tenth decades
        MODE = os.environ.get('GATE_MODE', 'both')
        if MODE == 'births':
            npl = 0
        npl = nb if MODE != 'births' else 0
        ip = np.arange(nb) if os.environ.get('GATE_PAIR') else rng.integers(0, nb, npl)
        # bins independent of the births' sampled energies
        lo = 10 ** (np.floor(10 * (np.log10(1.5e6) + 0.35 * rng.standard_normal(npl))) / 10)
        hi = lo * 10 ** 0.1
        if os.environ.get('GATE_MODE') == 'bw':
            lo = 10 ** (np.floor(np.log10(births['E'][ip])) - 1)
            hi = lo * 100
        placed = dict(r=(births['r'][ip].copy() if os.environ.get('GATE_SAME') else in_fuel(npl, rng)), u=iso(npl, rng), E=lo + (hi - lo) * rng.random(npl),
                      w=-np.abs(births['w'][ip]) * np.where(rng.random(npl) < 0.7, 1.0, -1.0))
        if MODE == 'placed':
            keep = np.zeros(nb, bool)
            births = {k_: v[keep] for k_, v in births.items()}
            nb = 0
        n = nb + npl
        P = dict(r=np.vstack([births['r'], placed['r']]), u=np.vstack([births['u'], placed['u']]),
                 E=np.r_[births['E'], placed['E']], w=np.r_[births['w'], placed['w']])
        table = np.r_[np.full(nb, -2, np.int32), np.full(npl, -1, np.int32)]
        E_lo = np.r_[np.zeros(nb), lo]
        E_hi = np.r_[np.full(nb, 3e7), hi]
        dens_g, grid_g = np.zeros(1), None
        if MODE == 'iid':
            # placed particles with a signed table law per region (pk 2):
            # bins drawn independently from |c_rj| / |c_r|, sign of the bin
            grid_g = np.logspace(4, 7.3, 41)
            Rn = rmc.field_n_regions()
            cl = rng.random((Rn, 40)) * np.exp(-((np.log10(np.sqrt(grid_g[1:] * grid_g[:-1])) - 6.2) / 0.5) ** 2)[None, :]
            cl *= np.where(rng.random((Rn, 40)) < 0.25, 1.0, -1.0)
            regp = np.maximum(rmc.field_locate(P['r'][nb:]), 0)
            al = np.abs(cl); ar = al.sum(1)
            cdf = np.cumsum(al[regp], axis=1) / ar[regp][:, None]
            jj = np.minimum((cdf < rng.random(npl)[:, None]).sum(1), 39)
            P['E'][nb:] = grid_g[jj] + rng.random(npl) * (grid_g[jj + 1] - grid_g[jj])
            P['w'][nb:] = np.sign(cl[regp, jj]) * np.abs(P['w'][nb:])
            table[nb:] = 1
            E_lo[nb:], E_hi[nb:] = grid_g[0], grid_g[-1]
            D_ = cl / ar[:, None] / np.diff(grid_g)[None, :]
            dens_g = np.stack([np.zeros_like(D_), D_])
        if MODE == 'narrow2':
            # control: the births replaced by placed particles flat over 1/40 decade
            wl = 10 ** (np.floor(40 * np.log10(births['E'])) / 40)
            wh = wl * 10 ** 0.025
            P['E'][:nb] = wl + (wh - wl) * rng.random(nb)
            table[:nb] = -1
            E_lo[:nb], E_hi[:nb] = wl, wh
        if MODE == 'wide':
            # control: the births replaced by placed particles flat over two decades
            wl = 10 ** (np.floor(np.log10(births['E'])) - 1)
            wh = wl * 100
            Ew = wl + (wh - wl) * rng.random(nb)
            P['E'][:nb] = Ew
            table[:nb] = -1
            E_lo[:nb], E_hi[:nb] = wl, wh
        E_f = np.r_[births['E_f'], np.zeros(npl)]
        nuc_f = np.r_[births['nuc_f'], np.full(npl, -1, np.int32)]
        B = rmc.Bank(r=P['r'], u=P['u'], E=P['E'], w=P['w'], tag=np.zeros(n, np.int32))
        o, st, aux = rmc.propagate_aux(B, n, K, seed=5000 + 31 * i, children=True, region_tally=False)
        c2 = o.arrays(); o.free(); B.free()
        par = aux['parent']
        cand = np.flatnonzero((aux['mt'] == 2) & (aux['E_in'] > EMIN) & (aux['path'] < DMAX) & (c2['tag'] == 0))
        reg = np.maximum(rmc.field_locate(P['r']), 0)
        # the sort key of a smooth-law member must not depend on its own
        # sampled energy: placed particles sort by their bin, births by an
        # independent draw (lognormal about 1.5 MeV), never by their energy
        key = np.floor(10 * np.log10(np.maximum(E_lo, 1e-5)))
        if nb:
            key[:nb] = np.floor(10 * (np.log10(1.5e6) + 0.35 * rng.standard_normal(nb)))
        if MODE == 'iid':
            key[nb:] = np.floor(10 * (np.log10(1.5e6) + 0.35 * rng.standard_normal(npl)))
        order = np.lexsort((rng.random(n), key, reg))
        if os.environ.get('GATE_PAIR'):
            order = np.column_stack([np.arange(nb), nb + np.arange(nb)]).ravel()
        gid = np.empty(n, np.int64)
        gid[order] = np.arange(n) // GS
        ng = (n + GS - 1) // GS
        offs = np.minimum(np.arange(ng + 1) * GS, n).astype(np.int64)
        g = gid[par[cand]]
        coff = np.r_[0, np.cumsum(offs[g + 1] - offs[g])].astype(np.int64)
        cmem = np.concatenate([order[offs[x]:offs[x + 1]] for x in g]).astype(np.int64)
        lw = dict(r=P['r'], w=np.where(table == 1, np.abs(P['w']), P['w']), E_lo=E_lo, E_hi=E_hi, table=table, region=reg,
                  imu=np.full(n, -1, np.int32), iph=np.zeros(n, np.int32), E_f=E_f, nuc_f=nuc_f)
        regc = rmc.field_locate(c2['r'][cand])
        yl = P['r'][par[cand]] + aux['path'][cand][:, None] * P['u'][par[cand]]
        rmc.two_collision_set_labels(yl)
        t0 = time.time()
        num, den = rmc.ock_sums(c2['r'][cand], c2['E'][cand], c2['u'][cand], aux['nuclide'][cand], regc,
                                coff, cmem, lw, 1, 1, dens_g, DMAX, EMIN, grid=grid_g)
        dt = time.time() - t0
        if os.environ.get('GATE_DIAG'):
            sel_ = (np.arange(n) < nb) if (nb > 0 and npl > 0) else (np.arange(n) % 2 == 0)
            lw2 = dict(lw); lw2['w'] = np.abs(P['w']) * sel_
            nb_, db_ = rmc.ock_sums(c2['r'][cand], c2['E'][cand], c2['u'][cand], aux['nuclide'][cand], regc,
                                    coff, cmem, lw2, 1, 1, dens_g, DMAX, EMIN, grid=grid_g)
            frac = np.where(den > 0, nb_ / np.where(den > 0, den, 1), 0)
            fb_ = sel_[par[cand]]
            print('DIAG assigned births', float((np.abs(c2['w'][cand]) * frac).sum()),
                  'actual births', float(np.abs(c2['w'][cand])[fb_].sum()), flush=True)
            # by nuclide of the candidate's collision
            for nu_ in np.unique(aux['nuclide'][cand]):
                s_ = aux['nuclide'][cand] == nu_
                print('   nuc', int(nu_), 'assigned', float((np.abs(c2['w'][cand]) * frac)[s_].sum()),
                      'actual', float(np.abs(c2['w'][cand])[fb_ & s_].sum()), 'n', int(s_.sum()), flush=True)
        rmc.two_collision_set_labels(None)
        ok = den > 0
        wg = c2['w'].copy()
        wg[cand[ok]] = np.abs(c2['w'][cand[ok]]) * num[ok] / den[ok]
        fb = par[cand] < nb
        info = dict(births=nb, placed=npl, cand=int(cand.size), cand_births=int(fb.sum()),
                    zero_den=int((~ok).sum()), zero_den_births=int((~ok & fb).sum()),
                    W_cand=float(np.abs(c2['w'][cand]).sum()), W_grp=float(np.abs(wg[cand]).sum()),
                    net_cand=float(c2['w'][cand].sum()), time=dt)
        # bins: candidate region x 40 log-energy bins
        eb = np.clip(((np.log10(c2['E'][cand]) + 5) * 40 / 12.3).astype(int), 0, 39)
        key = np.maximum(regc, 0) * 40 + eb
        nbin = (int(reg.max()) + 200) * 40
        info['diff_births'] = float((wg[cand] - c2['w'][cand])[fb].sum())
        info['diff_placed'] = float((wg[cand] - c2['w'][cand])[~fb].sum())
        O.append(np.bincount(key, weights=c2['w'][cand], minlength=nbin))
        D.append(np.bincount(key, weights=wg[cand], minlength=nbin) - O[-1])
        stats.append(info)
        print(json.dumps(info), flush=True)
    m = min(len(x) for x in D)
    D, O = np.array([x[:m] for x in D]), np.array([x[:m] for x in O])
    res = {kk: float(np.mean([s[kk] for s in stats])) for kk in stats[0]}
    live = (np.abs(O) > 0).sum(0) >= R
    md, sd = D[:, live].mean(0), D[:, live].std(0, ddof=1) / np.sqrt(R)
    zz = md / np.where(sd > 0, sd, np.inf)
    tot = D.sum(1)
    res.update(bins=int(live.sum()), mean_z2=float(np.mean(zz ** 2)), expected_z2=float((R - 1) / (R - 3)),
               max_abs_z=float(np.abs(zz).max()), total_diff=float(tot.mean()),
               total_diff_se=float(tot.std(ddof=1) / np.sqrt(R)), total=float(O.sum(1).mean()), group=GS)
    print('GATE', json.dumps(res), flush=True)
    json.dump(dict(res=res, stats=stats), open(OUT, 'w'), indent=1)
