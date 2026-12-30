"""One-generation identity of the frozen field and its scattering residual, without any iteration.

With births b = K_f T Q / k and the emission E = Q + d of the chains they start, d = r + K_s T d, so for every response
    <sigma_j, T Q> + int r_s H_j = int Q_f H_j ,
H_j(z) the response of the complete history that starts in z (its fission births end it), r_s the injected scattering
residual at unit amplitudes, Q_f the field's own fission emission. The fission residual cancels. The right side is
OpenMC's own collision physics from a known source; the left side is what production injects plus the first flights of the
field that production tallies (lanes, difference term, cone and current parts). No amplitude, eigenvalue, cancellation,
comb or balancing enters, so a deviation belongs to the residual or to the first-flight tallies.

Inside a production run (any field and options; one process is one independent sample of the shared lane flux):
    RMC_LAB=identity_gate IG=GENERATIONS,HISTORIES_FROM_QF,HISTORIES_FROM_RS_PER_GENERATION,OUT.npz IG_FIELD=<field directory> [RMC_RESPONSES=...] bash production/run_lat.sh NAME ...
IG_DUMP=PREFIX also writes the injected particles of every generation (PREFIX_<generation>.npz).
Then: python3 gates/identity_gate.py OUT_1.npz OUT_2.npz ...   (at least two processes)
"""
import os
import sys
import time

import numpy as np

KIND = {'f': 0, 'c': 1}


def _source(rmc, backend, rng, n):
    """n equally likely particles of the field's fission emission, weights summing to its volume integral."""
    V = np.asarray(backend.lr.V, float)
    edges = np.array(rmc.field_groups())
    fu = np.asarray(backend.ray_qoi.regions)
    fine = np.asarray(_source.fine, float)
    Em = np.sqrt(np.maximum(fine[:-1], 1e-5) * fine[1:])
    dE = np.diff(fine)
    q = np.array([rmc.field_evaluate(np.full(Em.size, r), Em, 'f') for r in fu]) * 4 * np.pi * dE    # [fuel, bins] per volume
    m = (q * V[fu][:, None]).sum(0)
    p = m / m.sum()
    j = np.searchsorted(np.cumsum(p), (np.arange(n) + rng.random(n)) / n * (1 - 1e-15))
    j = np.minimum(j, p.size - 1)
    rng.shuffle(j)
    R, H = _source.R, _source.H
    rho, th = R * np.sqrt(rng.random(n)), 2 * np.pi * rng.random(n)
    r = np.c_[rho * np.cos(th), rho * np.sin(th), H * (2 * rng.random(n) - 1)]
    reg = np.asarray(rmc.field_locate(r))
    pos = np.full(V.size, -1)
    pos[fu] = np.arange(fu.size)
    mu, ph = 2 * rng.random(n) - 1, 2 * np.pi * rng.random(n)
    s = np.sqrt(1 - mu * mu)
    w = V[fu].sum() * q[pos[reg], j] / p[j] / n
    return dict(r=r, u=np.c_[s * np.cos(ph), s * np.sin(ph), mu], E=fine[j] + rng.random(n) * dE[j], w=w,
                tag=np.ones(n, np.int32)), float(m.sum())


def run(backend, state, cfg):
    import h5py
    from driver import seed_of
    G, NF, NH, out = os.environ['IG'].split(',')
    G, NF, NH = int(G), int(NF), int(NH)
    rmc, rq, lr = backend.rmc, backend.ray_qoi, backend.lr
    with h5py.File(os.path.join(os.environ['IG_FIELD'], 'rmc_lifts.h5')) as f:
        _source.fine = f['fine_edges'][()]
    _source.R, _source.H = 0.4096, 1.0
    k = float(backend.k_mg_field)
    a = b = (1.0, 1.0)
    info = getattr(rq, 'resp', None)
    labels = list(info.info['labels']) if info is not None else []
    # history tallies: the capture QOI, then every fission or absorption response's parts
    nucs, kinds = ['U238', '-', '-'], [1, 2, 3]
    for l in labels:
        n_ = l.split(':')[0]
        if l == 'flux' or '@' in l:
            continue
        for kd in ((0,) if l.endswith(':f') else (0, 1)):
            if (n_, kd) not in list(zip(nucs, kinds)):
                nucs.append(n_); kinds.append(kd)
    rq.reset = -1
    R = len(lr.V)
    fu = np.asarray(rq.regions)
    HS, HF, WS, t0 = [], [], [], time.perf_counter()
    def save():
        # a checkpoint and the result: the lane flux and every tally so far
        s = rq.summary()
        lane = s.get('lane', s)
        Ll, Dl = (np.asarray(s[q] if q in s else lane[q], float) for q in ('Ll_gen', 'Dl_gen'))
        d = dict(k=k, nucs=nucs, kinds=kinds, HS=np.array(HS), HF=np.array(HF), WS=np.array(WS), fuel=fu, Ll=Ll, Dl=Dl, Q0=Q0,
                 t=time.perf_counter() - t0, labels=labels)
        if info is not None:
            rs = s['resp']
            d.update(rL=np.asarray(rs['L_gen'], float), rD=np.asarray(rs['D_gen'], float),
                     dens=np.array([_dens(info, l) for l in labels]))
        np.savez_compressed(out + '.part.npz', **d)
        os.replace(out + '.part.npz', out)

    core = lambda c: {q: np.ascontiguousarray(c[q]) for q in ('r', 'u', 'E', 'w', 'tag')}
    rng = np.random.default_rng(seed_of(cfg.seed, 0, 'ig') % (2 ** 63))
    nf = max(NF // max(G, 1), 1)
    for g in range(G):
        c = None
        for t in ('s', 'f'):
            x = backend.residual(t, cfg.N[t], a, b, k, seed_of(cfg.seed, g, 'ig_res_' + t))
            c = x if t == 's' else c
        backend._bank_tally = np.zeros(R)
        backend._bank_tally_all = None
        backend._bank_pin = None
        backend._abk = (a, b, k)
        backend.tally(a, 1.0, seed_of(cfg.seed, g, 'ig_tally') % (2 ** 31))
        sel = np.asarray(c['tag']) == 0
        c = {q: np.asarray(v)[sel] for q, v in c.items() if np.ndim(v) and len(v) == len(sel)}
        rmc.atlas_set(nucs, kinds)
        for lst, bk in ((HS, core(c)), (HF, None)):
            Q0 = None
            if bk is None:
                bk, Q0 = _source(rmc, backend, rng, nf)
            rmc.atlas_get(True)
            B = rmc.Bank(**bk)
            o, st, _ = rmc.propagate_aux(B, len(bk['w']) if Q0 is not None else min(NH, len(bk['w'])), k, seed=seed_of(cfg.seed, g, 'ig_h' + ('s' if Q0 is None else 'f')) % (2 ** 63),
                                         children=False, region_tally=False, history=True)
            o.free(); B.free()
            lst.append(rmc.atlas_get(True))
        if os.environ.get('IG_DUMP'):         # the injected particles themselves: region, energy, weight, cosines
            np.savez(f"{os.environ['IG_DUMP']}_{g}.npz", r=np.asarray(rmc.field_locate(c['r'])), E=c['E'], w=c['w'], u=c['u'], x=c['r'], org=c.get('org', 0))
        WS.append((len(c['w']), np.abs(c['w']).sum(), c['w'].sum()))
        rmc.atlas_set([], [])
        if g < 3 or (g + 1) % 20 == 0:
            print(f'  identity gate: {g + 1}/{G}, |r_s| {WS[-1][1]:.3f} net {WS[-1][2]:+.4f}, {time.perf_counter() - t0:.0f} s', flush=True)
        if (g + 1) % 50 == 0 or g + 1 == G:
            save()
    print(f'  identity gate: written {out}', flush=True)


def _dens(info, l):
    import openmc.lib
    if l == 'flux':
        return 1.0
    m = openmc.lib.materials[int(info.info['mat_id'])]
    return dict(zip(m.nuclides, m.densities))[l.split(':')[0]]


def values(p):
    """Per process: {response: (first flights, histories from r_s, histories from Q_f)}, whole fuel."""
    d = np.load(p, allow_pickle=True)
    fu = d['fuel']
    ix = {(str(n), int(q)): i for i, (n, q) in enumerate(zip(d['nucs'], d['kinds']))}
    hs, hf = d['HS'][:, :, fu].sum(2).mean(0), d['HF'][:, :, fu].sum(2).mean(0)
    o = {'U238:c': (d['Ll'].sum(1).mean() + d['Dl'].sum(1).mean(), hs[ix[('U238', 1)]], hf[ix[('U238', 1)]])}
    for i, l in enumerate(str(v) for v in d['labels']):
        if l == 'flux' or '@' in l:
            continue
        n, q = l.split(':')
        j = [ix[(n, 0)]] + ([ix[(n, 1)]] if q == 'a' else [])
        o[l] = ((d['rL'][:, :, i].sum(1).mean() + d['rD'][:, :, i].sum(1).mean()) * float(d['dens'][i]), hs[j].sum(), hf[j].sum())
    nfs = d['HF'][:, ix[('-', 2)]].sum(1).mean()
    return o, nfs, d['WS'].mean(0)


def main():
    V = [values(p) for p in sys.argv[1:]]
    n = len(V)
    print(f'{n} processes; |r_s| {np.mean([v[2][1] for v in V]):.4f}, net {np.mean([v[2][2] for v in V]):+.5f}, '
          f'{np.mean([v[2][0] for v in V]):.0f} particles per generation')
    print('response   first flights  histories(r_s)   histories(Q_f)      left/right - 1        sd   correction needed    delivered')
    for l in V[0][0]:
        X = np.array([v[0][l] for v in V])
        m = X.mean(0)
        e = X[:, 0] + X[:, 1] - X[:, 2]
        se = e.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
        print(f'{l:9s} {m[0]:13.7g} {m[1]:+14.5g} {m[2]:16.7g}   {100 * e.mean() / m[2]:+9.4f}% +- {100 * se / m[2]:.4f}  {e.mean() / se:+6.1f}   '
              f'{100 * (m[2] - m[0]) / m[2]:+9.4f}%     {m[1] / (m[2] - m[0]):8.3f}')


if __name__ == '__main__':
    main()
