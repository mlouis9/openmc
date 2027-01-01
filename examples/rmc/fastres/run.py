"""RMC with the fast residual: a generation without long rays, lanes, difference term or cone.

    R_x = sum_n [a_s L_s,x + a_f L_f,x + B_x,n] / sum_n f_n

L are first-flight constants of the frozen field (constants.py), B the bank's expected-value path tally and f the production.
The scattering residual is evaluated at states drawn from a table of its magnitude (fastres.c); the fission residual, flat in
every region, follows from the constants. Flights, exact cancellation, balancing and comb are production's.

    python3 run.py --field DIR --xs XS --tables T.npz --constants C.npz --out OUT.json
        [--states 12000] [--lines 16] [--dirs 512] [--bank 100000] [--inactive 20] [--active 100] [--seed 1]
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parent / 'snapfield')]
import fastres as fr                                      # noqa: E402
import constants                                          # noqa: E402
import first_flight as ff                                 # noqa: E402
import proposal                                           # noqa: E402

CPP = os.environ.get('RMC_RESPONSES', 'U235:f,U235:a,U238:f,U238:a,flux').split(',')


class States:
    """The scattering residual's injection from an adaptive proposal (proposal.py)."""

    def __init__(self, F, a, rng):
        self.F, self.M, self.M2 = F, a.lines, a.dirs
        if a.proposal and Path(a.proposal).exists():
            self.G, self.T = proposal.load(a.proposal)
        else:
            self.G, self.T = proposal.build(F, a.lines, a.dirs, rng)
            if a.proposal:
                proposal.save(a.proposal, self.G, self.T)
        self.h = float(F.cell.V.sum()) / (F.cell.npins * F.cell.p ** 2)    # the height of the cell: the volumes contain it

    def __call__(self, n, a, b, rng):
        i, q, f = self.T.draw(n, rng)
        X, E, O = self.G.state(self.T.m[i], q, rng)
        r = self.F(X, E, O, a=a, b=b, M=self.M, M2=self.M2, seed=int(rng.integers(1 << 40)))[:, 0]
        return dict(r=np.c_[X, (rng.random(n) - 0.5) * self.h], u=O, E=E, w=r * E * f / n, tag=np.zeros(n, np.int32))


class Births:
    """The fission residual (a_s P_s + a_f P_f) / k - b_f Q_f, flat in every region and bin."""

    def __init__(self, F, C):
        c = F.cell
        rep, _ = c.representatives()
        self.c, self.reg = c, C['reg']
        at = np.searchsorted(F.reps, self.reg)
        self.Q = F._keep['qf'][:, at].T.astype(float)     # [reps, bins]
        self.P = C['births'].astype(float)                # [tag, reps, bins]
        self.V, self.de, self.e = C['V'], np.diff(F.e), F.e
        o = np.argsort(rep, kind='stable')
        o = o[c.mat[o] > 0]
        self.members = np.split(o, np.searchsorted(rep[o], self.reg)[1:])
        self.h = c.p / c.nl
        # a region of the fuel: a ring's part of a mesh cell, its radii, the cell's centre from the pin's axis, that axis, and the angles the
        # cell subtends
        for k in ('r0', 'r1', 't0', 't1', 'xc', 'yc', 'px', 'py'):
            setattr(self, k, np.zeros(c.R))
        rr = np.r_[0.0, c.rr]
        b, j = np.nonzero(c.fuel >= 0)
        g, (px, py) = c.fuel[b, j], c.centre(b)
        x, y = (b % c.N[0] + 0.5) * self.h - 0.5 * c.L[0] - px, (b // c.N[0] + 0.5) * self.h - 0.5 * c.L[1] - py
        t = np.arctan2(y, x)
        d = np.array([(np.arctan2(y + s * self.h / 2, x + u * self.h / 2) - t + np.pi) % (2 * np.pi) - np.pi for s in (-1, 1) for u in (-1, 1)])
        self.r0[g], self.r1[g], self.xc[g], self.yc[g], self.px[g], self.py[g] = rr[j], rr[j + 1], x, y, px, py
        self.t0[g], self.t1[g] = t + d.min(0), t + d.max(0)

    def __call__(self, n, a, bf, k, rng):
        r = ((a[0] * self.P[0] + a[1] * self.P[1]) / k - bf * self.Q) * self.de * self.V[:, None]
        p = np.abs(r).ravel()
        cs = np.cumsum(p)
        W = cs[-1]
        i = np.minimum(np.searchsorted(cs, (rng.random() + np.arange(n)) / n * W, side='right'), p.size - 1)
        q, j = np.divmod(i, r.shape[1])
        X, c = np.empty((n, 2)), self.c
        reg = np.empty(n, int)
        for k_, m in enumerate(self.members):
            s = np.flatnonzero(q == k_)
            if s.size:
                v = c.V[m]
                reg[s] = m[np.searchsorted(np.cumsum(v), rng.random(s.size) * v.sum(), side='right').clip(0, m.size - 1)]
        todo = np.arange(n)
        while todo.size:                                  # uniform in the ring's part of the mesh cell
            g = reg[todo]
            r_ = np.sqrt(self.r0[g] ** 2 + rng.random(todo.size) * (self.r1[g] ** 2 - self.r0[g] ** 2))
            t_ = self.t0[g] + rng.random(todo.size) * (self.t1[g] - self.t0[g])
            x, y = r_ * np.cos(t_), r_ * np.sin(t_)
            ok = (np.abs(x - self.xc[g]) < 0.5 * self.h) & (np.abs(y - self.yc[g]) < 0.5 * self.h)
            X[todo[ok]] = np.c_[x + self.px[g], y + self.py[g]][ok]
            todo = todo[~ok]
        if hasattr(c, 'layout'):                          # back into the problem: the other quarters are its mirror images
            X = np.abs(X)
        E = self.e[j] + rng.random(n) * self.de[j]
        mu, ph = 2 * rng.random(n) - 1, 2 * np.pi * rng.random(n)
        s = np.sqrt(1 - mu * mu)
        return dict(r=np.c_[X, 2 * rng.random(n) - 1], u=np.c_[s * np.cos(ph), s * np.sin(ph), mu], E=E, w=np.sign(r.ravel()[i]) * W / n, tag=np.ones(n, np.int32)), float(W)


def by_pin(c, y):
    """A quantity of the classes of cell c (axis 1: the moderator and the fuel of every orbit of pins) for every single pin, in the order
    moderator, fuel of pin 0; fuel, moderator of pin 1; ...: first_flight.law then returns fuel, moderator of pin after pin."""
    n = c.npins
    out = np.zeros(y.shape[:1] + (2 * n,) + y.shape[2:])
    at = {(o, int(m > 0)): k for k, (o, m) in enumerate(zip(c.cls_orbit, c.cls_mat))}
    for p in range(n):
        o = c.orbit[p]
        for fuel in (0, 1):
            if (o, fuel) in at:
                out[:, 2 * p + (fuel if p == 0 else 1 - fuel)] = y[:, at[o, fuel]] / c.mult[o]
    return out


def law_file(C, F, ob, path):
    """balance.py's law from the constants, on bands ob whose edges are among those of the constants. Returns it and the emission of the
    classes in its order."""
    if not np.allclose(C['ob'][np.minimum(np.searchsorted(C['ob'] * (1 - 1e-9), ob, side='right') - 1, C['ob'].size - 1)], ob, rtol=1e-6):
        raise SystemExit('bands: the edges are not among those of the constants')
    i = np.searchsorted(C['ob'] * (1 - 1e-9), ob, side='right') - 1
    T = by_pin(F.cell, np.add.reduceat(C['T'], i[:-1], axis=2))
    S = by_pin(F.cell, constants.emission_bands(F, ob).sum(1)[None])[0]
    A = ff.law(T, by_pin(F.cell, C['Xc']), S, by_pin(F.cell, C['Fc'][None])[0], F.k, F.k)
    np.savez(path, C=A, C_se=np.zeros(A.shape[1]), k0=F.k, P_B=np.nan, A_B=np.nan, E_EDGES=ob, k_field=F.k)
    return A, S


def law_test(st, law, ob, a, rng):
    """The scattering residual's nets per band and class over several sets of states against the law, without flights."""
    import balance
    G, h = law.shape[1], ob.size
    s = []
    for i in range(a.law_test):
        p = st(a.states, (1.0, 1.0), 1.0, rng)
        s.append(np.bincount(balance.of_sites(p, ob), p['w'], G))
        if i % 10 == 9 or i == a.law_test - 1:
            y = np.array(s)
            m, se = y.mean(0) - law[0], y.std(0, ddof=1) / len(y) ** 0.5
            ok = (se > 0) & (np.arange(G) % h < h - 1)
            z = np.where(ok, m / np.where(se > 0, se, 1), 0)
            w = np.argsort(-np.abs(z))[:4]
            print(f'  {i + 1} sets: chi2 per cell {np.mean(z[ok] ** 2):.2f}, by class', [round(float(np.mean(z[c * h:(c + 1) * h][ok[c * h:(c + 1) * h]] ** 2)), 1) if ok[c * h:(c + 1) * h].any() else None for c in range(G // h)],
                  'largest:', ', '.join(f"{('fuel', 'rest')[c // h % 2]} of pin {c // h // 2} {ob[c % h]:.2g}-{ob[c % h + 1]:.2g} eV {m[c]:+.1e} +- {se[c]:.0e}" for c in w), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ('field', 'xs', 'tables', 'constants', 'out'):
        ap.add_argument('--' + k, required=True)
    ap.add_argument('--fuel-comp', default=os.environ.get('RMC_FUEL_COMP'), help='json {nuclide: atoms / b cm} of the fuel')
    ap.add_argument('--states', type=int, default=24000, help='per pin')
    ap.add_argument('--births', type=int, default=1000, help='per pin')
    ap.add_argument('--lines', type=int, default=24)
    ap.add_argument('--dirs', type=int, default=768)
    ap.add_argument('--tau', type=float, default=4.0)
    ap.add_argument('--proposal', help='file of the proposal; built if missing')
    ap.add_argument('--bank', type=int, default=100000, help='particles per pin')
    ap.add_argument('--inactive', type=int, default=20)
    ap.add_argument('--active', type=int, default=100)
    ap.add_argument('--balance', default='comb,child,inj')
    ap.add_argument('--bands', type=int, nargs=2, default=[24, 24], help='lethargy bands of the balance: injection, children')
    ap.add_argument('--x2', type=float, nargs=4, default=[6, 9, 32, 40], help='two-collision cancellation: s_max, d_max, group, groups per decade')
    ap.add_argument('--x2-period', type=int, default=2, help='reweight on one generation in every period (0: never)')
    ap.add_argument('--k-fixed', type=float, help='the eigenvalue of the iteration held at this value (for the sensitivities of the rates to it)')
    ap.add_argument('--damping', type=float, default=0.1, help='the population is scaled by f ** -damping: the amplitude a - b of the field then follows\n'
                    'the production averaged over 1 / damping generations and not its noise, which returns some 45 |a_s - b_s| of weight')
    ap.add_argument('--law-test', type=int, help='only compare the residual of so many sets of states with the law')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--seed-offset', type=int, default=0)
    a = ap.parse_args()
    os.environ['RMC_RESPONSES'] = ','.join(CPP)
    if a.fuel_comp:
        os.environ['RMC_FUEL_COMP'] = str(Path(a.fuel_comp).resolve())
    import balance as balmod
    import cancellation as canc
    import driver
    import pipeline
    import problems
    import responses as resp
    import stage8
    import openmc.lib
    import openmc.lib.rmc as rmc

    t0 = time.perf_counter()
    C = dict(np.load(a.constants))
    F = fr.Fast(a.tables, a.field, a.xs, fr.composition(a.fuel_comp), tau=a.tau, unit='production', factors=(C['ob'], C['factors'], C['k']))
    s_ = 1.0 / F.k                                        # tables and constants per unit production
    for q in ('T', 'R', 'X', 'L', 'births'):
        C[q] = C[q] * s_
    of = F.cell.cls[C['reg']][:, None] == np.arange(F.cell.cls_mat.size)     # production and births by class
    C['Xc'], C['Fc'] = (C['R'][:, 0] * C['V']) @ of, F.Vc @ (F._keep['qf'].T.astype(float) @ np.diff(F.e))
    kF = F.k
    for q in ('states', 'births', 'bank'):
        setattr(a, q, getattr(a, q) * F.cell.npins)
    out = Path(a.out).resolve()
    rng = np.random.default_rng(a.seed + a.seed_offset)
    st = States(F, a, rng)
    bi = Births(F, C)
    law, S = law_file(C, F, ff.band_edges(a.bands[0]), str(out) + '.law.npz')
    spec = problems.lattice_spec()
    if spec:
        c_ = F.cell
        rc = np.zeros(c_.R0, int)
        rc[c_.parent] = 2 * c_.pin + (c_.mat == 0)
        balmod.set_lattice(problems.PITCH, spec[0], rc)
    if a.law_test:
        law_test(st, law, ff.band_edges(a.bands[0]), a, rng)
        return
    nm = [str(x) for x in C['names']]
    rep, _ = F.cell.representatives()
    fuel = np.flatnonzero(F.cell.mat > 0)
    own, to = np.unique(F.cell.parent[fuel], return_inverse=True)         # the field's fuel regions (the tallies'), and the one of every ring's piece
    Lr = {x: np.array([np.bincount(to, C['R'][t, nm.index(x)][np.searchsorted(C['reg'], rep[fuel])] * F.cell.V[fuel]) for t in (0, 1)]) for x in nm}      # [tag, regions]
    print(f'tables {F.k:.6f}, root mean square residual weight {st.T.W:.4f}, constants X {C["X"]} L {C["L"]}, setup {time.perf_counter() - t0:.0f} s', flush=True)
    model, mesh = problems.lattice() if spec else problems.graphite_pincell()
    rd = Path(a.field)
    with pipeline.ce_session(model, mesh, out.parent / (out.stem + '_work')):
        rmc.field_load(rd / 'rmc_field.h5', rd / 'rmc_lifts.h5', rd / 'rmc_volumes.h5')
        c_ = F.cell
        if spec:
            my, mx = spec[0].shape
            rmc.fast_lattice_setup((0.0, mx * c_.p, 0.0, my * c_.p, -1.0, 1.0), float(c_.rr[-1]), (mx * c_.nl, my * c_.nl), (mx, my))
        else:
            rmc.fast_pin_setup((-c_.P / 2, c_.P / 2, -c_.P / 2, c_.P / 2, -1.0, 1.0), (0.0, 0.0, float(c_.rr[-1])), (c_.n, c_.n))
        rmc.set_flight_systematic(True)
        rmc.set_flight_path_tally(True, 2, 0.5)
        resp.setup(rmc, [m.id for m in problems.lattice_materials()[1:] if m.id in openmc.lib.materials] if spec else problems.MAT_FUEL)
        RF = rmc.field_n_regions()
        X2 = stage8.Stage8Backend._two_collision_g
        be = SimpleNamespace(rmc=rmc, x2_s_max=a.x2[0], x2_d_max=a.x2[1], x2_group=int(a.x2[2]), x2_per_decade=a.x2[3], x2_label=True, x2_order='fsr', _x2prev=None, info={},
                             _canc_active=True)
        zone = np.zeros(RF, int)
        zone[c_.parent] = c_.pin                          # fission groups within one pin
        grouped = canc.GroupedFissionCancellation(rmc, SimpleNamespace(zone=zone))
        bal = balmod.Balance(rmc, a.balance.split(','), str(out) + '.law.npz', 1.0, a.bands[1]) if a.balance else None
        amp, k = (1.0, 1.0), kF
        bank = canc.with_records(driver.OpenMCBackend.empty())
        rows, tm, gate = [], np.zeros(6), []
        hist = []                                         # production and loss of every generation
        for n in range(a.inactive + a.active):
            if n == a.inactive:
                tm[:] = 0
            t = [time.perf_counter()]
            b = (1.0, kF / k)
            sc = st(a.states, amp, b[0], rng)
            fi, Wf = bi(a.births, amp, b[1], k, rng)
            Ws = float(np.abs(sc['w']).sum())
            inj = driver.OpenMCBackend.concat(sc, fi) if hasattr(driver.OpenMCBackend, 'concat') else {q: np.concatenate([sc[q], fi[q]]) for q in sc}
            if bal is not None:
                inj, bi_ = bal.injection(inj, amp, k)
                if n >= a.inactive and bi_ is not None and 'e' in bi_:
                    gate.append(bi_['e'])
            inj = canc.with_records(inj)
            t.append(time.perf_counter())
            m = len(bank['w'])
            if m:
                gid, goff, gmem = grouped.groups(bank, rng)
                bb = rmc.Bank(**{q: bank[q] for q in ('r', 'u', 'E', 'w', 'tag')})
                o, stt, aux = rmc.propagate_aux(bb, a.bank, k, seed=int(rng.integers(1 << 40)), children=True)
                ch = o.arrays()
                o.free(); bb.free()
                t.append(time.perf_counter())
                be._canc_active = a.x2_period > 0 and n % a.x2_period == 0
                if be._canc_active:
                    ch, _ = grouped(bank, ch, aux, gid, goff, gmem, a.bank, k)
                ch = canc.child_records(ch, aux)
                ch = X2(be, bank, ch, aux, int(rng.integers(1 << 40)))
                if bal is not None:
                    ch, _ = bal.children(ch)
                B = np.asarray(aux['region_nf_ev'], float)[own] + np.asarray(aux['region_nf_comp'], float)[own]
                Bx = np.asarray(rmc.response_tallies(RF)[0], float)[own].T
                PB, AB = float(B.sum()), stt['absorption'] - stt['multiplied']
            else:
                t.append(time.perf_counter())
                ch = {q: v[:0] for q, v in inj.items()}
                B, Bx, PB, AB = np.zeros(own.size), np.zeros((len(CPP), own.size)), 0.0, 0.0
            t.append(time.perf_counter())
            f = amp[0] * C['X'][0] + amp[1] * C['X'][1] + PB
            loss = amp[0] * C['L'][0] + amp[1] * C['L'][1] + AB
            if os.environ.get('RMC_FAST_CHECK') and m:
                print('    check: collision production', stt['nu_fission'], 'path', PB, 'net loss', AB, 'bank net', bank['w'].sum(), 'absorption', stt['absorption'], 'mult', stt['multiplied'], 'children net', ch['w'].sum(), 'inj', inj['w'].sum(), 'nf regions', np.asarray(aux['region_nu_fission']).sum(), np.asarray(aux['region_nf_ev']).sum(), flush=True)
            # the eigenvalue of the next generation: the balance of the second half of all so far, so that the start is forgotten and the
            # noise falls; rates respond to an error of it in first order (about half of it for U-238 capture)
            hist.append((f, loss))
            h_ = np.array(hist[-max(len(hist) // 2, min(len(hist), 10)):])
            k1 = a.k_fixed or h_[:, 0].sum() / h_[:, 1].sum()
            tal = {'nf': amp[0] * Lr['nf'][0] + amp[1] * Lr['nf'][1] + B}
            for x, v in zip(CPP, Bx):
                tal[x] = amp[0] * Lr[x][0] + amp[1] * Lr[x][1] + v
            g = f ** a.damping
            s_s, s_f = 1.0 / g, k / (k1 * g)
            keys = [q for q in inj if q in ch]
            cand = {q: np.concatenate([inj[q], ch[q]]) for q in keys}
            cand['w'] = cand['w'] * np.where(cand['tag'] == 1, s_f, s_s)
            if bal is not None:
                cand = bal.order(cand)
            Wc = float(np.abs(cand['w']).sum())
            bank = driver.OpenMCBackend.resample(cand, a.bank, int(rng.integers(1 << 40)))
            t.append(time.perf_counter())
            rows.append(dict(f=f, loss=loss, k=k1, k_used=k, a_s=amp[0], Ws=Ws, Wf=Wf, W=Wc, PB=PB, **{x: v for x, v in tal.items()}))
            amp, k = (b[0] * s_s, b[1] * s_f), k1
            t = np.diff(t)
            tm[:len(t)] += t
            if n < 5 or n % 10 == 9:
                print(f'  {n + 1:4d}  k {k1:.5f}  f {f:.5f}  a_s {amp[0]:.5f}  W_s {Ws:.4f}  W_f {Wf:.4f}  bank {Wc:.4f} ({len(cand["w"])})   residual, flights, cancel, rest (s): {np.round(t, 2)}', flush=True)
        act = rows[a.inactive:]
        fsum = np.array([r['f'] for r in act])
        k = fsum.sum() / sum(r['loss'] for r in act)      # the estimate is that of the active generations
        res = dict(args={q: v for q, v in vars(a).items()}, k=float(k), k_field=kF, time=(tm / a.active).tolist(), f=[r['f'] for r in rows], W=[r['W'] for r in rows], Ws=[r['Ws'] for r in rows],
                   Wf=[r['Wf'] for r in rows], a_s=[r['a_s'] for r in rows], loss_k=[r['k'] for r in rows], fuel=own.tolist())
        g_ = np.array(gate)                               # the sampled residual less its law: pool.py pools it over replicas
        gs = dict(gate=g_.mean(0), gate_var=g_.var(0, ddof=1) / len(g_), gate_sum_var=g_.sum(1).var(ddof=1) / len(g_), gate_edges=ff.band_edges(a.bands[0])) if len(g_) > 1 else {}
        pin = np.zeros(RF, int)
        pin[c_.parent] = c_.pin
        np.savez(str(out).replace('.json', '') + '.npz', pin=pin[own], **gs, f=np.array(res['f']), inactive=a.inactive, k=k, k_gen=np.array([r['k_used'] for r in rows]), loss=np.array([r['loss'] for r in rows]), W=np.array([r['W'] for r in rows]), time=tm[:4].sum() / a.active, **{x: np.array([r[x] for r in rows], np.float32) for x in ('nf', *CPP)})
        out.write_text(json.dumps(res))
        T = tm.sum() / a.active
        if len(gate) > 10:
            # gate: the sampled residual's nets per band and material against the law of the constants (balancing would hide a difference)
            e_ = np.array(gate)
            Ts = 0.0
            if C['T_se'].shape[2] == S.shape[1]:
                n_ = 2 * F.cell.npins
                Ts = ff.law(by_pin(F.cell, C['T_se'] * s_), np.zeros((2, n_)), np.zeros_like(S), np.zeros(n_), F.k, F.k)[1]
            sd = np.hypot(e_.std(0, ddof=1) / len(e_) ** 0.5, Ts)              # with the law's own error
            ok = e_.std(0) > 0
            z = e_.mean(0)[ok] / sd[ok]
            print(f'gate: residual against its law, {ok.sum()} cells: chi2 per cell {np.mean(z ** 2):.2f}, largest |z| {np.abs(z).max():.1f}, sum {e_.mean(0).sum():+.2e} +- {e_.sum(1).std(ddof=1) / len(e_) ** 0.5:.1e}')
        print(f'k {k:.6f}; {T:.2f} s per generation {np.round(tm / a.active, 2)}')
        for x in ('nf', *CPP):
            y = np.array([r[x].sum() for r in act]) / fsum.mean()
            y = y - (y.mean()) * fsum / fsum.mean()
            v = []
            for g in (1, 5, 10, 20):
                z = y[:len(y) // g * g].reshape(-1, g).mean(1)
                v.append(z.var(ddof=1) * g)
            R = np.array([r[x].sum() for r in act]).sum() / fsum.sum()
            print(f'  {x:8s} {R:.6g}  relative variance per generation x s, batches of 1, 5, 10, 20: ', ' '.join(f'{q / R ** 2 * T:.2e}' for q in v))


if __name__ == '__main__':
    main()
