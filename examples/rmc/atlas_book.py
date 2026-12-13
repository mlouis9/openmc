"""Martingale booking of the production estimator with the atlas importance (patch 0102).

With RMC_ATLAS_BOOK set (to an output path) a stage8 run builds the atlas birth table in its
own session, gives every particle an identity, and at the fixed points of each generation
from RMC_ATLAS_BOOK_FROM on books the population's importance sum M = sum_i w_i X(z_i) for
the atlas responses, with two independent whole-history realizations X1, X2 per particle
(gates/atlas.py, collision estimator). The bank's own flights are scored by the atlas (B).
The increments of one generation are

    inj     M(injection)
    flight  B + M(children) - M(bank)        (children as the production returns them)
    cancel  M(after cancellation) - M(injection) - M(children)
    scale   M(after normalization) - M(after cancellation)
    comb    M(combed) - M(after normalization)

and their products I1 I2 over the two realizations give each increment's variance free of
the importance's own noise. Diagnostic only: it changes no particle, but costs about two
collision-estimated histories per new particle."""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'gates'))


class AtlasBook:
    def __init__(self, rmc, problems, k, out, start, births=300, keep=None, R=2, backend=None):
        import atlas as at
        self.at, self.rmc = at, rmc
        t0 = time.perf_counter()
        self.tab, self.fl = at.tables_in_session(rmc, problems, k, births=births, mode=1)
        resp, self.P = at.responses(self.tab)
        names = [n for n, _, _ in resp]
        if keep:
            sel = [i for i, n in enumerate(names) if any(n.startswith(p) for p in keep)]
        else:
            sel = list(range(len(names)))
        self.names = [names[i] for i in sel]
        self.Acoef = np.stack([resp[i][1] for i in sel])
        self.Rj = np.array([resp[i][2] for i in sel])
        self.out, self.start, self.R, self.backend = out, int(start), max(2, int(R) // 2 * 2), backend
        self.X = {}                 # aid -> row index in the store
        self.store1, self.store2 = [], []
        self.next_aid = 0
        self.rows = []
        self.cur = None
        self.rng = np.random.default_rng(4242)
        print(f'  atlas book: tables {time.perf_counter() - t0:.0f} s, lambda {self.tab["lam"]:.4f}, '
              f'{len(self.names)} responses', flush=True)

    # identities -------------------------------------------------------------
    def tag(self, pop):
        pop = dict(pop)
        n = len(pop['w'])
        pop['aid'] = np.arange(self.next_aid, self.next_aid + n, dtype=np.int64)
        self.next_aid += n
        return pop

    def _rel(self, Xk):
        return (np.einsum('jkq,mkq->mj', self.Acoef, Xk) -
                self.Rj[None, :] * Xk[:, 0, :].sum(1)[:, None]) / (self.Rj * self.P)

    def _realize(self, pop):
        """X1, X2 [n, J] for every particle of pop (new identities flown now)."""
        aid = pop['aid']
        new = np.array([a not in self.X for a in aid.tolist()], bool)
        if new.any():
            ia = np.flatnonzero(new)
            # one flight per distinct identity
            ua, first = np.unique(aid[ia], return_index=True)
            src = ia[first]
            Tb, lam = self.tab['Tb'], float(self.tab['lam'])
            # two independent halves of R realizations each give the products
            Xs = [np.zeros((len(src), len(self.names)), np.float32) for _ in range(2)]
            for rp in range(self.R):
                A, par, q, w = self.fl.fly_raw(np.asarray(pop['r'])[src], np.asarray(pop['u'])[src],
                                               np.asarray(pop['E'])[src], self.rng.integers(1 << 40))
                Bm = np.zeros((len(src), len(self.tab['fuel'])))
                np.add.at(Bm, (par, q), w / lam)
                Xs[rp % 2] += (self._rel(A + np.einsum('kiq,mq->mki', Tb, Bm)) / (self.R // 2)).astype(np.float32)
            base = sum(len(x) for x in self.store1)
            self.store1.append(Xs[0])
            self.store2.append(Xs[1])
            for j, a in enumerate(ua.tolist()):
                self.X[a] = base + j
        idx = np.array([self.X[a] for a in aid.tolist()], np.int64)
        S1 = np.concatenate(self.store1) if len(self.store1) > 1 else self.store1[0]
        S2 = np.concatenate(self.store2) if len(self.store2) > 1 else self.store2[0]
        self.store1, self.store2 = [S1], [S2]
        return S1[idx], S2[idx]

    def M(self, pop):
        if len(pop['w']) == 0:
            return np.zeros((2, len(self.names)))
        X1, X2 = self._realize(pop)
        w = np.asarray(pop['w'], float)
        return np.stack([w @ X1, w @ X2])

    # generation hooks -------------------------------------------------------
    def active(self, n):
        return self.start <= n <= int(os.environ.get('RMC_ATLAS_BOOK_TO', '1000000000'))

    def begin(self, n, cand, bank):
        self.cur = dict(n=n)
        if 'aid' not in bank:
            bank = self.tag(bank)
        cand = self.tag(cand)
        if self.active(n):
            t0 = time.perf_counter()
            self.cur['bank'] = self.M(bank)
            self.cur['inj'] = self.M(cand)
            self.cur['t'] = time.perf_counter() - t0
        self.rmc.atlas_mode(0)
        self.rmc.atlas_get(True)
        return cand, bank

    def flights(self, n, children):
        """After the bank's flights: their atlas scores (expected value, one flight each)."""
        Bk = self.rmc.atlas_get(True)[:, self.tab['fuel']]
        children = self.tag(children)
        if self.active(n):
            t0 = time.perf_counter()
            Bj = self._rel(Bk[None])[0]
            self.cur['B'] = np.stack([Bj, Bj])
            self.cur['children'] = self.M(children)
            wan = getattr(self.backend, '_w_an_last', None)
            if wan is not None and len(wan) == len(children['w']):
                self.cur['children_an'] = self.M(dict(children, w=np.asarray(wan)))
            else:
                self.cur['children_an'] = self.cur['children'] * np.nan
            self.cur['t'] += time.perf_counter() - t0
        return children

    def point(self, n, name, pop):
        if self.active(n):
            t0 = time.perf_counter()
            self.cur[name] = self.M(pop)
            self.cur['t'] += time.perf_counter() - t0

    def end(self, n, combed):
        if not self.active(n):
            self._gc(combed)
            return
        c = self.cur
        inc = dict(inj=c['inj'], flight=c['B'] + c['children'] - c['bank'],
                   cancel=c['cancelled'] - c['inj'] - c['children'],
                   scale=c['scaled'] - c['cancelled'], comb=c['combed'] - c['scaled'],
                   flight_an=c['B'] + c['children_an'] - c['bank'], rw=c['children'] - c['children_an'])
        self.rows.append(dict(n=n, **{k: v for k, v in inc.items()}, M_bank=c['bank'], B=c['B'][0], t=c['t']))
        self._gc(combed)
        self.save()
        print(f'  atlas book gen {n}: {c["t"]:.0f} s', flush=True)

    def _gc(self, combed):
        """Keep only the realizations of the identities that survive into the next bank."""
        if not self.store1:
            self.X = {}
            return
        keep = np.unique(combed['aid'])
        keep = keep[np.array([a in self.X for a in keep.tolist()], bool)]
        S1, S2 = self.store1[0], self.store2[0]
        idx = np.array([self.X[a] for a in keep.tolist()], np.int64)
        self.store1, self.store2 = [S1[idx]], [S2[idx]]
        self.X = {a: i for i, a in enumerate(keep.tolist())}

    def save(self):
        sv = dict(names=np.array(self.names), R=self.Rj, n=np.array([r['n'] for r in self.rows]))
        for key in ('inj', 'flight', 'cancel', 'scale', 'comb', 'M_bank', 'flight_an', 'rw'):
            sv[key] = np.stack([r[key] for r in self.rows])      # [gen, 2, J]
        sv['B'] = np.stack([r['B'] for r in self.rows])
        sv['t'] = np.array([r['t'] for r in self.rows])
        np.savez(self.out, **sv)


class BankBook:
    """End and block correction of the bank tally (patch 0102). The bank's tally obeys
    sum_n B_n = sum_n inc_n + M_0 - M_N exactly, with M the bank's importance; for slow
    responses M is large and persistent, so a run of N generations carries a boundary term
    (M_0 - M_N) / N whose variance falls only as 1/N^2 but dominates at production lengths.
    This books M-hat = sum_b w_b mean_r X_r(z_b) (R whole-history realizations, exact in
    expectation) of the bank at the start of generation FROM and every EVERY generations
    after, and the bank's own atlas scores B_n every generation from FROM, so that block and
    whole-run means of B can be compared with their corrected forms (B - M_start + M_end)."""

    def __init__(self, rmc, problems, k, out, start, every, R=8, births=300, keep=None, mode=1):
        import atlas as at
        self.at, self.rmc = at, rmc
        self.tab, self.fl = at.tables_in_session(rmc, problems, k, births=births, mode=mode)
        resp, self.P = at.responses(self.tab)
        names = [n for n, _, _ in resp]
        sel = [i for i, n in enumerate(names) if any(n.startswith(p) for p in keep)] if keep else list(range(len(names)))
        self.names = [names[i] for i in sel]
        self.Acoef = np.stack([resp[i][1] for i in sel])
        self.Rj = np.array([resp[i][2] for i in sel])
        self.out, self.start, self.every, self.R = out, int(start), int(every), int(R)
        self.marks, self.B, self.Bn = [], [], []
        self.rng = np.random.default_rng(777)
        print(f'  bank book: lambda {self.tab["lam"]:.4f}, {len(self.names)} responses, marks every '
              f'{self.every} from {self.start}, R {self.R}', flush=True)

    def _rel(self, Xk):
        return (np.einsum('jkq,mkq->mj', self.Acoef, Xk) -
                self.Rj[None, :] * Xk[:, 0, :].sum(1)[:, None]) / (self.Rj * self.P)

    def _num(self, Xk):
        """Numerator part (the response's own rate over R_j P) and the production (over P):
        rel = num - prod."""
        return np.concatenate([np.einsum('jkq,mkq->mj', self.Acoef, Xk) / (self.Rj * self.P),
                               Xk[:, 0, :].sum(1)[:, None] / self.P], axis=1)

    def before_flights(self, n):
        if n >= self.start:
            self.rmc.atlas_mode(0)
            self.rmc.atlas_get(True)

    def after_flights(self, n):
        if n >= self.start:
            Bk = self.rmc.atlas_get(True)[:, self.tab['fuel']]
            self.B.append(self._num(Bk[None])[0])
            self.Bn.append(n)

    def end_of_generation(self, n, bank):
        """bank is the population that flies in generation n + 1."""
        m = n + 1
        if m < self.start or (m - self.start) % self.every:
            return
        t0 = time.perf_counter()
        r, u, E, w = (np.asarray(bank[x]) for x in ('r', 'u', 'E', 'w'))
        Tb, lam = self.tab['Tb'], float(self.tab['lam'])
        Ms = []
        for rp in range(self.R):
            A, par, q, ww = self.fl.fly_raw(r, u, E, self.rng.integers(1 << 40))
            Bm = np.zeros((len(E), len(self.tab['fuel'])))
            np.add.at(Bm, (par, q), ww / lam)
            Ms.append(w @ self._num(A + np.einsum('kiq,mq->mki', Tb, Bm)))
        Ms = np.array(Ms)
        self.marks.append(dict(gen=m, M=Ms))
        self.save()
        print(f'  bank book mark at {m}: {time.perf_counter() - t0:.0f} s', flush=True)

    def save(self):
        sv = dict(names=np.array(self.names + ['production']), R=np.r_[self.Rj, 1.0], split=True, mark_gen=np.array([x['gen'] for x in self.marks]),
                  M=np.stack([x['M'] for x in self.marks]) if self.marks else np.zeros(0),
                  B=np.array(self.B), B_gen=np.array(self.Bn))
        np.savez(self.out, **sv)
