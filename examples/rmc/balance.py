"""Exact balancing of the bank's coarse nets, and the smaller-residual oracle (round 25).

The bank's signed weight per coarse cell (tag x energy band x fuel/moderator) decays by only 0.5% per collision
generation, so every zero-mean error of a cell's net in one generation is integrated over some 220 generations of
the response. Three samplings make such errors: the injection, the flights (whether and where a particle collides,
capture, the outgoing energy) and the comb. Each has a known conditional expectation, and the module replaces the
sampled net by it.

  comb   the comb is systematic, hence unbiased in any order of the bank. Ordering the bank by (sign, tag,
         material, energy) makes every cell's positive and negative counts deterministic to one particle, for any
         energy resolution at once. No weight changes, no bias.
  child  the flights' children per cell given the flown sites are an integral along each site's straight path
         (rmc.set_child_cells, accumulated with the expected-value tally at almost no cost). The children's nets are
         moved to it.
  inj    the injection's nets per cell are linear in the amplitudes and in 1/k: T_c = sum_t a_t <1_c, B Q_t> -
         b_t <1_c, Q_t>, properties of the frozen field. The injection's nets are moved to a table of this law
         (gates/balance_law.py).

"Moved" means w -> w + alpha |w| for the cell's particles, alpha = (target - net) / absolute weight. The shift has
zero mean given the past, so the only bias is the correlation of alpha with the cell's own particles, of the order
of one particle's weight over the cell's absolute weight times the net (1e-5 of a cell's net at the production
bank), the kind every weight normalization has. A cell is balanced only if the previous generation put at least
MIN_COUNT particles in it: deciding on the present sample would correct a sparse cell when something lands in it and
not otherwise, a bias, while the previous generation's count is part of the past.

On generations whose children the exact cancellation reweights, their expectation given the flown sites is the
analog children's only after averaging over the flown sites too. The target is still unbiased (tower property).

Oracle (--field-scale RHO): the variance a field with an RHO times smaller residual of the same shape would leave,
without building it. The injection is scaled by RHO; the restoring part of its law (its response to a and k, which
a better field keeps) is added back at full strength, and the field's production and loss constants absorb the
removed part of the bank's, so that the fixed point stays at a = 1 and the same k. The mean of the bank's tally is
RHO times the true one: an oracle run measures a variance, not a result.
"""
import json
import os

import numpy as np

RF = 0.4096
COARSE = np.array([1e-5, 0.625, 4.0, 100.0, 1e4, 1e6, 2e7])      # the coarse bands of cells.py


LAT = None


def set_lattice(pitch, pins, regions=None):
    """Balance cells of a lattice (box from the origin): class 2 p is the fuel of pin p and 2 p + 1 the rest of its cell.
    pins [my, mx]: the fuel of every pin, -1 for none; regions: the class of every field region."""
    global LAT
    pins = np.asarray(pins, int)
    LAT = None if pitch is None else dict(p=float(pitch), shape=pins.shape, fuel=pins.ravel() >= 0, n=2 * pins.size, regions=regions)


def classes():
    return 2 if LAT is None else LAT['n']


def place(r):
    """Class of positions in the lattice."""
    my, mx = LAT['shape']
    i, j = (np.clip(np.floor(r[:, d] / LAT['p']).astype(np.int64), 0, m - 1) for d, m in ((0, mx), (1, my)))
    pin = j * mx + i
    inside = np.hypot(r[:, 0] - (i + 0.5) * LAT['p'], r[:, 1] - (j + 0.5) * LAT['p']) < RF
    return 2 * pin + np.where(inside & LAT['fuel'][pin], 0, 1)


def groups(ie, tag, fuel, NE):
    """Balance cell of each site: class (0 fuel, 1 other) x (NE scattering bands, then all fission births)."""
    b = np.where(np.asarray(tag) == 1, NE, ie)
    return np.where(fuel, 0, NE + 1) + b


def of_sites(pop, edges):
    r = np.asarray(pop['r'])
    import row as rowmod
    if LAT is not None:
        NE = len(edges) - 1
        ie = np.clip(np.searchsorted(edges, np.asarray(pop['E']), side='right') - 1, 0, NE - 1)
        return place(r) * (NE + 1) + np.where(np.asarray(pop['tag']) == 1, NE, ie)
    x = r[:, 0] - rowmod.pins(r) * rowmod.P if rowmod.on() else r[:, 0]
    NE = len(edges) - 1
    ie = np.clip(np.searchsorted(edges, np.asarray(pop['E']), side='right') - 1, 0, NE - 1)
    g = groups(ie, pop['tag'], np.hypot(x, r[:, 1]) < RF, NE)
    if rowmod.on():
        g = g + rowmod.pins(r).astype(np.int64) * 2 * (NE + 1)
    return g


MIN_COUNT = 100


def shift_to(pop, g, target, use):
    """Move the net of every cell in use to its target, w -> w + alpha |w|. Returns the population, the shifts wanted
    in every cell, the cells' counts and diagnostics."""
    G = len(target)
    w = np.asarray(pop['w'], float)
    S, A = np.bincount(g, w, G), np.bincount(g, np.abs(w), G)
    d = target - S
    ok = use & (A > 0)
    al = np.where(ok, d / np.where(A > 0, A, 1.0), 0.0)
    out = dict(pop)
    out['w'] = w + np.abs(w) * al[g]
    return out, d, np.bincount(g, minlength=G), dict(
        moved=float(np.abs(d[ok]).sum()), net=float(d[ok].sum()), alpha=float(np.abs(al).max()), cells=int(ok.sum()),
        left=float(np.abs(d[~ok]).sum()))


class Balance:
    def __init__(self, rmc, parts, law=None, rho=1.0, bins=0, log=None):
        self.rmc = rmc
        self.parts = set(p for p in parts if p)
        bad = self.parts - {'inj', 'child', 'comb'}
        if bad:
            raise ValueError(f'--balance: {bad}')
        self.rho = float(rho)
        self.log_path, self.rows = log, []
        self._use = {}                  # per step: the cells the previous generation filled
        if bins:
            # uniform lethargy bins between the outer edges, plus the coarse edges (so both resolutions nest)
            e = np.unique(np.r_[np.geomspace(1e-5, 2e7, bins + 1), COARSE])
            keep = np.r_[True, np.diff(np.log(e)) > 1e-6]
            self.edges = e[keep]
        else:
            self.edges = COARSE.copy()
        self.law = None
        if 'inj' in self.parts or self.rho != 1.0:
            if law is None:
                raise ValueError('--balance inj and --field-scale need --balance-law')
            z = np.load(law)
            self.law = {k: np.asarray(z[k], float) for k in ('C', 'k0', 'P_B', 'A_B')}
            self.law_edges = np.asarray(z['E_EDGES'], float)
            # a law fitted without the field's constants (balance_law.py, CONST) has no net loss of the bank; at rho = 1
            # the loss does not enter
            assert self.rho == 1.0 or np.isfinite(self.law['A_B']), f'{law}: no A_B; refit with CONST for rho < 1'
            if self.law['C'].shape[1] != classes() * len(self.law_edges):
                raise ValueError(f'{law}: {self.law["C"].shape[1]} cells for {len(self.law_edges) - 1} bands')
        if 'child' in self.parts:
            import openmc.lib
            mats = list(openmc.lib.materials.values())
            fis = {'U233', 'U235', 'U238', 'Pu239', 'Pu241'}
            cls = [0 if fis & set(m.nuclides) else 1 for m in mats]
            rmc.set_child_cells(self.edges, cls)
            if LAT is not None:
                rmc.set_child_regions(LAT['regions'])
        print(f'  balance: {sorted(self.parts)}, {len(self.edges) - 1} child bands, field scale {self.rho}', flush=True)

    def _shift(self, step, pop, g, target):
        use = self._use.get(step)
        if use is None or len(use) != len(target):
            use = np.zeros(len(target), bool)        # the first generation is left as sampled
        out, d, n, info = shift_to(pop, g, target, use)
        self._use[step] = n >= MIN_COUNT
        return out, d, info

    # -- the injection --------------------------------------------------------------------------------------------
    def _law(self, a, k):
        """(target at rho = 1, its response to a_s and k alone), per cell."""
        C, k0 = self.law['C'], float(self.law['k0'])
        d = C[1] * (a[0] - 1.0) + C[2] * (k - k0)      # a_f follows a_s and k (b_s = 1, b_f = k_field / k)
        return C[0] + d, d

    def injection(self, cand, a, k):
        if self.law is None or len(cand.get('w', ())) == 0:
            return cand, None
        full, resp = self._law(a, k)
        info = {}
        g = of_sites(cand, self.law_edges)
        import row as rowmod
        if rowmod.on():
            # row weights are in per-pin units (row totals over N): every pin's share of the law is 1 / N
            full, resp = np.tile(full, rowmod.N) / rowmod.N, np.tile(resp, rowmod.N) / rowmod.N
        if self.rho != 1.0:
            cand = dict(cand)
            cand['w'] = np.asarray(cand['w'], float) * self.rho
        S = np.bincount(g, np.asarray(cand['w'], float), len(full))
        target = self.rho * (full - resp) + resp
        if 'inj' not in self.parts:
            target = S + (1.0 - self.rho) * resp
        cand, d, i_ = self._shift('inj', cand, g, target)
        info.update(i_)
        # the injection's innovation in the unscaled measure, whichever mode
        e = S / self.rho - full
        info['e'] = e.tolist() if not rowmod.on() else e.reshape(rowmod.N, -1).sum(1).tolist()
        return cand, info

    def production_shift(self, a):
        """What the field's production constant gains when it absorbs 1 - rho of the bank."""
        return 0.0 if self.law is None or self.rho == 1.0 else (1.0 - self.rho) * a[0] * float(self.law['P_B'])

    def loss_shift(self, a):
        return 0.0 if self.law is None or self.rho == 1.0 else (1.0 - self.rho) * a[0] * float(self.law['A_B'])

    # -- the flights' children ------------------------------------------------------------------------------------
    def children(self, ch):
        if 'child' not in self.parts or len(ch.get('w', ())) == 0:
            return ch, None
        e = self.rmc.child_cells().ravel()
        g = of_sites(ch, self.edges)
        ch, d, info = self._shift('child', ch, g, e)
        info['e'] = float(d.sum())
        return ch, info

    def check(self, bank, k, M, seed):
        """Gate: the children's nets of M independent flights of one bank against their expectation."""
        rmc = self.rmc
        core = {q: np.ascontiguousarray(bank[q]) for q in ('r', 'u', 'E', 'w', 'tag')}
        n, G = len(core['w']), rmc.child_cells().size
        S, X, cnt = np.zeros((M, G)), np.zeros((M, G)), np.zeros(G)
        for m in range(M):
            b = rmc.Bank(**core)
            o, _, _ = rmc.propagate_aux(b, n, k, seed=seed + 7907 * m, children=False)
            c = o.arrays()
            X[m] = rmc.child_cells().ravel()
            g_ = of_sites(c, self.edges)
            S[m] = np.bincount(g_, c['w'], G)
            cnt += np.bincount(g_, minlength=G) / M
            o.free(); b.free()
        d = S - X
        se = d.std(0, ddof=1) / np.sqrt(M)
        z = np.where(se > 0, d.mean(0) / np.where(se > 0, se, 1.0), 0.0)
        A = np.bincount(of_sites(core | {'w': np.abs(core['w'])}, self.edges), np.abs(core['w']), G)
        print(f'  balance check: {M} flights of one bank of {n}; per cell the mean child net, expectation, z, '
              f'sd sampled, sd expected, |w| of the bank there', flush=True)
        for c in range(G):
            if G <= 2 * len(self.edges) and (S[:, c].any() or X[:, c].any()):
                print(f'    cell {c:3d}  {S[:, c].mean():+.6f}  {X[:, c].mean():+.6f}  z {z[c]:+.2f}  '
                      f'{S[:, c].std(ddof=1):.2e}  {X[:, c].std(ddof=1):.2e}  {A[c]:.4f}', flush=True)
        if os.environ.get('RMC_BAL_CHECK_DUMP'):
            np.savez(os.environ['RMC_BAL_CHECK_DUMP'], S=S, X=X, cnt=cnt, edges=self.edges, **core)
        ok = np.abs(z)[(se > 0) & (cnt >= 10)]      # a cell that rarely receives a child has no normal statistics
        print(f'  balance check: chi2/dof {np.mean(ok ** 2):.2f} over {len(ok)} cells, total net z '
              f'{d.sum(1).mean() / (d.sum(1).std(ddof=1) / np.sqrt(M)):+.2f}, sd of the net sampled '
              f'{S.sum(1).std(ddof=1):.2e} expected {X.sum(1).std(ddof=1):.2e}', flush=True)

    # -- the comb -------------------------------------------------------------------------------------------------
    def order(self, pop):
        """The bank sorted by (sign, tag, material, energy); a permutation, so the systematic comb stays exact."""
        if 'comb' not in self.parts or len(pop.get('w', ())) == 0:
            return pop
        r = np.asarray(pop['r'])
        import row as rowmod
        if LAT is not None:
            cls = ((np.asarray(pop['w']) < 0).astype(np.int64) * 2 + (np.asarray(pop['tag']) == 1)) * LAT['n'] + place(r)
            i = np.lexsort((np.asarray(pop['E']), cls))
            return {k: (np.asarray(v)[i] if np.ndim(v) and len(v) == len(i) else v) for k, v in pop.items()}
        pins = rowmod.pins(r) if rowmod.on() else np.zeros(len(r), np.int64)
        x = r[:, 0] - pins * rowmod.P if rowmod.on() else r[:, 0]
        cls = (((np.asarray(pop['w']) < 0).astype(np.int64) * 2 + (np.asarray(pop['tag']) == 1)) * 2
               + (np.hypot(x, r[:, 1]) >= RF)) * max(int(pins.max(initial=0)) + 1, 1) + pins
        o = np.lexsort((np.asarray(pop['E']), cls))
        return {k: np.asarray(v)[o] for k, v in pop.items()}

    def record(self, n, inj, ch):
        if self.log_path:
            self.rows.append(dict(n=n, inj=None if inj is None else inj['e'], ch=None if ch is None else ch['e']))
            if len(self.rows) % 40 == 0:
                self.flush()

    def flush(self):
        if self.log_path and self.rows:
            with open(self.log_path, 'w') as f:
                json.dump(self.rows, f)


def from_args(rmc, args):
    parts = [p for p in (args.balance or '').split(',') if p]
    if not parts and float(args.field_scale) == 1.0:
        return None
    return Balance(rmc, parts, args.balance_law, args.field_scale, args.balance_bins,
                   os.environ.get('RMC_BAL_LOG'))
