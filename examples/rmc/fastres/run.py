"""RMC with the fast residual: a generation without long rays, lanes, difference term or cone.

    R_x = sum_n [a_s L_s,x + a_f L_f,x + B_x,n] / sum_n f_n

L are first-flight constants of the frozen field (constants.py), B the bank's expected-value path tally and f the production.
The scattering residual is evaluated at states drawn from a table of its magnitude (fastres.c); the fission residual, flat in
every region, follows from the constants. Flights, exact cancellation, balancing and comb are production's.

    python3 run.py --field DIR --xs XS --tables T.npz --constants C.npz --out OUT.json
        [--states 24000] [--bank 200000] [--inactive 3] [--active 100] [--seed 1]
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

START = time.perf_counter()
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
        self.F = F
        if a.proposal and Path(a.proposal).exists():
            self.G, self.T = proposal.load(a.proposal)
        else:
            self.G, self.T = proposal.build(F, None, None, rng)
            if a.proposal:
                proposal.save(a.proposal, self.G, self.T)
        for k, v in (('lines', a.lines), ('dirs', a.dirs)):
            if v:
                setattr(self.T, k, np.full(self.T.m.size, v, np.int32))
        self.h = float(F.cell.V.sum()) / (F.cell.npins * F.cell.p ** 2)    # the height of the cell: the volumes contain it

    def steer(self, g, mix=0.1):
        """States by the importance g of the particles they make (the table of Importance) as well: a box by its root mean square residual times the
        mean importance, and the energy inside it, where resonances are much narrower than boxes, by the importance."""
        F, T, G = self.F, self.T, self.G
        g = g.reshape(-1, 2, F.ctx.un)
        v = np.clip((np.log(F._keep['ug']) - G.u0) / G.du, 0, 1)
        self.cum = []
        for m in range(2 * len(G.kinds)):
            k = int(G.kinds[m // 2]) + 1                  # the material of the cylinder
            y = g[k, 1] if m % 2 and k > 0 else np.sqrt(0.5 * (g[0] ** 2).sum(0))
            y = y[:-1] * np.diff(v)
            y = y + mix * y.sum() * np.diff(v)
            c = np.r_[0, np.cumsum(y)]
            self.cum.append((np.r_[v, 1.0], np.r_[c, c[-1] * (1 + 1e-9) + 1e-300]))
        self.C = np.zeros((2, T.m.size))
        for m in np.unique(T.m):
            j = T.m == m
            self.C[:, j] = [np.interp(x[j, 0], *self.cum[m]) for x in (T.lo, T.hi)]
        h = (self.C[1] - self.C[0]) / (T.hi[:, 0] - T.lo[:, 0])
        w = T.size * T.rms * h / np.sqrt(proposal.cost(T.lines, T.dirs))
        T.p = 0.95 * w / w.sum() + 0.05 * T.size / T.size.sum()

    def __call__(self, n, a, b, rng):
        i, q, f = self.T.draw(n, rng)
        if getattr(self, 'cum', None):
            T = self.T
            x = (q[:, 0] - T.lo[i, 0]) / (T.hi[i, 0] - T.lo[i, 0])              # uniform: to the density of the importance
            c0, c1 = self.C[:, i]
            for m in np.unique(T.m[i]):
                j = np.flatnonzero(T.m[i] == m)
                v, c = self.cum[m]
                y = c0[j] + x[j] * (c1[j] - c0[j])
                k = np.clip(np.searchsorted(c, y, side='right') - 1, 0, len(c) - 2)
                d = (c[k + 1] - c[k]) / np.maximum(v[k + 1] - v[k], 1e-300)
                q[j, 0] = np.clip(v[k] + (y - c[k]) / d, T.lo[i[j], 0], T.hi[i[j], 0])
                f[j] = f[j] * (c1[j] - c0[j]) / (T.hi[i[j], 0] - T.lo[i[j], 0]) / d
        X, E, O = self.G.state(self.T.m[i], q, rng)
        r = self.F(X, E, O, a=a, b=b, M=self.T.lines[i], M2=self.T.dirs[i], seed=int(rng.integers(1 << 40)))[:, 0]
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


class Flat:
    """openmc.lib.rmc with the two-collision sums of fastres.c, which forget the height of the first flight."""

    def __init__(self, rmc, F, box, names):
        self.rmc, self.F, self.box, self.names, self.y = rmc, F, box, names, None
        self.mat = np.zeros(F.cell.R0, int)
        self.mat[F.cell.parent] = F.cell.mat
        # the classes of balance.py: fuel and moderator of pin after pin (material 0: every fuel)
        self.cells = 2 * getattr(F.cell, 'pin', 0) + (F.cell.mat == 0)
        self.net = self.g = self.squares = None

    def set_child_cells(self, edges=None, mclass=None):
        self.F.tally_setup(CPP, edges, self.cells)
        self.rmc.set_child_cells(edges, mclass)

    def child_cells(self):
        return self.net

    def tally(self, bank, k, seed):
        """Rates in the field's regions and the net loss of the bank's flights, in expectation; the children's net for the balance."""
        rate, self.net, *more = self.F.tally(bank, seed, squares=self.squares)
        self.net[:, -1] /= k
        return rate, *more

    def __getattr__(self, k):
        return getattr(self.rmc, k)

    def two_collision_set_labels(self, y):
        self.y = y

    def two_collision_sums_g(self, r, E2, u2, n1, n2, region, offset, member, rec, s_max, d_max, E_min=1e-5):
        # a group's members are stored in one piece: its first member names it
        first, n = member[offset[:-1]], np.diff(offset)
        at, i, g = np.unique(first, return_index=True, return_inverse=True)
        k = np.r_[0, np.cumsum(n[i])]
        mem = member[np.repeat(offset[:-1][i] - k[:-1], n[i]) + np.arange(k[-1])]
        return self.F.cancel(g, self.y, E2, u2, n1, n2, self.mat[region], self.names, rec, k, mem, s_max, d_max, E_min, self.box,
                             importance=self.g)


class Importance:
    """How many particles of the bank stand for a unit of weight. The variance of the rates is that of the scores of one bank: E[q / g] E[g] over the
    weight of the bank, with q the squared scores of a particle per unit weight, summed over the regions. Modelled as q_x = a_x h_x^2: h_x(E) the score of
    response x on a path across the fuel, and a_x by material, heading (towards the fuel or not) and energy band from the scores of the first `learn`
    generations. To this comes what a collision changes in the future of a particle: `past`, the variance of its value, which every region shares
    and no later generation averages out. g = sqrt(sum_x q_x / V_x) minimizes the product of the variances V_x; none falls below `least` of the mean. An
    importance is used in later generations only."""
    edges = np.array([1e-5, 1e-4, 1e-3, 0.01, 0.03, 0.1, 0.3, 0.625, 1.5, 4, 10, 30, 100, 1e3, 5e3, 1e5, 3e5, 1e6, 3e6, 2e7])

    def __init__(self, F, rate, least, past=None, learn=20, chord=1.0):
        """rate [regions of the field, 1 + responses]: the rates of the field, the scale of the scores (0: does not count)."""
        self.F, self.least, self.left = F, least, learn
        self.scale = np.where(rate > 0, 1 / np.where(rate > 0, rate, 1), 0.0)
        nm, n = F.ctx.nmat, F.ctx.un
        x, st = F._tal[0].astype(float), F._keep['st'].reshape(nm, n).astype(float)
        h = (x * (-np.expm1(-st * chord * float(F.cell.rr[-1])) / st)[:, :, None]) ** 2
        h[0] = h[1:].mean(0)                              # a particle in the moderator: the mean fuel
        self.h = h[:, :, 1:]
        band = np.clip(np.searchsorted(self.edges, F._keep['ug'], side='right') - 1, 0, self.edges.size - 2)
        self.nb, self.n = self.edges.size - 1, n
        self.cell = (np.arange(2 * nm)[:, None] * self.nb + band).ravel()           # of every entry of the table
        self.S = np.zeros((2 * nm * self.nb, self.h.shape[2]))
        self.H = np.zeros_like(self.S)
        self.g = None
        self.past = 0.0 if past is None else past(F._keep['ug'])[:, :, :] * (self.scale[:, 1:] > 0).sum(0)         # [materials, energies, responses]

    def add(self, bank, q):
        """The squared scores of a bank (Fast.tally), and the importance from all so far."""
        self.left -= 1
        at, w, q = self.F.places(bank), np.abs(bank['w']), q[:, 1:]
        c, h = self.cell[at], self.h[at // (2 * self.n), at % self.n]
        for x in range(q.shape[1]):
            self.S[:, x] += np.bincount(c, w * q[:, x], len(self.S))
            self.H[:, x] += np.bincount(c, w * h[:, x], len(self.S))
        a = self.S / np.maximum(self.H, 1e-300)
        k = slice(None, None, max(len(w) // 30000, 1))
        w, A = w[k] / w[k].sum(), a[c[k]] * h[k] + (0.0 if np.isscalar(self.past) else self.past[at[k] // (2 * self.n), at[k] % self.n])
        g, V = np.ones(len(w)), None
        for _ in range(60):
            V = (w / g) @ A * (w @ g)
            z = np.sqrt((A / np.where(V > 0, V, 1)).sum(1))
            m = w @ z
            g = np.sqrt(g * np.maximum(z / m, self.least))
        t = np.empty(len(self.cell))
        for i in range(0, len(t), self.n):                # a material and heading at a time
            j = i // (2 * self.n)
            t[i:i + self.n] = np.sqrt(((a[self.cell[i:i + self.n]] * self.h[j] + (0.0 if np.isscalar(self.past) else self.past[j])) / np.where(V > 0, V, 1)).sum(1))
        self.g = np.maximum(t / m, self.least)
        self.gain = (w @ A) / np.where(V > 0, V, 1)

    def comb(self, pop, n, rng):
        """n particles chosen systematically by |w| g, each with the weight +- sum |w| g / (n g). The choice keeps the sum of |w| g along its order; what the
        balance needs is the net weight of every class and band, so that the particles of each are taken in the order of g."""
        if len(pop['w']) <= n:
            return dict(pop, g=np.ones(len(pop['w'])))
        g = np.ones(len(pop['w'])) if self.g is None else self.g[self.F.places(pop)]
        o = np.lexsort((pop['E'] if self.g is None else g, 2 * self.sites(pop) + (pop['w'] < 0)))
        pop, g = {k: v[o] for k, v in pop.items()}, g[o]
        c = np.cumsum(np.abs(pop['w']) * g)
        i = np.minimum(np.searchsorted(c, (rng.random() + np.arange(n)) * (c[-1] / n), side='right'), len(c) - 1)
        out = {k: v[i] for k, v in pop.items()}
        out['g'] = g[i]
        out['w'] = np.sign(pop['w'][i]) * (c[-1] / n) / g[i]
        return out


def futures(C, cell, names):
    """The variance of a particle's value over its next collision, as a function of the energies [n]: [materials, n, responses]. The value of a neutron that
    leaves a collision in a class of regions and a band is what it and its scattered descendants add to the rate of a response, relative to that rate, less
    what they add to the production, relative to the production: the response of the ratio. From the transfer between the bands of the constants."""
    if 'step' not in C:
        return None
    T, R, nm = C['step'].astype(float), C['rates'].astype(float), [str(x) for x in C['names']]      # [class, class, band, band], [class, response, band]
    nc, NB = T.shape[0], T.shape[2]
    K = T.transpose(0, 2, 1, 3).reshape(nc * NB, nc * NB)
    r = R.transpose(0, 2, 1).reshape(nc * NB, -1)
    u = np.linalg.solve(np.eye(nc * NB) - K, r)           # all that follows, by response
    # the rates per unit production: of the births, which are the production over k
    b = C['births_rates'] + C['births_step'].reshape(-1) @ u
    v = u[:, [nm.index(x) for x in names]] / b[[nm.index(x) for x in names]] - u[:, [nm.index('nf')]] / b[nm.index('nf')]
    var = np.maximum(K @ v ** 2 - (K @ v) ** 2, 0.0).reshape(nc, NB, -1)
    w = C['source'] + 1e-300                              # classes of one material: by their emission
    q = np.array([(var[cell.cls_mat == m] * w[cell.cls_mat == m][:, :, None]).sum(0) / w[cell.cls_mat == m].sum(0)[:, None] for m in range(cell.mat.max() + 1)])
    return lambda E: q[:, np.clip(np.searchsorted(C['ob'], E, side='right') - 1, 0, NB - 1)]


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
    ap.add_argument('--lines', type=int, help="lines of every state (default: the proposal's, by class and energy)")
    ap.add_argument('--dirs', type=int, help="directions of its control's mean")
    ap.add_argument('--tau', type=float, default=4.0)
    ap.add_argument('--proposal', help='file of the proposal; built if missing')
    ap.add_argument('--bank', type=int, default=200000, help='particles per pin')
    ap.add_argument('--inactive', type=int, default=3)
    ap.add_argument('--active', type=int, default=100)
    ap.add_argument('--balance', default='comb,child,inj')
    ap.add_argument('--bands', type=int, nargs=2, default=[24, 24], help='lethargy bands of the balance: injection, children')
    ap.add_argument('--x2', type=float, nargs=4, default=[6, 9, 32, 40], help='two-collision cancellation: s_max, d_max, group, groups per decade')
    ap.add_argument('--future', type=int, default=1, help='count what a collision changes in the future of a particle in its importance')
    ap.add_argument('--importance', type=float, default=0.1, help='choose the particles of the bank by importance, none below this part of the mean (0: all alike)')
    ap.add_argument('--x2-order', default='curve', help='position within a group: curve (compact blocks) or fsr (mesh cells in their order)')
    ap.add_argument('--x2-period', type=int, default=2, help='reweight on one generation in every period (0: never)')
    ap.add_argument('--level', type=int, default=1, help='forget the height in the cancellation, with the kernel of fastres.c (problems without axial dependence); 0: that of the C++ code')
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
    # nothing depends on z: the box is as high as no path reaches, every flight starts at height 0, and the cancellation forgets the height
    H = problems.HEIGHT = 2e4 if a.level else problems.HEIGHT
    model, mesh = problems.lattice() if spec else problems.graphite_pincell()
    rd = Path(a.field)
    with pipeline.ce_session(model, mesh, out.parent / (out.stem + '_work')):
        rmc.field_load(rd / 'rmc_field.h5', rd / 'rmc_lifts.h5', rd / 'rmc_volumes.h5')
        rmc.field_set_box_z(-H / 2, H / 2)
        c_ = F.cell
        if spec:
            my, mx = spec[0].shape
            rmc.fast_lattice_setup((0.0, mx * c_.p, 0.0, my * c_.p, -H / 2, H / 2), float(c_.rr[-1]), (mx * c_.nl, my * c_.nl), (mx, my))
        else:
            rmc.fast_pin_setup((-c_.P / 2, c_.P / 2, -c_.P / 2, c_.P / 2, -H / 2, H / 2), (0.0, 0.0, float(c_.rr[-1])), (c_.n, c_.n))
        rmc.set_flight_systematic(True)
        rmc.set_flight_path_tally(not a.level, 2, 0.5)        # with --level the flights' tally is that of fastres.c
        resp.setup(rmc, [m.id for m in problems.lattice_materials()[1:] if m.id in openmc.lib.materials] if spec else problems.MAT_FUEL)
        RF = rmc.field_n_regions()
        X2 = stage8.Stage8Backend._two_collision_g
        be = SimpleNamespace(rmc=rmc, x2_s_max=a.x2[0], x2_d_max=a.x2[1], x2_group=int(a.x2[2]), x2_per_decade=a.x2[3], x2_label=True, x2_order=a.x2_order, x2_box=(0.0, mx * c_.p, 0.0, my * c_.p) if spec else (-c_.P / 2, c_.P / 2, -c_.P / 2, c_.P / 2), _x2prev=None, info={},
                             _canc_active=True)
        if a.level:
            be.rmc = Flat(rmc, F, (0.0, mx * c_.p, 0.0, my * c_.p) if spec else (-c_.P / 2, c_.P / 2, -c_.P / 2, c_.P / 2), list(openmc.lib.nuclides))
        zone = np.zeros(RF, int)
        zone[c_.parent] = c_.pin                          # fission groups within one pin
        grouped = canc.GroupedFissionCancellation(rmc, SimpleNamespace(zone=zone))
        imp = None
        if a.level and a.importance > 0:
            rate = np.zeros((RF, len(CPP) + 1))
            for i, x in enumerate(CPP):
                rate[own, i + 1] = Lr[x].sum(0)
            rmc.set_flight_once(True)
        bal = balmod.Balance(be.rmc, a.balance.split(','), str(out) + '.law.npz', 1.0, a.bands[1]) if a.balance else None
        if a.level and bal is None:
            be.rmc.set_child_cells(ff.band_edges(24))
        if a.level and a.importance > 0:
            imp = Importance(F, rate, a.importance, futures(C, F.cell, CPP) if a.future else None)
            ob = ff.band_edges(a.bands[1])
            imp.sites = lambda pop: balmod.of_sites(pop, ob)
        amp, k = (1.0, 1.0), kF
        bank = canc.with_records(driver.OpenMCBackend.empty())
        rows, tm, gate, nets, wall = [], np.zeros(6), [], [], []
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
                grouped.once = imp is not None and m == a.bank
                bb = rmc.Bank(**{q: bank[q] for q in ('r', 'u', 'E', 'w', 'tag')})
                o, stt, aux = rmc.propagate_aux(bb, a.bank, k, seed=int(rng.integers(1 << 40)), children=True)
                ch = o.arrays()
                o.free(); bb.free()
                if a.level:
                    if imp is not None:
                        be.rmc.squares = imp.scale if imp.left > 0 else None
                    rate = be.rmc.tally(bank, k, int(rng.integers(1 << 40)))
                    ev = rate[0][own, 0], rate[0][own, 1:].T, rate[1]
                    if len(rate) > 2:
                        imp.add(bank, rate[2])
                        st.steer(imp.g)
                t.append(time.perf_counter())
                be._canc_active = a.x2_period > 0 and n % a.x2_period == 0
                if be._canc_active:
                    ch, _ = grouped(bank, ch, aux, gid, goff, gmem, a.bank, k)
                ch = canc.child_records(ch, aux)
                ch = X2(be, bank, ch, aux, int(rng.integers(1 << 40)))
                if bal is not None:
                    ch, _ = bal.children(ch)
                if a.level:
                    B, Bx, AB = ev
                else:
                    B = np.asarray(aux['region_nf_ev'], float)[own] + np.asarray(aux['region_nf_comp'], float)[own]
                    Bx = np.asarray(rmc.response_tallies(RF)[0], float)[own].T
                    AB = stt['absorption'] - stt['multiplied']
                PB = float(B.sum())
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
            if bal is not None and imp is None:
                cand = bal.order(cand)
            Wc = float(np.abs(cand['w']).sum())
            if imp is None:
                bank = driver.OpenMCBackend.resample(cand, a.bank, int(rng.integers(1 << 40)))
            else:
                bank = imp.comb(cand, a.bank, rng)
                be.rmc.g = None if (bank['g'] == 1).all() else imp.g        # what the next cancellation has to know of this choice
            if a.level:
                bank['r'][:, 2] = 0.0
                if a.x2_period and (n + 2) % a.x2_period == 0:
                    bank['u'][:, 2] = np.abs(bank['u'][:, 2])     # the records of the next cancellation, all upwards: the mirror image in z is as good
            if bal is not None:
                nets.append(np.bincount(balmod.of_sites(bank, bal.edges), bank['w'], balmod.classes() * len(bal.edges)))
            t.append(time.perf_counter())
            rows.append(dict(f=f, loss=loss, k=k1, k_used=k, a_s=amp[0], Ws=Ws, Wf=Wf, W=Wc, PB=PB, **{x: v for x, v in tal.items()}))
            amp, k = (b[0] * s_s, b[1] * s_f), k1
            t = np.diff(t)
            tm[:len(t)] += t
            wall.append(time.perf_counter() - START)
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
        np.savez(str(out).replace('.json', '') + '.npz', pin=pin[own], **gs, f=np.array(res['f']), inactive=a.inactive, k=k, k_gen=np.array([r['k_used'] for r in rows]), loss=np.array([r['loss'] for r in rows]), W=np.array([r['W'] for r in rows]), a_s=np.array([r['a_s'] for r in rows]), net=np.array(nets, np.float32), wall=np.array(wall), time=tm[:4].sum() / a.active, **{x: np.array([r[x] for r in rows], np.float32) for x in ('nf', *CPP)})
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
