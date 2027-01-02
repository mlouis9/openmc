"""Adaptive proposal of the scattering residual's states: boxes in measure-preserving coordinates, chosen by the root mean square
of the residual in them.

Coordinates in the unit cube, each uniform for a state uniform in volume, lethargy and direction:
  fuel       lethargy, (r / R)^2, |cosine to the axis|, azimuth of the direction from the radius (mod reflection)
  moderator  lethargy, the area coordinate from the pin's surface outwards, the area coordinate along the octant, and the same two
             of the direction
In a lattice the pins of one fuel share their boxes: class 2 t is the moderator of the pins of fuel t, 2 t + 1 their fuel, and the
pin is drawn at random among them (a pin without fuel: its whole area).
The position's azimuth in the fuel and the symmetry image are drawn at random. A box is split where that lowers sum_b vol_b
rms_b(r) most: its square is the second moment of the injected weights times their number, W^2 at best for a residual that
is constant in every box."""
import heapq

import numpy as np


class Map:
    def __init__(self, P, R, V, emin=1e-5, emax=2e7, pins=None):
        """P pitch, R fuel radius, V volume of the problem; pins [my, mx] the fuel of every pin (-1 none), None for one centred pin."""
        self.P, self.R, self.V = P, R, V
        self.u0, self.du = np.log(emin), np.log(emax * (1 - 1e-9)) - np.log(emin)
        self.pins = None if pins is None else np.asarray(pins, int)
        t = np.zeros(1, int) if pins is None else self.pins.ravel()
        self.kinds = np.unique(t)
        self.own = [np.flatnonzero(t == k) for k in self.kinds]
        f = np.linspace(0, np.pi / 4, 4001)
        self.f, self.a, vol = f, [], []
        for k, o in zip(self.kinds, self.own):
            r2 = R * R if k >= 0 else 0.0
            a = P * P / 8 * np.tan(f) - r2 / 2 * f
            self.a.append(a / a[-1])
            s = np.pi * r2 / (P * P)
            vol += [(1 - s) * V * o.size / t.size, s * V * o.size / t.size]
        self.vol = np.array(vol) * self.du                # measure of the unit cube by class (moderator, fuel of every kind of pin)

    def state(self, m, q, rng):
        """Points, energies and directions of coordinates q [n, 5] in class m [n]; the fuel ignores q[:, 2]."""
        n = len(m)
        fuel, kind = m % 2 == 1, m // 2
        E = np.exp(self.u0 + self.du * q[:, 0])
        ph, R2 = np.empty(n), np.where(self.kinds[kind] >= 0, self.R ** 2, 0.0)
        for k, a in enumerate(self.a):
            i = kind == k
            ph[i] = np.interp(q[i, 2], a, self.f)
        rm = self.P / (2 * np.cos(ph))
        r = np.where(fuel, self.R * np.sqrt(q[:, 1]) * (1 - 1e-12), np.sqrt(R2 + q[:, 1] * (rm ** 2 - R2)))
        g = rng.integers(8, size=n)
        ph = np.where(fuel, 2 * np.pi * rng.random(n), np.where(g & 1, -ph, ph) + (g >> 1) * np.pi / 2)
        x, y = r * np.cos(ph), r * np.sin(ph)
        z = q[:, 3] * np.where(rng.random(n) < 0.5, -1, 1)
        az = ph + np.pi * q[:, 4] * np.where(rng.random(n) < 0.5, -1, 1)
        s = np.sqrt(1 - z * z)
        h = 0.5 * self.P * (1 - 1e-12)
        x, y = np.clip(x, -h, h), np.clip(y, -h, h)
        if self.pins is not None:
            p = np.empty(n, int)
            for k, o in enumerate(self.own):
                i = kind == k
                p[i] = o[rng.integers(o.size, size=int(i.sum()))]
            mx = self.pins.shape[1]
            x, y = x + (p % mx + 0.5) * self.P, y + (p // mx + 0.5) * self.P
        return np.c_[x, y], E, np.c_[s * np.cos(az), s * np.sin(az), z]


# what an evaluation costs, in units of a line: a direction of the control is a 33rd of one
cost = lambda M, Q: 1.3 + M + Q / 33
BANDS = np.array([1e-5, 0.03, 0.625, 4, 100, 5e3, 1e5, 1e6, 2e7])
LINES, DIRS = (2, 4, 6, 8, 12, 16, 24, 32, 48), (48, 96, 192, 384, 768, 1536, 3072)


def tune(F, G, T, rng, n=None, bank=5.5, verbose=True):
    """Lines and directions for every class and energy band [classes, bands], from the signal S = <r r'> and the noise N = <(r - r')^2> / 2 of pairs
    of independent evaluations. The noise of the lines and that of the control's mean add. The choice minimizes sqrt(S + N) (sqrt(cost) +
    bank): the first term is the time of the states, the second that of the bank, which has to carry the weight that the noise adds."""
    n = n or 1500 * np.unique(T.m).size
    i, q, f = T.draw(n, rng)
    m = T.m[i]
    X, E, O = G.state(m, q, rng)
    nb = BANDS.size - 1
    c = m * nb + np.clip(np.searchsorted(BANDS, E, side='right') - 1, 0, nb - 1)
    nc = G.vol.size * nb
    w = E * f / n
    N, S, k = {}, np.zeros(nc), 0
    for a in ((24, 768), (12, 768), (4, 768), (24, 192), (24, 48)):
        r = [F(X, E, O, M=a[0], M2=a[1], seed=int(rng.integers(1 << 40)))[:, 0] * w for _ in (0, 1)]
        N[a] = np.bincount(c, 0.5 * (r[0] - r[1]) ** 2, nc)
        if a[0] * a[1] >= 24 * 192:
            S, k = S + np.bincount(c, r[0] * r[1], nc), k + 1
    S = np.maximum(S / k, 1e-3 * (S / k).max() * 1e-3)
    d = np.maximum(N[24, 192] - N[24, 768], 0) / (4 ** 1.5 - 1)             # of the mean at 768 directions, if it falls as the power 3 / 2
    l = np.maximum(N[24, 768] - d, 0.1 * N[24, 768])                       # of the lines at 24
    eps = 1e-30
    at = lambda x, xs, ys: np.exp(np.interp(np.log(x), np.log(xs), np.log(np.maximum(ys, eps))))
    L12, L4, D192, D48 = (np.maximum(v, u) for v, u in ((N[12, 768] - d, l), (N[4, 768] - d, l), (N[24, 192] - l, d), (N[24, 48] - l, d)))
    M, Q = np.full(nc, 24, np.int32), np.full(nc, 768, np.int32)
    for j in np.flatnonzero(np.bincount(c, minlength=nc) >= 20):
        line = lambda x: at(x, (4, 12, 24), (L4[j], L12[j], l[j])) if 4 <= x <= 24 else (L4[j] * (4 / x) ** 1.5 if x < 4 else l[j] * (24 / x) ** 1.2)
        mean = lambda x: at(x, (48, 192, 768), (D48[j], D192[j], d[j])) if x <= 768 else d[j] * (768 / x) ** 1.5
        M[j], Q[j] = min((np.sqrt(S[j] + line(a) + mean(b)) * (np.sqrt(cost(a, b)) + bank), a, b) for a in LINES for b in DIRS)[1:]
    M, Q = M.reshape(-1, nb), Q.reshape(-1, nb)
    if verbose:
        for t in range(len(M)):
            print(f"  {('moderator', 'fuel')[t % 2]} of pins of kind {t // 2}: lines {M[t].tolist()}, directions {Q[t].tolist()}", flush=True)
    return M, Q


class Tree:
    """Boxes lo, hi [n, 5] of material m [n] with probabilities p; lines and directions of an evaluation in every box."""

    def __init__(self, m, lo, hi, rms, vol, mix=0.05, lines=24, dirs=768):
        o = np.lexsort((lo[:, 0], m))
        self.m, self.lo, self.hi, self.rms = m[o], lo[o], hi[o], rms[o]
        self.lines, self.dirs = (np.broadcast_to(v, len(m))[o].astype(np.int32) for v in (lines, dirs))
        self.size = np.prod(self.hi - self.lo, 1) * vol[self.m]
        w = self.size * self.rms
        self.W = float(w.sum())
        w = w / np.sqrt(cost(self.lines, self.dirs))          # most information per time
        self.p = (1 - mix) * w / w.sum() + mix * self.size / self.size.sum()

    def draw(self, n, rng):
        c = np.cumsum(self.p)
        i = np.minimum(np.searchsorted(c, (rng.random() + np.arange(n)) / n * c[-1], side='right'), c.size - 1)
        q = self.lo[i] + rng.random((n, 5)) * (self.hi[i] - self.lo[i])
        return i, q, self.size[i] / self.p[i]             # the last: volume x lethargy per unit density


def start(vol, bins=300):
    k, c = np.linspace(0, 1, bins + 1), np.flatnonzero(vol > 0)
    lo, hi = np.zeros((c.size * bins, 5)), np.ones((c.size * bins, 5))
    lo[:, 0], hi[:, 0] = np.tile(k[:-1], c.size), np.tile(k[1:], c.size)
    return Tree(np.repeat(c, bins), lo, hi, np.ones(c.size * bins), vol)


def grow(m, q, r2, leaves, vol, least=40, cuts=8, shrink=10.0, alloc=None):
    """Tree from samples: r2 is the residual squared times (volume x lethargy per unit density) / samples, so that its sum over a
    box is the integral of r^2 there."""
    heap, done, tie = [], [], 0

    def best(i, lo, hi, a):
        """The split of a box with samples i that lowers sqrt(size x integral) most."""
        size = np.prod(hi - lo)
        y = r2[i]
        J, tot = np.sqrt(size * y.sum()), y.sum()
        out = (0.0, None)
        if i.size < 2 * least:
            return J, out
        for d in range(5):
            if a % 2 == 1 and d == 2:
                continue
            x = (q[i, d] - lo[d]) / (hi[d] - lo[d])
            t = np.quantile(x, np.arange(1, cuts) / cuts) if d in (0, 1) else np.array([0.5])
            b = np.searchsorted(t, x, side='right')
            c, s = np.cumsum(np.bincount(b, minlength=t.size + 1))[:-1], np.cumsum(np.bincount(b, y, t.size + 1))[:-1]
            ok = (c >= least) & (i.size - c >= least) & (t > 1e-9) & (t < 1 - 1e-9)
            g = np.where(ok, J - np.sqrt(size * t * s) - np.sqrt(np.maximum(size * (1 - t) * (tot - s), 0)), -1.0)
            j = int(np.argmax(g))
            if g[j] > out[0]:
                out = (float(g[j]), (d, lo[d] + t[j] * (hi[d] - lo[d])))
        return J, out

    for a in np.flatnonzero(vol > 0):
        i, lo, hi = np.flatnonzero(m == a), np.zeros(5), np.ones(5)
        J, (g, s) = best(i, lo, hi, a)
        heapq.heappush(heap, (-g * np.sqrt(vol[a]), tie, a, i, lo, hi, s, None)); tie += 1
    while heap and len(heap) + len(done) < leaves:
        g, _, a, i, lo, hi, s, up = heapq.heappop(heap)
        if s is None:
            done.append((a, i, lo, hi, up))
            continue
        d, x = s
        left = q[i, d] < x
        dens = r2[i].sum() / np.prod(hi - lo)
        for k, j in ((0, i[left]), (1, i[~left])):
            l, h = lo.copy(), hi.copy()
            (h if k == 0 else l)[d] = x
            J, (gn, sn) = best(j, l, h, a)
            heapq.heappush(heap, (-gn * np.sqrt(vol[a]), tie, a, j, l, h, sn, dens)); tie += 1
    L = done + [(a, i, lo, hi, up) for _, _, a, i, lo, hi, _, up in heap]
    # the mean square of a box, drawn a little towards its parent's: the samples have long tails
    rms = np.array([np.sqrt((i.size * r2[i].sum() / np.prod(hi - lo) + shrink * (up or 0)) / (i.size + shrink * (up is not None)) / vol[a]) for a, i, lo, hi, up in L])
    m, lo, hi = (np.array([x[k] for x in L]) for k in (0, 2, 3))
    return Tree(m, lo, hi, rms, vol, **allocation(alloc, m, lo, hi))


def allocation(alloc, m, lo, hi, u0=np.log(1e-5), u1=np.log(2e7)):
    """The lines and directions of boxes, by their class and the middle of their energies."""
    if alloc is None:
        return {}
    b = np.clip(np.searchsorted(np.log(BANDS), u0 + (u1 - u0) * 0.5 * (lo[:, 0] + hi[:, 0]), side='right') - 1, 0, BANDS.size - 2)
    return dict(lines=alloc[0][m, b], dirs=alloc[1][m, b])


def build(F, M, M2, rng, samples=(20_000, 80_000), leaves=20000, verbose=True):
    """The proposal for the residual of field F, evaluated as a run does: M lines and M2 directions of the control, or None: chosen by tune."""
    c = F.cell
    G = Map(c.p, float(c.rr[-1]), float(c.V.sum()), emax=float(F.e[-1]), pins=getattr(c, 'layout', None))
    T, al = start(G.vol), None
    for s, n in enumerate(samples):
        if s == 1 and M is None:                          # the first pilot's boxes know the energies, with few lines
            al = tune(F, G, T, rng, verbose=verbose)
            T = Tree(T.m, T.lo, T.hi, T.rms, G.vol, **allocation(al, T.m, T.lo, T.hi))
        i, q, f = T.draw(n, rng)
        X, E, O = G.state(T.m[i], q, rng)
        L, Q = (M, M2) if M is not None else (T.lines[i], T.dirs[i]) if al is not None else (8, 192)
        r = F(X, E, O, a=(1.0, 1.0), b=1.0, M=L, M2=Q, seed=int(rng.integers(1 << 40)))[:, 0] * E
        w = r * f / n
        if verbose:
            print(f'  proposal: {T.p.size} boxes, |r| {np.abs(w).sum():.4f}, n sum w^2 {n * (w ** 2).sum():.4f}', flush=True)
        T = grow(T.m[i], q, r * r * f / n, leaves, G.vol, alloc=al)
        if M is not None:
            T.lines[:], T.dirs[:] = M, M2
    return G, T


def save(path, G, T):
    np.savez(path, m=T.m, lo=T.lo, hi=T.hi, rms=T.rms, lines=T.lines, dirs=T.dirs, P=G.P, R=G.R, V=G.V, emax=np.exp(G.u0 + G.du), **({} if G.pins is None else dict(pins=G.pins)))


def load(path):
    z = np.load(path)
    G = Map(float(z['P']), float(z['R']), float(z['V']), emax=float(z['emax']), pins=z['pins'] if 'pins' in z.files else None)
    return G, Tree(z['m'], z['lo'], z['hi'], z['rms'], G.vol, **({k: z[k] for k in ('lines', 'dirs')} if 'lines' in z.files else {}))


def main():
    import argparse
    import os
    import fastres as fr
    ap = argparse.ArgumentParser(description='Build the proposal of a field for the settings of a run.')
    for k in ('tables', 'field', 'xs', 'out'):
        ap.add_argument('--' + k, required=True)
    ap.add_argument('--constants', help='constants.py\'s file: the field with its factors')
    ap.add_argument('--fuel-comp', default=os.environ.get('RMC_FUEL_COMP'))
    ap.add_argument('--lines', type=int, help='of every evaluation (default: chosen for every class and energy band)')
    ap.add_argument('--dirs', type=int, default=768)
    ap.add_argument('--samples', type=int, nargs='+', default=[20_000, 80_000], help='states of the successive pilots')
    ap.add_argument('--seed', type=int, default=1)
    a = ap.parse_args()
    C = np.load(a.constants) if a.constants else None
    F = fr.Fast(a.tables, a.field, a.xs, fr.composition(a.fuel_comp), unit='production', factors=(C['ob'], C['factors'], C['k']) if C is not None else None)
    G, T = build(F, a.lines, a.dirs, np.random.default_rng(a.seed), a.samples)
    save(a.out, G, T)
    print(f'{T.p.size} boxes, root mean square weight {T.W:.4f}')


if __name__ == '__main__':
    main()
