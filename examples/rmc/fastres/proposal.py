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


class Tree:
    """Boxes lo, hi [n, 5] of material m [n] with probabilities p."""

    def __init__(self, m, lo, hi, rms, vol, mix=0.05):
        o = np.lexsort((lo[:, 0], m))
        self.m, self.lo, self.hi, self.rms = m[o], lo[o], hi[o], rms[o]
        self.size = np.prod(self.hi - self.lo, 1) * vol[self.m]
        w = self.size * self.rms
        self.W = float(w.sum())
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


def grow(m, q, r2, leaves, vol, least=40, cuts=8, shrink=10.0):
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
    return Tree(np.array([x[0] for x in L]), np.array([x[2] for x in L]), np.array([x[3] for x in L]), rms, vol)


def build(F, M, M2, rng, samples=(50_000, 150_000, 400_000), leaves=20000, verbose=True):
    """The proposal for the residual of field F, evaluated as a run does (M lines, M2 directions of the control)."""
    c = F.cell
    G = Map(c.p, float(c.rr[-1]), float(c.V.sum()), emax=float(F.e[-1]), pins=getattr(c, 'layout', None))
    T = start(G.vol)
    for n in samples:
        i, q, f = T.draw(n, rng)
        X, E, O = G.state(T.m[i], q, rng)
        r = F(X, E, O, a=(1.0, 1.0), b=1.0, M=M, M2=M2, seed=int(rng.integers(1 << 40)))[:, 0] * E
        w = r * f / n
        if verbose:
            print(f'  proposal: {T.p.size} boxes, |r| {np.abs(w).sum():.4f}, n sum w^2 {n * (w ** 2).sum():.4f}', flush=True)
        T = grow(T.m[i], q, r * r * f / n, leaves, G.vol)
    return G, T


def save(path, G, T):
    np.savez(path, m=T.m, lo=T.lo, hi=T.hi, rms=T.rms, P=G.P, R=G.R, V=G.V, emax=np.exp(G.u0 + G.du), **({} if G.pins is None else dict(pins=G.pins)))


def load(path):
    z = np.load(path)
    G = Map(float(z['P']), float(z['R']), float(z['V']), emax=float(z['emax']), pins=z['pins'] if 'pins' in z.files else None)
    return G, Tree(z['m'], z['lo'], z['hi'], z['rms'], G.vol)


def main():
    import argparse
    import os
    import fastres as fr
    ap = argparse.ArgumentParser(description='Build the proposal of a field for the settings of a run.')
    for k in ('tables', 'field', 'xs', 'out'):
        ap.add_argument('--' + k, required=True)
    ap.add_argument('--constants', help='constants.py\'s file: the field with its factors')
    ap.add_argument('--fuel-comp', default=os.environ.get('RMC_FUEL_COMP'))
    ap.add_argument('--lines', type=int, default=24)
    ap.add_argument('--dirs', type=int, default=768)
    ap.add_argument('--samples', type=int, nargs='+', default=[50_000, 150_000, 400_000], help='states of the successive pilots')
    ap.add_argument('--seed', type=int, default=1)
    a = ap.parse_args()
    C = np.load(a.constants) if a.constants else None
    F = fr.Fast(a.tables, a.field, a.xs, fr.composition(a.fuel_comp), unit='production', factors=(C['ob'], C['factors'], C['k']) if C is not None else None)
    G, T = build(F, a.lines, a.dirs, np.random.default_rng(a.seed), a.samples)
    save(a.out, G, T)
    print(f'{T.p.size} boxes, root mean square weight {T.W:.4f}')


if __name__ == '__main__':
    main()
