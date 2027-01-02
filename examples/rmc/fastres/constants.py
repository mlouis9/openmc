"""First-flight constants of a frozen field for the fast residual: every quantity that is linear in the field, from sweeps.

For each source tag (scattering, fission) of the tables of fastres.py: the reaction rates of the field's first-flight flux in
every fuel region, the fission neutrons it makes there with their spectrum, the loss, and the balancing law of balance.py.
The flux is linear between two energies of every bin, and every cross section is integrated exactly. As in snapfield/first_flight.py the fuel's
flux is a combination of its values at some tens of snapshot energies, swept with many rays, plus what the combination
misses, measured with few rays at every energy; here for every region of the fuel.

    python3 constants.py --tables T.npz --field CC_DIR --xs XS --out C.npz [--reps 4]
"""
import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'snapfield')]
import chi as chimod                                      # noqa: E402
import fastres as fr                                      # noqa: E402
import first_flight as ff                                 # noqa: E402
import march                                              # noqa: E402
import snap_field as sf                                   # noqa: E402



def names(mixes):
    """The stored rates: totals of the fuel, and fission and absorption of every nuclide of any fuel."""
    nuc = {d.name: d for m in mixes[1:] for d, _ in m.items}
    return ['nf', 'flux', 'fuel:a'] + [f'{n}:{k}' for n, d in nuc.items() for k in ('fa' if 18 in d.xs else 'a')]


def fissile(mixes):
    """Names of the nuclides of the fuels that fission."""
    return list({d.name: 0 for m in mixes[1:] for d, _ in m.items if 18 in d.xs})


class Bins:
    """Two energies in every bin and the exact integrals of a pointwise cross section over the bin against the flux that is linear
    through its values at the two. The bins resolve the total cross section and so the flux; a partial one may vary more."""

    def __init__(self, tab, mixes, dlog, ob):
        # the emission's bins, split where a total cross section varies by more than dlog and where the share of a collision's outgoing
        # energies below a band edge has a kink: at the edge, and where the window of a nuclide leaves it
        al = [((d.A - 1) / (d.A + 1)) ** 2 for m in mixes for d, _ in m.items]
        kinks = np.concatenate([ob] + [ob / a for a in al if a > 1e-3])
        e = np.unique(np.r_[tab, kinks[(kinks > tab[0]) & (kinks < tab[-1])], sf.fine_bins(np.array([tab[0], tab[-1]]), mixes, [d.E for m in mixes for d, _ in m.items], dlog, 0.01)])
        e = e[np.r_[True, np.diff(np.log(e)) > 1e-10]]
        self.parent = np.clip(np.searchsorted(tab, np.sqrt(e[1:] * e[:-1]), side='right') - 1, 0, tab.size - 2)
        self.e, self.w = e, np.diff(e)
        self.a, self.b = e[:-1] + 0.5 * (1 - 3 ** -0.5) * self.w, e[1:] - 0.5 * (1 - 3 ** -0.5) * self.w
        self.E = np.stack([self.a, self.b], 1).ravel()
        self.one = np.repeat(0.5 * self.w, 2)
        self.kept = {}

    def micro(self, d, kind):
        """The weights of a cross section of nuclide d (see micro below), kept."""
        if (d.name, kind) not in self.kept:
            self.kept[d.name, kind] = self(d, micro(d, kind))
        return self.kept[d.name, kind]

    def prepare(self, nuclides, threads):
        """All that micro will be asked for, in threads."""
        todo = [(d, k) for d in nuclides for k in ('s', 'a') + (('f',) if 18 in d.xs else ())]
        with ThreadPoolExecutor(threads) as pool:
            list(pool.map(lambda q: self.micro(*q), todo))

    def __call__(self, d, y):
        """Weights of the fluxes at self.E for the cross section y on the grid d.E (zero below and above it)."""
        x = d.E
        h, s = np.diff(x), np.diff(y)
        # integrals of y and of y (E - x_i) over the grid's intervals up to E
        c0 = np.r_[0, np.cumsum(h * (y[:-1] + 0.5 * s))]
        c1 = np.r_[0, np.cumsum(h * (x[:-1] * (y[:-1] + 0.5 * s) + h * (0.5 * y[:-1] + s / 3)))]
        E = np.clip(self.e, x[0], x[-1])
        i = np.clip(np.searchsorted(x, E, side='right') - 1, 0, x.size - 2)
        t = E - x[i]
        g = s[i] / h[i] if (h > 0).all() else np.where(h[i] > 0, s[i] / np.where(h[i] > 0, h[i], 1), 0)
        I0 = c0[i] + t * (y[i] + 0.5 * g * t)
        I1 = c1[i] + t * (x[i] * (y[i] + 0.5 * g * t) + t * (0.5 * y[i] + g * t / 3))
        m0, m1 = np.diff(I0), np.diff(I1)
        v = self.b - self.a
        return np.stack([(self.b * m0 - m1) / v, (m1 - self.a * m0) / v], 1).ravel()


def micro(d, kind):
    """A cross section of nuclide d on its grid: s elastic, f fission, c capture, a absorption."""
    z = np.zeros(d.E.size)
    f = d.xs.get(18, z)
    c = sum((d.xs[m] for m in d.xs if m == 102 or 103 <= m <= 117), z)
    return dict(s=d.xs.get(2, z), f=f, c=c, a=c + f)[kind]


def responses(data, mix, B, names):
    """[responses, energies of B] of one fuel, integrated over the bins: nu-fission and absorption macroscopic, the others per atom
    (zero for a nuclide that it does not hold)."""
    nu = lambda d: np.repeat(d.nubar(np.sqrt(B.e[1:] * B.e[:-1])), 2)
    out, has = [], {d.name for d, _ in mix.items}
    for n in names:
        if n == 'nf':
            out.append(sum(N * nu(d) * B.micro(d, 'f') for d, N in mix.items if 18 in d.xs))
        elif n == 'flux':
            out.append(B.one)
        elif n == 'fuel:a':
            out.append(sum(N * B.micro(d, 'a') for d, N in mix.items))
        else:
            nuc, k = n.split(':')
            out.append(B.micro(data[nuc], k) if nuc in has else np.zeros(B.E.size))
    return np.array(out)


class Points:
    """Lines that start in the fuel: n quasi-random points and directions in every representative region of the fuel."""

    def __init__(self, cell, m=4000):
        rep, _ = cell.representatives()
        self.reg = np.unique(rep[cell.mat > 0])
        h, rr = cell.p / cell.nl, np.r_[0.0, cell.rr]
        where = np.full(cell.R, -1)
        b_, j_ = np.nonzero(cell.fuel >= 0)
        where[cell.fuel[b_, j_]] = b_
        self.box = []
        for r in self.reg:
            b, j = where[r], cell.ring[r]
            cx, cy = cell.centre(b)                       # coordinates from the pin's axis
            x0, y0 = (b % cell.N[0]) * h - 0.5 * cell.L[0] - cx, (b // cell.N[0]) * h - 0.5 * cell.L[1] - cy
            x = x0 + h * np.arange(m + 1) / m
            lo, hi = self.span(x, y0, h, rr[j], rr[j + 1])
            z = np.maximum(hi - lo, 0.0)
            c = np.r_[0, np.cumsum(0.5 * (z[1:] + z[:-1]))]
            self.box.append((x, c / c[-1], y0, h, rr[j], rr[j + 1], cx, cy))

    @staticmethod
    def span(x, y0, h, a, b):
        """The part [lo, hi] of the mesh cell's side y0 .. y0 + h that lies in the ring a < r < b at x. A cell does not cross an axis
        (even mesh), so it is one piece."""
        o, i = np.sqrt(np.maximum(b * b - x * x, 0.0)), np.sqrt(np.maximum(a * a - x * x, 0.0))
        if y0 >= -1e-12:
            return np.maximum(y0, i), np.minimum(y0 + h, o)
        return np.maximum(y0, -o), np.minimum(y0 + h, -i)

    def __call__(self, n, seed):
        from scipy.stats import qmc
        X, O = [], []
        for i, (x, c, y0, h, r0, r1, cx, cy) in enumerate(self.box):
            u = qmc.Sobol(4, seed=seed + 7919 * i).random(n)
            q = np.interp(u[:, 0], c, x)
            lo, hi = self.span(q, y0, h, r0, r1)
            X.append(np.c_[q + cx, cy + lo + u[:, 1] * np.maximum(hi - lo, 0.0)])
            mu, ph = 2 * u[:, 2] - 1, 2 * np.pi * u[:, 3]
            s = np.sqrt(1 - mu * mu)
            O.append(np.c_[s * np.cos(ph), s * np.sin(ph), mu])
        return np.concatenate(X), np.concatenate(O), np.repeat(np.arange(len(self.box)), n)


class Faces:
    """Lines through the interfaces of the pins: the net current across each from pairs of directions that are each other's mirror image
    in the face, so that its noise is that of the difference of the two pins. One face of those that the symmetries map onto each
    other, if it separates two orbits; the outer faces have no net current."""

    def __init__(self, cell):
        mx, my = (n // 2 for n in cell.pins) if cell.npins > 1 else (1, 1)
        place = lambda sw, p: (p % mx) * mx + p // mx if sw else p          # the swap is the only map that moves pins of the problem
        swaps = {m[1] for m in cell.maps}
        seen = {}
        for p in range(mx * my):
            for q, d in ((p + 1, 0), (p + mx, 1)):
                if (d == 0 and p % mx == mx - 1) or q >= mx * my:
                    continue
                key = min(tuple(sorted((place(s, p), place(s, q)))) for s in swaps)
                seen.setdefault(key, [p, q, d, 0])[3] += 1
        self.f = [v for v in seen.values() if cell.orbit[v[0]] != cell.orbit[v[1]]] if cell.npins > 1 else []
        self.size, h = len(self.f), float(cell.V.sum()) / (cell.npins * cell.p ** 2)
        self.at = np.array([[((p % mx) + (1.0 if d == 0 else 0.0)) * cell.p, ((p // mx) + (1.0 if d == 1 else 0.0)) * cell.p] for p, _, d, _ in self.f]).reshape(-1, 2)
        self.p = cell.p
        # leakage out of every orbit per unit net current across every face
        self.out = np.zeros((cell.orbits, self.size))
        for i, (p, q, _, m) in enumerate(self.f):
            self.out[cell.orbit[p], i] += m * cell.p * h
            self.out[cell.orbit[q], i] -= m * cell.p * h

    def __call__(self, n, seed):
        """Points, directions and groups (face, then the same with the direction mirrored) of n pairs per face."""
        from scipy.stats import qmc
        X, O = [], []
        for i, (_, _, d, _) in enumerate(self.f):
            u = qmc.Sobol(3, seed=seed + 104729 * i).random(n)
            x = self.at[i] + np.where(np.arange(2) == d, 0.0, u[:, :1] * self.p)
            c, s, ph = np.sqrt(u[:, 1]), np.sqrt(1 - u[:, 1]), 2 * np.pi * u[:, 2]
            a, b, z = c, s * np.cos(ph), s * np.sin(ph)
            for sign in (1, -1):
                X.append(x)
                O.append(np.c_[sign * a, b, z] if d == 0 else np.c_[b, sign * a, z])
        return np.concatenate(X), np.concatenate(O), np.repeat(np.arange(2 * self.size), n)

    def currents(self, F, e, t, n, seed):
        """Net current per unit area [classes of the source, nE, faces] of the first-flight flux of the emission of tag t."""
        X, O, g = self(n, seed)
        y = F.lines(X, O, g, 2 * self.size, e, (1.0 - t, float(t)), close=1.0 - t).transpose(0, 2, 1) / n
        return 0.25 * (y[:, :, ::2] - y[:, :, 1::2])


def snapshots(D, L, cond, most=16000):
    """first_flight.snapshots for a large single precision array D [energies, integrals]: indices i and B with D ~ B D[i]. The
    candidates are at most `most` of the energies; B is formed in pieces."""
    from scipy.linalg import pinv, qr
    s = np.maximum(np.sqrt(np.einsum('ij,ij->i', D, D, dtype=float)), 1e-300)
    c = np.arange(0, len(D), -(-len(D) // most))
    p = qr((D[c] / s[c, None]).T, mode='r', pivoting=True)[1]
    i = np.sort(c[p[:L]])
    G = pinv((D[i] / s[i, None]).T, rtol=cond)            # [snapshots, integrals]
    B = np.concatenate([(D[j:j + 8000] / s[j:j + 8000, None]) @ G.T for j in range(0, len(D), 8000)])
    return i, B * s[:, None] / s[i]


def fluxes(F, pts, e, t, n, seed):
    """Mean first-flight flux [classes of the source, nE, representatives of the fuel] of the emission of tag t."""
    X, O, g = pts(n, seed)
    return F.lines(X, O, g, pts.reg.size, e, (1.0 - t, float(t)), close=1.0 - t).transpose(0, 2, 1) / n


def one(F, ob, a, rng, births, RESP):
    """One randomization: every integral by source and by the band of the source's bin, which the first flight keeps. Sources: the
    scattering emission of every class of regions (Cell._classes: the moderator and the fuel of every orbit of pins), then the fission
    emission. Destinations: the classes."""
    cell, mixes, nm = F.cell, F.mixes, len(F.mixes)
    nc, cm, co = cell.cls_mat.size, cell.cls_mat, cell.cls_orbit
    NB = ob.size - 1
    bn = Bins(F.e, mixes, a.dlog, ob)
    bins = bn.e
    E, w = bn.E, bn.one
    band = np.repeat(F.bands(ob)[bn.parent], 2)
    sd = lambda: int(rng.integers(1 << 30))
    st = np.array([m.total(E) for m in mixes])
    pts, faces = Points(cell), Faces(cell)
    reg = pts.reg
    rep, _ = cell.representatives()
    fuel = cell.mat > 0
    V = np.bincount(np.searchsorted(reg, rep[fuel]), cell.V[fuel], reg.size)
    of = [np.flatnonzero(cell.cls[reg] == c) for c in range(nc)]
    fc, mc = np.flatnonzero(cm > 0), np.flatnonzero(cm == 0)
    nuc = {d.name: d for m in mixes for d, _ in m.items}
    bn.prepare(nuc.values(), a.threads)
    rw = [None] + [responses(F.data, m, bn, RESP) for m in mixes[1:]]
    fis = fissile(mixes)
    g = np.clip(np.searchsorted(births['ein'], E, side='right') - 1, 0, births['ein'].size - 2)
    NG = births['ein'].size - 1
    total = [sum(N * (bn.micro(d, 's') + bn.micro(d, 'a')) for d, N in m.items) for m in mixes]
    absorb = [sum(N * bn.micro(d, 'a') for d, N in m.items) for m in mixes]
    sigs = {n: bn.micro(d, 's') for n, d in nuc.items()}
    births_ = [[(fis.index(d.name), N * np.repeat(d.nubar(np.sqrt(bins[1:] * bins[:-1])), 2) * bn.micro(d, 'f')) for d, N in m.items if d.name in fis] for m in mixes]
    res = dict(T=np.zeros((nc + 1, nc, NB, NB)), cut=np.zeros((nc + 1, NB)), loss=np.zeros((nc + 1, NB)), R=np.zeros((nc + 1, len(RESP), NB, reg.size)),
               P=np.zeros((nc + 1, len(fis), NG, reg.size)))
    info = []
    # lines per region: a pin of a lattice has up to eight times the regions of a pin cell with its symmetries, for the same lines per pin
    few = 2 ** int(round(np.log2(max(1.0, reg.size / (F.cell.npins * a.regions)))))
    rays, many, thick = max(a.rays // few, 2), max(a.many // few, 64), max(16 // few, 8)
    hard = st[1:].max(0) >= a.thick                       # where a fuel is thick the lines are short, and more of them are needed (the capture is in the outermost microns)
    per = lambda z: z.reshape(-1, 2).sum(1)
    chunk = max(200, min(a.chunk, int(1.2e7 / (nc * reg.size))))         # 200 MB in an array of the fluxes
    for t in (0, 1):
        src = [nc] if t else list(range(nc))
        take = (lambda y: y.sum(0, keepdims=True)) if t else (lambda y: y)
        # the snapshots: the fluxes on single lines span the flux's dependence on energy
        X, O, _ = pts(max(1, -(-a.train // reg.size)), sd())
        if len(X) > a.train + a.train // 8:
            k = np.random.default_rng(sd()).choice(len(X), a.train, replace=False)
            X, O = X[k], O[k]

        def basis(X, O):
            D = take(F.lines(X, O, np.arange(len(X)), len(X), E, (1.0 - t, float(t)), close=1.0 - t, by_material=True, dtype=np.float32))     # alike sources add nothing
            return snapshots(D.reshape(-1, E.size).T, a.lanes, 1e-5)
        i, B = basis(X, O)
        groups = [(c, n if t == 0 or cell.npins > 1 else max(n // 4, 2), sd()) for c, n in ((~hard, rays), (hard, thick * rays))]
        base = [take(fluxes(F, pts, E[i], t, n, s_)) for _, n, s_ in groups]
        y = take(fluxes(F, pts, E[i], t, many, sd()))
        if faces.size:
            # a basis of their own: lines that start outside the fuel would spoil the one above
            sf_, nf = sd(), a.face_rays
            if_, Bf = basis(*faces(max(1, -(-a.train // (2 * faces.size))), sd())[:2])
            jb, jy = take(faces.currents(F, E[if_], t, nf, sf_)), take(faces.currents(F, E[if_], t, a.face_many, sd()))
        miss = np.zeros((len(src), 2))
        for e0 in range(0, E.size, 2 * chunk):          # what the snapshots miss, with few lines at every energy
            e_ = slice(e0, min(E.size, e0 + 2 * chunk))
            n = e_.stop - e0
            f = np.empty((len(src), n, reg.size))
            for (c, nl, s_), z in zip(groups, base):
                c = np.flatnonzero(c[e_])
                if c.size:
                    r0 = take(fluxes(F, pts, E[e0 + c], t, nl, s_))
                    for q in range(len(src)):
                        d_ = r0[q] - B[e0 + c] @ z[q]
                        f[q, c] = B[e0 + c] @ y[q] + d_
                        miss[q] += np.abs(w[e0 + c] @ d_).sum(), (w[e0 + c] @ np.abs(r0[q])).sum()
            leak = np.zeros((len(src), cell.orbits, n))
            if faces.size:
                j0 = take(faces.currents(F, E[e_], t, nf, sf_))
                for q in range(len(src)):
                    leak[q] = faces.out @ (j0[q] + Bf[e_] @ (jy[q] - jb[q])).T
            pieces = lambda z: np.r_[0, np.flatnonzero(np.diff(z[e_])) + 1, n]
            cut_, cug = pieces(band), pieces(g)
            # of every material: collisions' outgoing neutrons by band, those below the lowest edge
            lower = {k: ff.below(d, E[e_], ob) * sigs[k][e_][:, None] for k, d in nuc.items()}
            out = [sum(N * lower[d.name] for d, N in m.items) for m in mixes]
            em = F.emission(E[e_], t)
            fl = np.zeros((len(src), nc, n))              # the flux of every class
            for q, sc in enumerate(src):
                for c in fc:
                    fl[q, c] = f[q][:, of[c]] @ V[of[c]]
                qo = np.zeros((cell.orbits, n))           # emission of every orbit
                np.add.at(qo, co if t else co[sc:sc + 1], em if t else em[sc:sc + 1])
                for c in mc:
                    # the moderator's flux from the conservation of every orbit's pin cells: its shape at the two energies, its level by the exact
                    # integrals of the bin (an imbalance of 3e-6 per collision would be 1.5e-4 of the births after 45 collisions)
                    o = co[c]
                    own = [k for k in fc if co[k] == o]
                    r = qo[o] - leak[q, o]
                    x = (r - sum(st[cm[k]][e_] * fl[q, k] for k in own)) / st[0][e_]
                    left = per(r * w[e_]) - sum(per(total[cm[k]][e_] * fl[q, k]) for k in own) - per(total[0][e_] * x)
                    fl[q, c] = x + np.repeat(left / per(total[0][e_]), 2)
                for c in fc:
                    m, y_ = cm[c], f[q][:, of[c]]
                    R_, P_ = np.zeros((len(RESP), NB, of[c].size)), np.zeros((len(fis), NG, of[c].size))
                    for b0, b1 in zip(cut_[:-1], cut_[1:]):
                        R_[:, band[e0 + b0]] = rw[m][:, e0 + b0:e0 + b1] @ y_[b0:b1]
                    if births_[m]:
                        k, x = [k for k, _ in births_[m]], np.array([x[e_] for _, x in births_[m]])
                        for b0, b1 in zip(cug[:-1], cug[1:]):        # fission neutrons made by every nuclide, by incident group
                            P_[k, g[e0 + b0]] = x[:, b0:b1] @ y_[b0:b1]
                    res['R'][sc][:, :, of[c]] += R_
                    res['P'][sc][:, :, of[c]] += P_
            for c in range(nc):
                x = fl[:, c].T                            # [nE, sources]
                for b0, b1 in zip(cut_[:-1], cut_[1:]):
                    b = band[e0 + b0]
                    z = x[b0:b1].T @ out[cm[c]][b0:b1]
                    res['T'][src, c, b] += np.diff(z, axis=1)
                    res['cut'][src, b] += z[:, 0]
                    res['loss'][src, b] += x[b0:b1].T @ absorb[cm[c]][e0 + b0:e0 + b1]
        info += list(miss[:, 0] / np.maximum(miss[:, 1], 1e-300))
    res.update(reg=reg, info=info, bins=bn.w.size, V=V)
    return res


def emission_bands(F, ob):
    """[class, band of the source's bin, band]: the scattering emission; a bin over a band edge is split by energy."""
    e, NB, nm = F.e, ob.size - 1, F.cell.cls_mat.size
    Em = np.sqrt(e[1:] * e[:-1])
    Q = F.emission(Em, 0) * Em                            # E q, constant in a bin
    b, out = F.bands(ob), np.zeros((nm, NB, NB))
    for m, q in enumerate(Q):
        for j in range(NB):
            out[m, :, j] = np.bincount(b, q * np.log(np.clip(e[1:], ob[j], ob[j + 1]) / np.clip(e[:-1], ob[j], ob[j + 1])), NB)
    return out


def rebalance(T, S):
    """Factors [class][bands] of the scattering emission for which its net in every band and class is zero, the fission emission
    unchanged: sum_b x_mb T_m + T_f = sum_b x_mb S. T [sources, class, source band, band], S [class, source band, band]."""
    nm, NB = S.shape[:2]
    A = np.zeros((nm * NB, nm * NB))
    for m in range(nm):
        for d in range(nm):
            A[d * NB:(d + 1) * NB, m * NB:(m + 1) * NB] = -T[m, d].T
        A[m * NB:(m + 1) * NB, m * NB:(m + 1) * NB] += S[m].T
    rhs = T[nm].sum(1).ravel()
    tot = S.sum(1).ravel()
    on = tot > 1e-12 * tot.sum()
    x = np.ones(nm * NB)
    x[on] = np.linalg.solve(A[np.ix_(on, on)], rhs[on] - A[np.ix_(on, ~on)] @ x[~on])
    return x.reshape(nm, NB)


def spectra(e, nuclides, ein, P):
    """[tag, fuel representatives, bins of e]: fission neutrons made per volume and eV, from those made by every nuclide by incident
    group, P [tag, nuclide, group of ein, representative]."""
    Em = np.sqrt(e[1:] * e[:-1])
    mid = np.sqrt(ein[1:] * ein[:-1])
    out = np.zeros((P.shape[0], P.shape[3], Em.size))
    for j, d in enumerate(nuclides):
        if P[:, j].max() == 0:
            continue
        x = chimod.Chi(d.path, d.name)(mid, Em)
        s = x @ np.diff(e)
        x /= np.where(s > 0, s, 1)[:, None]
        out += np.einsum('tgr,ge->tre', P[:, j], x, optimize=True)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--tables', required=True)
    ap.add_argument('--field', required=True)
    ap.add_argument('--xs', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--reps', type=int, default=1)
    ap.add_argument('--rays', type=int, default=4, help='lines per region of the fuel at every energy')
    ap.add_argument('--dlog', type=float, default=0.05, help='variation of a total cross section inside an energy bin')
    ap.add_argument('--train', type=int, default=192, help='lines that train the snapshots')
    ap.add_argument('--thick', type=float, default=1.5, help='fuel total (1 / cm) from which 16 times as many lines are used')
    ap.add_argument('--lanes', type=int, default=192, help='snapshot energies')
    ap.add_argument('--many', type=int, default=2 ** 12, help='lines per region at the snapshot energies')
    ap.add_argument('--regions', type=int, default=40, help='regions per pin for which the numbers of lines are meant; fewer lines per region if there are more')
    ap.add_argument('--face-rays', type=int, default=16, help='pairs of lines per interface of two pins at every energy')
    ap.add_argument('--face-many', type=int, default=2 ** 16, help='at the snapshot energies (in water the fast fission neutrons reach over several pins: 2 ** 12 left errors of 1e-4 in the law)')
    ap.add_argument('--chunk', type=int, default=5000, help='bins at once (fewer in a large lattice)')
    ap.add_argument('--bands', type=int, default=96, help='lethargy bands of the factors (run.py merges them for the balancing law)')
    ap.add_argument('--no-rebalance', action='store_true', help='keep the field as it is')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--threads', type=int, default=int(os.environ.get('OMP_NUM_THREADS', 0)) or os.cpu_count(), help='for what numpy does')
    ap.add_argument('--fuel-comp', default=os.environ.get('RMC_FUEL_COMP'))
    a = ap.parse_args()
    F = fr.Fast(a.tables, a.field, a.xs, fr.composition(a.fuel_comp))
    RESP, nm = names(F.mixes), F.cell.cls_mat.size
    i8 = RESP.index('U238:a')
    ob = ff.band_edges(a.bands)
    births = dict(ein=np.unique(np.r_[ob, np.geomspace(1e-5, 1e4, 19), np.geomspace(1e4, 2e7, 100)]))
    fis = fissile(F.mixes)
    for n in fis:                                         # laws without an evaluation stop here and not after the sweeps
        chimod.Chi(F.data[n].path, n)
    rng = np.random.default_rng(a.seed)
    rs, t0 = [], time.perf_counter()
    for r in range(a.reps):
        rs.append(one(F, ob, a, rng, births, RESP))
        x = rs[-1]
        reg, V = x['reg'], x['V']
        X, L = x['R'][:, 0].sum(1) @ V, (x['loss'] + x['cut']).sum(1)
        n_ = x.pop('bins')
        print(f'  {r + 1}: {n_} bins, production {X}  loss {L}  U238a {x["R"][:, i8].sum(1) @ V}  missed {[float("%.1e" % v) for v in x["info"]]}  {time.perf_counter() - t0:.0f} s', flush=True)
    S = emission_bands(F, ob)
    mean = {k: np.mean([x[k] for x in rs], 0) for k in ('T', 'cut', 'loss', 'R', 'P')}
    f = np.ones((nm, ob.size - 1)) if a.no_rebalance else rebalance(mean['T'], S)
    h = np.r_[f, np.ones((1, ob.size - 1))]      # the factor of every source and band
    gb = np.clip(np.searchsorted(ob, np.sqrt(births['ein'][1:] * births['ein'][:-1]), side='right') - 1, 0, ob.size - 2)

    def tags(x):
        """The integrals of the two tags with the factors applied."""
        u = lambda y: np.stack([y[:-1].sum(0), y[-1]])
        return dict(T=u(np.einsum('smbd,sb->smd', x['T'], h)), L=u(((x['loss'] + x['cut']) * h).sum(1)), R=u(np.einsum('srbq,sb->srq', x['R'], h)), P=u(np.einsum('sngq,sg->sngq', x['P'], h[:, gb])))
    m = tags(mean)
    each = [tags(x) for x in rs]
    n = max(a.reps, 2) ** 0.5
    sd = lambda k: np.std([x[k] for x in each], 0, ddof=1) / n if a.reps > 1 else np.zeros_like(each[0][k])
    X, Xs = m['R'][:, 0] @ V, np.array([x['R'][:, 0] @ V for x in each])
    k = X.sum() / F.births
    net = m['T'].sum(0) - np.einsum('mbd,mb->md', S, f)
    chi_ = spectra(F.e, [F.data[n] for n in fis], births['ein'], m['P'])
    if not np.isfinite(chi_).all():
        raise SystemExit('fission spectra not finite')
    np.savez(a.out, reg=reg, V=V, mat=F.cell.mat[reg], pin=F.cell.pin[reg], cls=F.cell.cls[reg], R=m['R'], R_se=sd('R'), names=RESP, T=m['T'], T_se=sd('T'), X=X, L=m['L'], L_se=sd('L'), births=chi_.astype(np.float32), ob=ob,
             factors=f, k=k if not a.no_rebalance else F.k,
             # by class and band of the source, per unit of its scattering emission: the collisions' outgoing neutrons, and the rates (run.py, Importance)
             step=(mean['T'][:nm] / np.maximum(S.sum(2), 1e-300)[:, None, :, None]).astype(np.float32), rates=(mean['R'][:nm] @ V / np.maximum(S.sum(2), 1e-300)[:, None, :]).astype(np.float32),
             births_step=mean['T'][nm].sum(1), births_rates=mean['R'][nm].sum(1) @ V, source=S.sum(2))
    print('  factors of the scattering emission - 1, by class (moderator and fuel of every orbit of pins) and band:\n', np.array2string(f - 1, precision=4, suppress_small=True, max_line_width=200))
    print(f'  X {X} L {m["L"]}; k {k:.6f} (the march\'s {F.k:.6f}), balance {X.sum() / m["L"].sum():.6f}; largest net left {np.abs(net).max():.1e}')
    tot = np.array([x['R'].sum(0) for x in each])
    if a.reps > 1:
        pin = tot @ V
        print('  relative standard error, pin total:', {x: float('%.1e' % v) for x, v in zip(RESP, pin.std(0, ddof=1) / n / np.maximum(pin.mean(0), 1e-300))})
        print('  largest of a region:', {x: float('%.1e' % v) for x, v in zip(RESP, (tot.std(0, ddof=1) / n / np.maximum(tot.mean(0), 1e-300)).max(1))})
        print('  of k: %.1e' % (Xs.sum(1).std(ddof=1) / n / X.sum()))


if __name__ == '__main__':
    main()
