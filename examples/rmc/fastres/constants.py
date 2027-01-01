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
from pathlib import Path

import numpy as np
import scipy.sparse as sp

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'snapfield')]
import chi as chimod                                      # noqa: E402
import fastres as fr                                      # noqa: E402
import first_flight as ff                                 # noqa: E402
import march                                              # noqa: E402
import snap_field as sf                                   # noqa: E402



def names(mix):
    """The stored rates: totals of the fuel, and fission and absorption of every nuclide."""
    return ['nf', 'flux', 'fuel:a'] + [f'{d.name}:{k}' for d, _ in mix.items for k in ('fa' if 18 in d.xs else 'a')]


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


def responses(data, mix, B):
    """[responses, energies of B] of the fuel, integrated over the bins: nu-fission and absorption macroscopic, the others per atom."""
    nu = lambda d: np.repeat(d.nubar(np.sqrt(B.e[1:] * B.e[:-1])), 2)
    out = []
    for n in names(mix):
        if n == 'nf':
            out.append(sum(N * nu(d) * B(d, micro(d, 'f')) for d, N in mix.items))
        elif n == 'flux':
            out.append(B.one)
        elif n == 'fuel:a':
            out.append(sum(N * B(d, micro(d, 'a')) for d, N in mix.items))
        else:
            nuc, k = n.split(':')
            out.append(B(data[nuc], micro(data[nuc], k)))
    return np.array(out)


class Points:
    """Lines that start in the fuel: n quasi-random points and directions in every representative region of the fuel."""

    def __init__(self, cell, m=4000):
        rep, _ = cell.representatives()
        self.reg = np.unique(rep[cell.mat == 1])
        h, rr = cell.P / cell.n, np.r_[0.0, cell.rr]
        self.box = []
        for r in self.reg:
            b, j = np.argwhere(cell.fuel == r)[0]
            x0, y0 = -cell.P / 2 + (b % cell.n) * h, -cell.P / 2 + (b // cell.n) * h
            x = x0 + h * np.arange(m + 1) / m
            lo, hi = self.span(x, y0, h, rr[j], rr[j + 1])
            z = np.maximum(hi - lo, 0.0)
            c = np.r_[0, np.cumsum(0.5 * (z[1:] + z[:-1]))]
            self.box.append((x, c / c[-1], y0, h, rr[j], rr[j + 1]))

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
        for i, (x, c, y0, h, r0, r1) in enumerate(self.box):
            u = qmc.Sobol(4, seed=seed + 7919 * i).random(n)
            q = np.interp(u[:, 0], c, x)
            lo, hi = self.span(q, y0, h, r0, r1)
            X.append(np.c_[q, lo + u[:, 1] * np.maximum(hi - lo, 0.0)])
            mu, ph = 2 * u[:, 2] - 1, 2 * np.pi * u[:, 3]
            s = np.sqrt(1 - mu * mu)
            O.append(np.c_[s * np.cos(ph), s * np.sin(ph), mu])
        return np.concatenate(X), np.concatenate(O), np.repeat(np.arange(len(self.box)), n)


def fluxes(F, pts, e, t, n, seed):
    """Mean first-flight flux [2, nE, representatives of the fuel] of the emission of tag t in the moderator and in the fuel."""
    X, O, g = pts(n, seed)
    return F.lines(X, O, g, pts.reg.size, e, (1.0 - t, float(t)), close=1.0 - t).transpose(0, 2, 1) / n


SRC = ((0, 0), (0, 1), (1, 1))                            # sources: scattering emission in the moderator, in the fuel, fission emission


def one(F, ob, a, rng, births):
    """One randomization: every integral by source and by the band of the source's bin, which the first flight keeps."""
    cell, mixes = F.cell, F.mixes
    NB = ob.size - 1
    bn = Bins(F.e, mixes, a.dlog, ob)
    bins = bn.e
    E, w = bn.E, bn.one
    band = np.repeat(F.bands(ob)[bn.parent], 2)
    G = sp.csr_matrix((np.ones(E.size), (band, np.arange(E.size))), (NB, E.size))
    sd = lambda: int(rng.integers(1 << 30))
    st = np.array([m.total(E) for m in mixes])
    res = dict(T=np.zeros((3, 2, NB, NB)), cut=np.zeros((3, NB)), loss=np.zeros((3, NB)), R=[], P=[])
    info = []
    pts = Points(cell)
    reg = pts.reg
    rep, _ = cell.representatives()
    V = np.array([cell.V[(rep == r) & (cell.mat == 1)].sum() for r in reg])
    rw = responses(F.data, mixes[1], bn)
    g = np.clip(np.searchsorted(births['ein'], E, side='right') - 1, 0, births['ein'].size - 2)
    H = sp.csr_matrix((np.ones(E.size), (g, np.arange(E.size))), (births['ein'].size - 1, E.size))
    below = [[(N * bn(d, micro(d, 's')), np.concatenate([ff.below(d, E[i:i + 4000], ob) for i in range(0, E.size, 4000)]).astype(np.float32)) for d, N in m.items] for m in mixes]
    total = [sum(N * (bn(d, micro(d, 's')) + bn(d, micro(d, 'a'))) for d, N in m.items) for m in mixes]
    absorb = [sum(N * bn(d, micro(d, 'a')) for d, N in m.items) for m in mixes]
    births_ = [N * np.repeat(d.nubar(np.sqrt(bins[1:] * bins[:-1])), 2) * bn(d, micro(d, 'f')) for d, N in mixes[1].items]
    for t in (0, 1):
        # the snapshots: the fluxes on single lines span the flux's dependence on energy
        X, O, _ = pts(-(-a.train // reg.size), sd())
        D = F.lines(X, O, np.arange(len(X)), len(X), E, (1.0 - t, float(t)), close=1.0 - t)
        i, B = ff.snapshots(np.concatenate(D[t:]).T, a.lanes, 1e-5)
        # what the snapshots miss, with few lines at every energy; where the fuel is thick the lines are short, and more of them
        # are needed (the capture is in the outermost microns)
        dev, r0 = np.empty((2, E.size, reg.size)), np.empty((2, E.size, reg.size))
        for c, n in ((st[1] < a.thick, a.rays), (st[1] >= a.thick, 16 * a.rays)):
            c, n, s_ = np.flatnonzero(c), n if t == 0 else n // 4, sd()
            r0[:, c] = fluxes(F, pts, E[c], t, n, s_)
            dev[:, c] = r0[:, c] - B[c] @ fluxes(F, pts, E[i], t, n, s_)
        y = fluxes(F, pts, E[i], t, a.many, sd())
        for src, (tag, ms) in enumerate(SRC):
            if tag != t:
                continue
            f = B @ y[ms] + dev[ms]                       # [nE, fuel representatives]
            info.append(float(np.abs(w @ dev[ms]).sum() / (w @ np.abs(r0[ms])).sum()))
            q = np.concatenate([np.where(cell.mat == ms, cell.V, 0) @ F.at_energy(E[j:j + 1000], t)[:, 0] for j in range(0, E.size, 1000)])
            fu = f @ V
            # the moderator's flux from conservation: its shape at the two energies, its size by the exact integrals of the bin (an
            # imbalance of 3e-6 per collision would be 1.5e-4 of the births after 45 collisions)
            fm = (q - st[1] * fu) / st[0]
            per = lambda z: z.reshape(-1, 2).sum(1)
            own = per(total[0] * fm)
            fm *= np.repeat(np.where(own != 0, (per(q * w) - per(total[1] * fu)) / np.where(own != 0, own, 1), 1.0), 2)
            for m, x in ((0, fm), (1, fu)):
                for (sg, c), (d, N) in zip(below[m], mixes[m].items):
                    res['T'][src, m] += G @ ((x * sg)[:, None] * np.diff(c, axis=1))
                    res['cut'][src] += G @ (x * sg * c[:, 0])
                res['loss'][src] += G @ (x * absorb[m])
            res['R'].append(np.array([G @ (f * r[:, None]) for r in rw]))                       # [responses, bands, representatives]
            # fission neutrons made by every nuclide, by incident group
            res['P'].append(np.array([H @ (x[:, None] * f) for x in births_]))
    res['R'], res['P'], res['reg'], res['info'], res['bins'] = np.array(res['R']), np.array(res['P']), reg, info, bn.w.size
    return res


def emission_bands(F, ob):
    """[material, band of the source's bin, band]: the scattering emission; a bin over a band edge is split by energy."""
    e, c, NB = F.e, F.cell, ob.size - 1
    Em = np.sqrt(e[1:] * e[:-1])
    Q = np.concatenate([F.at_energy(Em[i:i + 1000], 0)[:, 0] for i in range(0, e.size - 1, 1000)], 1) * Em            # E q, constant in a bin
    b, out = F.bands(ob), np.zeros((2, NB, NB))
    for m in (0, 1):
        q = np.where(c.mat == m, c.V, 0) @ Q
        for j in range(NB):
            out[m, :, j] = np.bincount(b, q * np.log(np.clip(e[1:], ob[j], ob[j + 1]) / np.clip(e[:-1], ob[j], ob[j + 1])), NB)
    return out


def rebalance(T, S):
    """Factors [moderator, fuel][bands] of the scattering emission for which its net in every band and material is zero, the
    fission emission unchanged: sum_b x_mb T_m + T_f = sum_b x_mb S. T [sources, material, source band, band], S [material, source band, band]."""
    NB = S.shape[1]
    A = np.zeros((2 * NB, 2 * NB))
    for m in (0, 1):
        for d in (0, 1):
            A[d * NB:(d + 1) * NB, m * NB:(m + 1) * NB] = -T[m, d].T
        A[m * NB:(m + 1) * NB, m * NB:(m + 1) * NB] += S[m].T
    rhs = T[2].sum(1).ravel()
    tot = S.sum(1).ravel()
    on = tot > 1e-12 * tot.sum()
    x = np.ones(2 * NB)
    x[on] = np.linalg.solve(A[np.ix_(on, on)], rhs[on] - A[np.ix_(on, ~on)] @ x[~on])
    return x.reshape(2, NB)


def spectra(F, xs, births, P):
    """[tag, fuel representatives, bins]: fission neutrons made per volume and eV by the first-flight flux."""
    e = F.e
    Em = np.sqrt(e[1:] * e[:-1])
    ge = births['ein']
    mid = np.sqrt(ge[1:] * ge[:-1])
    out = np.zeros((2, P.shape[3], Em.size))
    for j, (d, N) in enumerate(F.mixes[1].items):
        c = chimod.Chi(d.path, d.name)
        if not c.parts or P[:, j].max() == 0:
            continue
        x = c(mid, Em)
        s = x @ np.diff(e)
        x /= np.where(s > 0, s, 1)[:, None]
        out += np.einsum('tgr,ge->tre', P[:, j], x)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--tables', required=True)
    ap.add_argument('--field', required=True)
    ap.add_argument('--xs', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--reps', type=int, default=1)
    ap.add_argument('--rays', type=int, default=16, help='lines per region of the fuel at every energy')
    ap.add_argument('--dlog', type=float, default=0.05, help='variation of a total cross section inside an energy bin')
    ap.add_argument('--train', type=int, default=144, help='lines that train the snapshots')
    ap.add_argument('--thick', type=float, default=1.5, help='fuel total (1 / cm) from which 16 times as many lines are used')
    ap.add_argument('--lanes', type=int, default=120)
    ap.add_argument('--many', type=int, default=2 ** 12, help='lines per region at the snapshot energies')
    ap.add_argument('--bands', type=int, default=96, help='lethargy bands of the factors (run.py merges them for the balancing law)')
    ap.add_argument('--no-rebalance', action='store_true', help='keep the field as it is')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--fuel-comp', default=os.environ.get('RMC_FUEL_COMP'))
    a = ap.parse_args()
    F = fr.Fast(a.tables, a.field, a.xs, fr.composition(a.fuel_comp))
    RESP = names(F.mixes[1])
    i8 = RESP.index('U238:a')
    ob = ff.band_edges(a.bands)
    births = dict(ein=np.unique(np.r_[ob, np.geomspace(1e-5, 1e4, 19), np.geomspace(1e4, 2e7, 100)]))
    for d, _ in F.mixes[1].items:                         # laws without an evaluation stop here and not after the sweeps
        chimod.Chi(d.path, d.name)
    rng = np.random.default_rng(a.seed)
    rs, t0 = [], time.perf_counter()
    rep, _ = F.cell.representatives()
    reg = np.unique(rep[F.cell.mat == 1])
    V = np.array([F.cell.V[(rep == q) & (F.cell.mat == 1)].sum() for q in reg])
    for r in range(a.reps):
        rs.append(one(F, ob, a, rng, births))
        x = rs[-1]
        X, L = x['R'][:, 0].sum(1) @ V, (x['loss'] + x['cut']).sum(1)
        n_ = x.pop('bins')
        print(f'  {r + 1}: {n_} bins, production {X}  loss {L}  U238a {x["R"][:, i8].sum(1) @ V}  missed {[float("%.1e" % v) for v in x["info"]]}  {time.perf_counter() - t0:.0f} s', flush=True)
    S = emission_bands(F, ob)
    mean = {k: np.mean([x[k] for x in rs], 0) for k in ('T', 'cut', 'loss', 'R', 'P')}
    f = np.ones((2, ob.size - 1)) if a.no_rebalance else rebalance(mean['T'], S)
    h = np.stack([f[0], f[1], np.ones(ob.size - 1)])      # the factor of every source and band
    gb = np.clip(np.searchsorted(ob, np.sqrt(births['ein'][1:] * births['ein'][:-1]), side='right') - 1, 0, ob.size - 2)

    def tags(x):
        """The integrals of the two tags with the factors applied."""
        u = lambda y: np.stack([y[0] + y[1], y[2]])
        return dict(T=u(np.einsum('smbd,sb->smd', x['T'], h)), L=u(((x['loss'] + x['cut']) * h).sum(1)), R=u(np.einsum('srbq,sb->srq', x['R'], h)), P=u(np.einsum('sngq,sg->sngq', x['P'], h[:, gb])))
    m = tags(mean)
    each = [tags(x) for x in rs]
    n = max(a.reps, 2) ** 0.5
    sd = lambda k: np.std([x[k] for x in each], 0, ddof=1) / n if a.reps > 1 else np.zeros_like(each[0][k])
    X, Xs = m['R'][:, 0] @ V, np.array([x['R'][:, 0] @ V for x in each])
    k = X.sum() / F.births
    net = m['T'].sum(0) - np.einsum('mbd,mb->md', S, f)
    chi_ = spectra(F, a.xs, births, m['P'])
    if not np.isfinite(chi_).all():
        raise SystemExit('fission spectra not finite')
    np.savez(a.out, reg=reg, V=V, R=m['R'], R_se=sd('R'), names=RESP, T=m['T'], T_se=sd('T'), X=X, L=m['L'], L_se=sd('L'), births=chi_.astype(np.float32), ob=ob,
             factors=f, k=k if not a.no_rebalance else F.k)
    print('  factors of the scattering emission - 1, moderator and fuel, by band:\n', np.array2string(f - 1, precision=4, suppress_small=True, max_line_width=200))
    print(f'  X {X} L {m["L"]}; k {k:.6f} (the march\'s {F.k:.6f}), balance {X.sum() / m["L"].sum():.6f}; largest net left {np.abs(net).max():.1e}')
    tot = np.array([x['R'].sum(0) for x in each])
    if a.reps > 1:
        pin = tot @ V
        print('  relative standard error, pin total:', {x: float('%.1e' % v) for x, v in zip(RESP, pin.std(0, ddof=1) / n / np.maximum(pin.mean(0), 1e-300))})
        print('  largest of a region:', {x: float('%.1e' % v) for x, v in zip(RESP, (tot.std(0, ddof=1) / n / np.maximum(tot.mean(0), 1e-300)).max(1))})
        print('  of k: %.1e' % (Xs.sum(1).std(ddof=1) / n / X.sum()))


if __name__ == '__main__':
    main()
