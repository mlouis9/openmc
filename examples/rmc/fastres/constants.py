"""First-flight constants of a frozen field for the fast residual: every quantity that is linear in the field, from sweeps.

For each source tag (scattering, fission) of the tables of fastres.py: the reaction rates of the field's first-flight flux in
every fuel region, the fission neutrons it makes there with their spectrum, the loss, and the balancing law of balance.py.
Energies are drawn within the bins, so the integrals over energy are unbiased. As in snapfield/first_flight.py the fuel's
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


def responses(data, mix, E):
    """[responses, nE] of the fuel: nu-fission and absorption macroscopic, the others per atom (flux: one)."""
    out = []
    for n in names(mix):
        if n == 'nf':
            out.append(mix.nufission(E))
        elif n == 'flux':
            out.append(np.ones(E.size))
        elif n == 'fuel:a':
            out.append(mix.absorption(E))
        else:
            nuc, k = n.split(':')
            d = data[nuc]
            out.append(dict(f=d.fission, c=d.capture, a=lambda x: d.capture(x) + d.fission(x))[k](E))
    return np.array(out)


class Points:
    """Lines that start in the fuel: n quasi-random points and directions in every representative region of the fuel."""

    def __init__(self, cell, m=4000):
        rep, _ = cell.representatives()
        self.reg = np.unique(rep[cell.mat == 1])
        h, R = cell.P / cell.n, cell.rr[-1]
        self.box = []
        for r in self.reg:
            b = np.flatnonzero((cell.fuel == r).any(1))[0]
            x0, y0 = -cell.P / 2 + (b % cell.n) * h, -cell.P / 2 + (b // cell.n) * h
            x = x0 + h * np.arange(m + 1) / m
            top = np.sqrt(np.maximum(R * R - x * x, 0.0))
            lo, hi = np.maximum(y0, -top), np.minimum(y0 + h, top)
            z = np.maximum(hi - lo, 0.0)
            c = np.r_[0, np.cumsum(0.5 * (z[1:] + z[:-1]))]
            self.box.append((x, c / c[-1], y0, h, R))

    def __call__(self, n, seed):
        from scipy.stats import qmc
        X, O = [], []
        for i, (x, c, y0, h, R) in enumerate(self.box):
            u = qmc.Sobol(4, seed=seed + 7919 * i).random(n)
            q = np.interp(u[:, 0], c, x)
            top = np.sqrt(np.maximum(R * R - q * q, 0.0))
            lo, hi = np.maximum(y0, -top), np.minimum(y0 + h, top)
            X.append(np.c_[q, lo + u[:, 1] * (hi - lo)])
            mu, ph = 2 * u[:, 2] - 1, 2 * np.pi * u[:, 3]
            s = np.sqrt(1 - mu * mu)
            O.append(np.c_[s * np.cos(ph), s * np.sin(ph), mu])
        return np.concatenate(X), np.concatenate(O), np.repeat(np.arange(len(self.box)), n)


def fluxes(F, pts, e, t, n, seed):
    """Mean first-flight flux [nE, representatives of the fuel] of the emission of tag t at the energies e."""
    X, O, g = pts(n, seed)
    return F.lines(X, O, g, pts.reg.size, e, (1.0 - t, float(t)), close=1.0 - t).T / n


def one(F, ob, a, rng, births):
    cell, mixes, bins = F.cell, F.mixes, F.e
    NB = ob.size - 1
    w = np.diff(bins)
    u = rng.random(w.size)
    E = np.stack([bins[:-1] + u * w, bins[1:] - u * w], 1).ravel()
    w = np.repeat(0.5 * w, 2)
    sd = lambda: int(rng.integers(1 << 30))
    res = dict(T=np.zeros((2, 2, NB)), cut=np.zeros(2), loss=np.zeros(2))
    st = np.array([m.total(E) for m in mixes])
    rep, _ = cell.representatives()
    info = []
    pts = Points(cell)
    reg = pts.reg
    for t in (0, 1):
        q = np.concatenate([cell.V @ F.at_energy(E[i:i + 1000], t)[:, 0] for i in range(0, E.size, 1000)])
        # the snapshots: the fluxes on single lines span the flux's dependence on energy
        X, O, _ = pts(16, sd())
        i, B = ff.snapshots(F.lines(X, O, np.arange(len(X)), len(X), E, (1.0 - t, float(t)), close=1.0 - t).T, a.lanes, 1e-5)
        # what the snapshots miss, with few lines at every energy; where the fuel is thick the lines are short, and more of them
        # are needed (the capture is in the outermost microns)
        dev, r0 = np.empty((E.size, reg.size)), np.empty((E.size, reg.size))
        for c, n in ((st[1] < a.thick, a.rays), (st[1] >= a.thick, 16 * a.rays)):
            c, n, s_ = np.flatnonzero(c), n if t == 0 else n // 4, sd()
            r0[c] = fluxes(F, pts, E[c], t, n, s_)
            dev[c] = r0[c] - B[c] @ fluxes(F, pts, E[i], t, n, s_)
        y = fluxes(F, pts, E[i], t, a.many, sd())
        f = B @ y + dev                                   # [nE, fuel representatives]
        info += [float(np.abs(w @ dev).sum() / (w @ np.abs(r0)).sum()), float(((np.abs(B) @ y) / np.maximum(B @ y, 1e-300)).max())]
        V = np.array([cell.V[(rep == r) & (cell.mat == 1)].sum() for r in reg])
        fu = (f @ V)
        fm = (q - st[1] * fu) / st[0]                     # conservation at every energy
        for m, x in ((0, fm * w), (1, fu * w)):
            for k in range(0, E.size, 4000):
                e_, x_ = E[k:k + 4000], x[k:k + 4000]
                for d, N in mixes[m].items:
                    c, v = ff.below(d, e_, ob), x_ * N * d.on(2, e_)
                    res['T'][t, m] += v @ np.diff(c, axis=1)
                    res['cut'][t] += v @ c[:, 0]
            res['loss'][t] += x @ mixes[m].absorption(E)
        res.setdefault('R', []).append((responses(F.data, mixes[1], E) * w) @ f)                     # [responses, reps], per volume
        # fission neutrons made by every nuclide, by incident group
        g = np.clip(np.searchsorted(births['ein'], E, side='right') - 1, 0, births['ein'].size - 2)
        G = births['ein'].size - 1
        P = []
        for d, N in mixes[1].items:
            v = (N * d.nubar(E) * d.fission(E) * w)[:, None] * f
            P.append(np.array([np.bincount(g, v[:, r], G) for r in range(reg.size)]).T)              # [groups, reps]
        res.setdefault('P', []).append(np.array(P))
    res['R'], res['P'], res['reg'], res['info'] = np.array(res['R']), np.array(res['P']), reg, info
    return res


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
    ap.add_argument('--reps', type=int, default=4)
    ap.add_argument('--rays', type=int, default=64, help='lines per region of the fuel at every energy')
    ap.add_argument('--thick', type=float, default=1.5, help='fuel total (1 / cm) from which 16 times as many lines are used')
    ap.add_argument('--lanes', type=int, default=120)
    ap.add_argument('--many', type=int, default=2 ** 12, help='lines per region at the snapshot energies')
    ap.add_argument('--bands', type=int, default=96, help='lethargy bands of the balancing law (run.py merges them)')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--fuel-comp', default=os.environ.get('RMC_FUEL_COMP'))
    a = ap.parse_args()
    F = fr.Fast(a.tables, a.field, a.xs, fr.composition(a.fuel_comp))
    RESP = names(F.mixes[1])
    i8 = RESP.index('U238:a')
    ob = ff.band_edges(a.bands)
    births = dict(ein=np.unique(np.r_[np.geomspace(1e-5, 1e4, 19), np.geomspace(1e4, 2e7, 100)]))
    for d, _ in F.mixes[1].items:                         # laws without an evaluation stop here and not after the sweeps
        chimod.Chi(d.path, d.name)
    rng = np.random.default_rng(a.seed)
    rs, t0 = [], time.perf_counter()
    for r in range(a.reps):
        rs.append(one(F, ob, a, rng, births))
        x = rs[-1]
        V = np.array([F.cell.V[(F.cell.representatives()[0] == q) & (F.cell.mat == 1)].sum() for q in x['reg']])
        print(f'  {r + 1}: X {x["R"][:, 0] @ V}  L {x["loss"] + x["cut"]}  U238a {x["R"][:, i8] @ V}  missed, coefficients {[float("%.1e" % v) for v in x["info"]]}  '
              f'{time.perf_counter() - t0:.0f} s', flush=True)
    m = {k: np.mean([x[k] for x in rs], 0) for k in ('T', 'cut', 'loss', 'R', 'P')}
    n = max(a.reps, 2) ** 0.5
    X = np.array([x['R'][:, 0] @ V for x in rs])
    L = np.array([x['loss'] + x['cut'] for x in rs])
    chi_ = spectra(F, a.xs, births, m['P'])
    if not np.isfinite(chi_).all():
        raise SystemExit('fission spectra not finite')
    np.savez(a.out, reg=rs[0]['reg'], V=V, R=m['R'], R_se=np.std([x['R'] for x in rs], 0, ddof=1) / n, R_reps=np.array([x['R'] for x in rs]), names=RESP, T=m['T'],
             T_se=np.std([x['T'] for x in rs], 0, ddof=1) / n, X=X.mean(0), X_se=X.std(0, ddof=1) / n, L=L.mean(0), L_se=L.std(0, ddof=1) / n,
             births=chi_.astype(np.float32), ob=ob, k=F.k)
    print('  X', X.mean(0), '+-', X.std(0, ddof=1) / n, ' L', L.mean(0), '+-', L.std(0, ddof=1) / n)
    r = np.array([x['R'].sum(0) for x in rs])
    print('  largest relative standard error of a regional rate, by response:', {x: float('%.1e' % v) for x, v in zip(RESP, (r.std(0, ddof=1) / n / np.maximum(r.mean(0), 1e-300)).max(1))})
    print(f'  k of one power step: {X.mean(0).sum() / F.births:.6f}; field {F.k:.6f}')


if __name__ == '__main__':
    main()
