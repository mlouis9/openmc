"""First-flight constants and the injection's balancing law of a frozen field, from sweeps of its own emission.

The law of balance.py (net of the injected residual per energy band and material, linear in the amplitudes and in k) and
the field's production and loss are integrals of one quantity, the first-flight flux T Q of the stored emission Q. Straight
rays with exact attenuation give it at energies drawn within the bins, so every integral over energy is unbiased, and the
elastic angular law gives the transfer to a band in closed form. The fuel's flux at all energies is a combination of its
values at a few tens of snapshot energies. Only those need many rays. What the combination misses is measured with few
rays at every energy, and the moderator follows from conservation. Independent randomizations of rays and energies give the
standard errors. Units are the field's own (production near one).

    python3 first_flight.py --field CC_DIR --xs XS_NEUTRON_DIR --out law.npz [--p1 q1_sub.npz [--p2] [--emax 4e4] [--fuel]]
        [--cone cone.npz] [--reps 4] [--compare law30.npz]
"""
import argparse
import ctypes as C
import json
import time
from pathlib import Path

import h5py
import numpy as np

import march
import snap_field as sf
from snap_field import NM


def band_edges(bins=24):
    e = np.unique(np.r_[np.geomspace(1e-5, 2e7, bins + 1), [1e-5, 0.625, 4.0, 100.0, 1e4, 1e6, 2e7]])
    return e[np.r_[True, np.diff(np.log(e)) > 1e-6]]


def below(nuc, E, x):
    """P(outgoing energy < x | elastic collision at E) with the target at rest: [len(E), len(x)], x ascending. Only the pairs with x
    inside the collision's window, one or two per energy for all but hydrogen, need the angular distribution."""
    al = ((nuc.A - 1) / (nuc.A + 1)) ** 2
    lo, hi = np.searchsorted(x, al * E, side='right'), np.searchsorted(x, E, side='left')
    out = (np.arange(x.size)[None, :] >= hi[:, None]).astype(float)
    n = np.maximum(hi - lo, 0)
    i = np.repeat(np.arange(E.size), n)
    if i.size == 0:
        return out
    j = np.arange(i.size) - np.repeat(np.cumsum(n) - n, n) + lo[i]
    m = np.clip((2 * x[j] / E[i] - 1 - al) / (1 - al), -1, 1)
    on = np.flatnonzero(n)
    a = nuc.legendre(E[on])                              # [nE, lmax + 1], a_0 = 1
    r = np.repeat(np.arange(on.size), n[on])
    P0, P1, y = np.ones_like(m), m, 0.5 * (m + 1)
    for l in range(1, a.shape[1]):
        P0, P1, P_ = P1, ((2 * l + 1) * m * P1 - l * P0) / (l + 1), P0
        y += 0.5 * a[r, l] * (P1 - P_)
    out[i, j] = y
    return out


class Emission:
    """The stored emission, flat inside each stored bin: isotropic per tag, and the moments that production subtracts."""

    def __init__(self, field, cell, p1=None, p2=False, emax=4e4, fuel=False):
        with h5py.File(field + '/rmc_lifts.h5') as f:
            self.fe, ge, rows = f['fine_edges'][()], f['group_edges'][()], f['region_rows'][()]
            hs, hf = (f[k][()].reshape(-1, self.fe.size - 1) for k in ('h_s', 'h_f'))
        with h5py.File(field + '/rmc_field.h5') as f:
            Qs, Qf = (f['regions/' + k][()].reshape(cell.R0, -1) for k in ('Q_s', 'Q_f'))
            self.k = float(f.attrs['k_mg'])
        with h5py.File(field + '/rmc_volumes.h5') as f:
            sc = float(f.attrs['scale'])
        g = np.clip(np.searchsorted(ge, np.sqrt(np.maximum(self.fe[:-1], 1e-6) * self.fe[1:]), side='right') - 1, 0, ge.size - 2)
        self.s, self.f = (hs[rows] * Qs[:, g] * sc)[cell.parent], (hf[rows] * Qf[:, g] * sc)[cell.parent]
        self.births = float((cell.V[:, None] * self.f * np.diff(self.fe)).sum())
        self.m = None
        if p1:
            d = np.load(p1)
            self.sub, self.m = d['sub'], np.zeros((cell.R, 5, d['sub'].size - 1))
            V0 = np.bincount(cell.parent, cell.V, cell.R0)
            den = V0[:, None] * np.diff(self.sub) / self.births
            keep = (self.sub[1:] <= emax) & (True if fuel else (np.bincount(cell.parent, cell.mat, cell.R0) == 0)[:, None])
            for i, y in enumerate([d['q1'][0], d['q1'][1]] + ([d['q2'][0], d['q2'][1], d['q2'][2]] if p2 else [])):
                self.m[:, i] = (y / den * keep)[cell.parent]

    def at(self, E, tag):
        j = np.clip(np.searchsorted(self.fe, E, side='right') - 1, 0, self.fe.size - 2)
        q = np.zeros((self.s.shape[0], NM, E.size))
        q[:, 0] = (self.s if tag == 0 else self.f)[:, j]
        if tag == 0 and self.m is not None:
            j = np.searchsorted(self.sub, E, side='right') - 1
            ok = (j >= 0) & (j < self.sub.size - 1)
            q[:, 1:, ok] = self.m[:, :, j[ok]]
        return q


class Rays:
    """Track integrals of the first-flight flux per ray, summed over the fuel and over the moderator."""

    def __init__(self, cell, mixes, Q, dead=40.0, act=3.0):
        self.c, self.mix, self.Q, self.dead, self.act = cell, mixes, Q, dead, act
        self.V = float(cell.V.sum())
        self.vf = float(cell.V[cell.mat == 1].sum()) / self.V

    def __call__(self, rays, E, tag, chunk=256):
        """F [2 (moderator, fuel), rays, nE] in units of the cell integral of the flux, and the fuel's share of the length [rays]."""
        c, n = self.c, len(rays)
        out, share = np.empty((2, n, E.size)), None
        p = lambda v: v.ctypes.data_as(C.c_void_p)
        geo = [np.ascontiguousarray(v, t) for v, t in ((c.rr, float), (c.mod, np.int32), (c.fuel, np.int32), (c.mat, np.int32), (rays, float))]
        for a in range(0, E.size, chunk):
            e = E[a:a + chunk]
            st = np.c_[np.array([m.total(e) for m in self.mix]), np.ones(2)]
            q = np.zeros((c.R, NM, e.size + 1))
            q[:, :, :-1], q[:, 0, -1] = self.Q.at(e, tag), 1.0      # the last column measures the length
            st = np.ascontiguousarray(st)
            psi0 = (c.V @ q[:, 0]) / (c.V @ st[c.mat])              # the cell's mean flux: what the upstream path does not reach
            M, F = np.zeros((n, e.size + 1)), np.zeros((n, e.size + 1))
            c.lib.first_flight(C.c_double(c.P), c.n, c.rr.size, p(geo[0]), p(geo[1]), p(geo[2]), c.R, p(geo[3]), e.size + 1, p(st), p(q),
                               p(psi0), C.c_int64(n), p(geo[4]), C.c_double(self.dead), C.c_double(self.act), p(M), p(F))
            out[0, :, a:a + chunk], out[1, :, a:a + chunk] = M[:, :-1] * (self.V / self.act), F[:, :-1] * (self.V / self.act)
            share = F[:, -1] / self.act
        return out, share


def snapshots(D, L, cond=1e-7):
    """Rows of D (energies x training integrals) chosen by pivoted QR, and C with D ~ C D[rows]."""
    from scipy.linalg import qr, lstsq
    s = np.sqrt((D ** 2).sum(1))
    _, _, p = qr((D / s[:, None]).T, mode='economic', pivoting=True)
    i = np.sort(p[:L])
    return i, lstsq((D[i] / s[i, None]).T, (D / s[:, None]).T, cond=cond)[0].T * s[:, None] / s[i]


def one(cell, mixes, Q, bins, ob, a, rng):
    """One randomization: transfers [tag, material, bands], production, absorption, cutoff loss [tag], per unit of the field."""
    NB = ob.size - 1
    R, wide = Rays(cell, mixes, Q), Rays(cell, mixes, Q, act=60.0)      # long scored paths where the rays are few
    new = lambda n: sf.sobol(n, cell.P, int(rng.integers(1 << 30)))
    T, X, L, cut, info = np.zeros((2, 2, NB)), np.zeros(2), np.zeros(2), np.zeros(2), []
    u, w = rng.random(bins.size - 1), np.diff(bins)
    E = np.stack([bins[:-1] + u * w, bins[1:] - u * w], 1).ravel()      # an antithetic pair per bin: linear terms cancel
    st = np.array([m.total(E) for m in mixes])
    w = np.repeat(0.5 * w, 2)
    for t in (0, 1):
        on = np.concatenate([(cell.V @ np.abs(Q.at(E[i:i + 2000], t)[:, 0])) > 0 for i in range(0, E.size, 2000)])
        e, s_ = E[on], st[:, on]
        q = np.concatenate([cell.V @ Q.at(e[i:i + 2000], t)[:, 0] for i in range(0, e.size, 2000)])
        # training rays: the fuel integrals of small groups of rays span the flux's dependence on energy
        D = wide(new(a.train), e, t)[0][1].reshape(-1, 2, e.size).sum(1).T
        i, C = snapshots(D, a.lanes)
        r0 = wide(new(a.rays), e, t)[0][1].mean(0)
        dev = r0 - C @ r0[i]
        # the snapshots with many rays, relative to the length sampled in the fuel, whose volume is known
        ray, y, ln = new(a.many), 0.0, 0.0
        for k in range(0, a.many, 4096):
            f, p = R(ray[k:k + 4096], e[i], t)
            y, ln = y + f[1].sum(0), ln + p.sum()
        y = y * R.vf / ln
        ff = C @ y + dev
        info += [float(np.sqrt((w[on] * dev) @ (w[on] * dev)) / np.sqrt((w[on] * r0) @ (w[on] * r0))), float(np.abs(C).sum(1).max())]
        fm = (q - s_[1] * ff) / s_[0]                   # conservation at every energy
        for m, f in ((0, fm * w[on]), (1, ff * w[on])):
            for k in range(0, e.size, 4000):
                e_, f_ = e[k:k + 4000], f[k:k + 4000]
                for d, N in mixes[m].items:
                    c, v = below(d, e_, ob), f_ * N * d.on(2, e_)
                    T[t, m] += v @ np.diff(c, axis=1)
                    cut[t] += v @ c[:, 0]
            L[t] += f @ mixes[m].absorption(e)
            if m == 1:
                X[t] += f @ mixes[1].nufission(e)
    return T, X, L, cut, info


def law(T, X, S, F, kF, k0, cone=None):
    """The three rows of balance.py's law at a = (a_s, a_s kF / k), b = (1, kF / k): value at a_s = 1 and k0, and the derivatives.
    T [tags, materials, bands], S [materials, bands]; X [tags] and F the production and births of the only fuel, or [tags, materials] and
    [materials]. The law's classes are the materials in the order 1, 0, 2, 3, ... (fuel, moderator of a pin; fastres/run.py)."""
    nm, NB = T.shape[1:]
    X, F = np.asarray(X, float), np.asarray(F, float)
    if X.ndim == 1:
        X, F = np.stack([0 * X, X], 1), np.array([0.0, float(F)])
    C = np.zeros((3, nm * (NB + 1)))
    h = kF / k0
    for c, m in enumerate([1, 0] + list(range(2, nm))):
        s = slice(c * (NB + 1), c * (NB + 1) + NB)
        t = T[0, m] + h * T[1, m]
        C[0, s], C[1, s], C[2, s] = t - S[m], t, -h / k0 * T[1, m]
        b = c * (NB + 1) + NB
        p = (X[0, m] + h * X[1, m]) / k0
        C[0, b], C[1, b] = p - h * F[m], p
        C[2, b] = -p / k0 - h * X[1, m] / k0 ** 2 + h / k0 * F[m]
    if cone is not None:                                 # [2][class][bands + births]: children per unit a_s, own emission
        ch, own = cone
        for c in (0, 1):
            s = slice(c * (NB + 1), c * (NB + 1) + NB)
            C[0, s] += ch[c, :NB] - own[c, :NB]
            C[1, s] += ch[c, :NB]
            b = c * (NB + 1) + NB
            C[:, b] += np.array([1.0, 1.0, -1.0 / k0]) * ch[c, NB] / k0
    return C


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--field', required=True)
    ap.add_argument('--xs', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--p1')
    ap.add_argument('--p2', action='store_true')
    ap.add_argument('--emax', type=float, default=4e4)
    ap.add_argument('--fuel', action='store_true')
    ap.add_argument('--rays', type=int, default=64, help='rays at every energy, for what the snapshots miss')
    ap.add_argument('--train', type=int, default=512, help='training rays of the snapshots')
    ap.add_argument('--lanes', type=int, default=80, help='snapshot energies per tag')
    ap.add_argument('--many', type=int, default=2 ** 18, help='rays at the snapshot energies')
    ap.add_argument('--reps', type=int, default=4)
    ap.add_argument('--dlog', type=float, default=0.1)
    ap.add_argument('--k0', type=float)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--cone', help='the cone correction\'s share and the composition (gates/cone_law.py)')
    ap.add_argument('--const-out', help='write a --const-fixed file of stage8.py (X and L of the isotropic emission, the cone part from --cone)')
    ap.add_argument('--const', nargs='*', default=[], help='production\'s sampled constants of the field (json files) to compare with')
    ap.add_argument('--compare')
    a = ap.parse_args()
    cz = np.load(a.cone) if a.cone else None
    comp = json.loads(str(cz['comp'])) if cz is not None and 'comp' in cz.files else None
    data, mixes = march.library(a.xs, comp)
    cell = sf.Cell(a.field, *((float(cz['pitch']), int(cz['mesh'])) if cz is not None and 'pitch' in cz.files else ()))
    Q = Emission(a.field, cell, a.p1, a.p2, a.emax, a.fuel)
    ob = band_edges()
    pts = [d.E for d in data.values()]
    b = np.unique(np.r_[Q.fe[Q.fe >= 1e-5], sf.fine_bins(np.array([1e-5, Q.fe[-1]]), mixes, pts, a.dlog, 0.02), 1e-5, ob[(ob > 1e-5) & (ob < Q.fe[-1])]])
    bins = b[np.r_[True, np.diff(np.log(b)) > 1e-12]]
    j = np.clip(np.searchsorted(Q.fe, np.sqrt(bins[1:] * bins[:-1]), side='right') - 1, 0, Q.fe.size - 2)
    band = np.clip(np.searchsorted(ob, np.sqrt(bins[1:] * bins[:-1]), side='right') - 1, 0, ob.size - 2)
    V = lambda m: np.where(cell.mat == m, cell.V, 0.0)
    S = np.array([np.bincount(band, (V(m) @ Q.s[:, j]) * np.diff(bins), ob.size - 1) for m in (0, 1)])
    print(f'{bins.size - 1} energy bins, {a.rays} rays, {a.reps} randomizations; field k {Q.k:.6f}, scattering emission {S.sum():.4f}, births {Q.births:.6f}', flush=True)
    rng = np.random.default_rng(a.seed)
    k0 = a.k0 or (float(np.load(a.compare)['k0']) if a.compare else Q.k)
    cone = cz['cells'] if cz is not None else None
    if a.const_out or a.const:                           # the isotropic emission alone: production's sampled constants
        m, Q.m, y = Q.m, None, []
        t1 = time.perf_counter()
        for r in range(a.reps):
            _, X, L, cut, _ = one(cell, mixes, Q, bins, ob, a, rng)
            y.append((X, L + cut))
        Q.m, y = m, np.array(y)                          # [reps, (X, L), tag]
        v, s_ = y.mean(0), y.std(0, ddof=1) / a.reps ** 0.5
        print(f'  isotropic emission: X {v[0]} +- {s_[0]}, L {v[1]} +- {s_[1]}, {time.perf_counter() - t1:.0f} s', flush=True)
        if a.const:
            c = [json.load(open(p)) for p in a.const]
            n_ = np.array([d['samples'] for d in c], float)
            p_ = np.array([np.average([d[k] for d in c], 0, n_) for k in ('X', 'L')])
            e_ = np.array([np.sqrt(((np.array([d[k + '_se'] for d in c]) * n_[:, None]) ** 2).sum(0)) / n_.sum() for k in ('X', 'L')])
            print(f'  production, {int(n_.sum())} samples: X {p_[0]} +- {e_[0]}, L {p_[1]} +- {e_[1]}; difference / sd {((v - p_) / np.hypot(s_, e_)).ravel()}', flush=True)
            if (np.abs(v - p_)[:, 0] > np.maximum(3e-4 * p_[:, 0], 5 * np.hypot(s_, e_)[:, 0])).any():
                raise SystemExit('the sweeps disagree with the sampled constants: composition, cross sections or field differ; no law written')
        if a.const_out:
            d = dict(samples=a.reps, source='snapfield/first_flight.py', X=v[0].tolist(), L=v[1].tolist(), X_se=s_[0].tolist(), L_se=s_[1].tolist(),
                     X_s=y[:, 0].tolist(), L_s=y[:, 1].tolist())
            if cz is not None:
                d.update(cone_X=float(cz['X']), cone_L=float(cz['L']), cone_n=int(cz['samples']), cone_X_se=float(cz['X_se']), cone_L_se=float(cz['L_se']),
                         cone_R=cz['R'].tolist())
                if cz['Rx'].size:
                    d['cone_Rx'] = cz['Rx'].tolist()
            Path(a.const_out).write_text(json.dumps(d))
    out, t0 = [], time.perf_counter()
    for r in range(a.reps):
        T, X, L, cut, info = one(cell, mixes, Q, bins, ob, a, rng)
        A = law(T, X, S, Q.births, Q.k, k0, cone)
        out.append((A, X, L, cut))
        print(f'  {r + 1}: X {X} L {L + cut}  net {A[0].sum():+.6f}    snapshots miss, largest coefficient sum (per tag): {[float("%.1e" % v) for v in info]}  {time.perf_counter() - t0:.0f} s', flush=True)
    Cs, X, L, cut = (np.array(x) for x in zip(*out))
    n = max(len(Cs), 2) ** 0.5
    se = Cs.std(0, ddof=1) / n if len(Cs) > 1 else np.zeros(Cs.shape[1:])
    C = Cs.mean(0)
    np.savez(a.out, C=C, C_se=se[0], C_reps=Cs, k0=k0, X=X.mean(0), L=L.mean(0) + cut.mean(0), X_reps=X, L_reps=L + cut, P_B=np.nan, A_B=np.nan, E_EDGES=ob,
             k_field=Q.k, a_mean=[1.0, Q.k / k0], n=len(Cs))
    if len(Cs) > 1:
        print('  X se', X.std(0, ddof=1) / n, ' L se', (L + cut).std(0, ddof=1) / n, ' net se %.1e' % (Cs[:, 0].sum(1).std(ddof=1) / n))
    if a.compare:
        z = np.load(a.compare)
        zs = (C[0] - z['C'][0]) / np.maximum(np.hypot(se[0], z['C_se']), 1e-300)
        print('cell          sweeps       se      replicas      se      z     d/da_s            d/dk')
        for c in range(C.shape[1]):
            print(f'{"fuel" if c < ob.size else "mod "} {c % ob.size:3d}  {C[0, c]:+.6f} {se[0, c]:.1e}  {z["C"][0, c]:+.6f} {z["C_se"][c]:.1e}  {zs[c]:+5.1f}'
                  f'   {C[1, c]:+.4f} {z["C"][1, c]:+.4f}   {C[2, c]:+.4f} {z["C"][2, c]:+.4f}')
        ok = z['C_se'] > 0; print('largest se', se[0].max())
        print(f'chi2/cells {np.mean(zs[ok] ** 2):.2f}; net {C[0].sum():+.6f} against {z["C"][0].sum():+.6f}')


if __name__ == '__main__':
    main()
