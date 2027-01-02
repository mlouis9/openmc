"""Python side of fastres.c: the tables of a frozen field and the residual at given states.

The field is any emission that is flat in energy bins and regions with two angular moments, with an approximate flux of the
same form that closes the lines (any flux is exact, a good one costs less). Here both come from a converged solution
(snapfield/march.py)."""
import argparse
import ctypes as C
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
MU = np.linspace(-1, 1, 65)                              # cosines of the control's angular law (AN in fastres.c)
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parent / 'snapfield')]
import march                                             # noqa: E402
import snap_field as sf                                  # noqa: E402
from snap_field import NM, ORD                           # noqa: E402


def composition(path):
    """[moderator, fuel, ...] of march.library: the materials of problems.py, with the fuel composition of a json file if given."""
    import geometry
    if path:
        os.environ['RMC_FUEL_COMP'] = str(Path(path).resolve())
    return geometry.compositions()


def library():
    # named by the source's content and the machine: several checkouts and kinds of node may share /tmp
    import hashlib
    key = hashlib.md5((HERE / 'fastres.c').read_bytes()).hexdigest()[:10]
    so = Path(os.environ.get('FASTRES_SO', '/tmp/fastres_%d_%s_%s.so' % (os.getuid(), key, os.uname().nodename)))
    if not so.exists():
        tmp = f'{so}.{os.getpid()}'
        subprocess.check_call([os.environ.get('CC', 'gcc'), '-O3', '-march=native', '-mprefer-vector-width=512', '-ffast-math', '-fopenmp', '-shared', '-fPIC', '-w',
                               str(HERE / 'fastres.c'), '-o', tmp, '-lm'])
        os.replace(tmp, so)
    return C.CDLL(str(so))


class _Ctx(C.Structure):
    d, i, p = C.c_double, C.c_int32, C.c_void_p
    _fields_ = [('L', d * 2), ('p', d), ('N', i * 2), ('nl', i), ('nr', i), ('rr', p), ('mod', p), ('fuel', p), ('R', i), ('mat', p), ('rep', p), ('op', p),
                ('ncls', i), ('cls', p), ('np', i * 2), ('nmat', i), ('alike', i), ('ptype', p),
                ('ug', p), ('un', i), ('u0', d), ('du', d), ('uh', p), ('hn', i), ('st', p), ('ss', p),
                ('nn', i), ('A', p), ('nm', p), ('br', p), ('aE', p), ('amu', p), ('ap', p), ('aoff', p), ('arow', p), ('aiso', p),
                ('be', p), ('nb', i), ('bh', p), ('nrep', i), ('bc', p), ('qs', p), ('qf', p), ('fl', p), ('tau', d), ('prest', d),
                ('ct', p), ('cs', p), ('cl', p), ('cn', i), ('cu0', d), ('cdu', d), ('ln', i), ('ldu', d)]


def main():
    ap = argparse.ArgumentParser(description='The tables of a converged solution (march.py) for the fast residual.')
    for k in ('march', 'field', 'xs', 'out'):
        ap.add_argument('--' + k, required=True)
    ap.add_argument('--fuel-comp', default=os.environ.get('RMC_FUEL_COMP'))
    a = ap.parse_args()
    tables(a.march, a.field, a.xs, a.out, composition(a.fuel_comp))


def tables(npz, field, xs, out, comp=None):
    """The tables of a converged solution: emission (flat in its bins) and flux by bin, moment and representative region."""
    data, mixes = march.library(xs, comp)
    S = march.Solution(npz, field)
    c, Em = S.cell, np.sqrt(S.e[1:] * S.e[:-1])
    q = np.zeros((Em.size, S.reps.size, NM), np.float32)
    ms = [np.flatnonzero(ORD == l) for l in range(3)]
    for m, mix in enumerate(mixes):
        K = march.Scatter(mix, S.e, 2)
        r = np.flatnonzero(c.mat[S.reps] == m)
        X = [S.F[np.ix_(np.arange(Em.size), r, k)].reshape(Em.size, -1).astype(float) for k in ms]
        for b0 in range(0, Em.size, 1500):
            b1 = min(b0 + 1500, Em.size)
            for l, y in enumerate(K(X, b0, b1, b0, Em.size)):
                q[np.ix_(np.arange(b0, b1), r, ms[l])] = y.reshape(b1 - b0, r.size, -1)
    # the fission emission: the neutrons that the solution's own flux makes, with their spectrum, normalized to one birth (the march's
    # source is only a start; in water it is far from the fission rate's shape)
    import constants
    mat = c.mat[S.reps]
    fuel, du = np.flatnonzero(mat > 0), np.diff(np.log(S.e))
    ein = np.unique(np.r_[np.geomspace(1e-5, 1e4, 19), np.geomspace(1e4, 2e7, 100)])
    g = np.clip(np.searchsorted(ein, Em, side='right') - 1, 0, ein.size - 2)
    nuc = constants.fissile(mixes)
    P = np.zeros((len(nuc), ein.size - 1, fuel.size))
    for m, mix in enumerate(mixes):
        for d, N in mix.items:
            if d.name in nuc and m:
                w = N * d.nubar(Em) * d.fission(Em) * du
                for r in np.flatnonzero(mat[fuel] == m):
                    P[nuc.index(d.name), :, r] = np.bincount(g, w * S.F[:, fuel[r], 0], ein.size - 1)
    y = constants.spectra(S.e, [data[n] for n in nuc], ein, P[None])[0]                          # [fuel, bins]
    rep, _ = c.representatives()
    V = np.bincount(np.searchsorted(S.reps, rep), c.V, S.reps.size)[fuel]
    f = np.zeros((S.reps.size, Em.size))
    f[fuel] = y / (V @ y @ np.diff(S.e))
    b = S.births
    at_mid = (Em * np.diff(np.log(S.e)) / np.diff(S.e))[:, None, None]        # values at the bins' midpoints, for the shape of Fast
    q, S.F = q * at_mid, S.F * at_mid
    np.savez(out, e=S.e, reps=S.reps, qs=(q / b).transpose(0, 2, 1).astype(np.float32), qf=f.T.astype(np.float32),
             fl=(S.F / Em[:, None, None] / b).transpose(0, 2, 1).astype(np.float32), k=S_k(npz), births=b, rings=c.rr)


def S_k(npz):
    d = np.load(npz)
    return float(d['k']) if 'k' in d.files else np.nan


class Fast:
    def __init__(self, path, field, xs, comp=None, tau=4.0, prest=0.05, emin=1e-5, step=5e-5, unit='birth', factors=None):
        data, mixes = march.library(xs, comp)
        self.data, self.mixes = data, mixes
        nm = len(mixes)
        if sum(len(m.items) for m in mixes) > 400 or nm > 32:
            raise ValueError('more nuclides or materials than NMAX and MMAX of fastres.c')
        z = np.load(path)
        c = self.cell = sf.cell(field, **(dict(rings=tuple(z['rings'])) if 'rings' in z.files else {}))
        self.k = float(z['k'])
        rep, op = c.representatives()
        e = z['e']
        self.e = e
        self.bc = np.diff(e) / np.diff(np.log(e))        # the emission and the flux go as bc / E inside a bin, whose integral is that of the flat one
        keep = self._keep = {}
        A = lambda n, v, t: keep.setdefault(n, np.ascontiguousarray(v, t)).ctypes.data
        nuc = [(d, N, m) for m, mix in enumerate(mixes) for d, N in mix.items]
        nuc += [x for x in nuc if x[0].A < 1]             # lighter than the neutron: a second incident energy for every direction
        br = [1] * (len(nuc) - sum(x[0].A < 1 for x in nuc) // 2) + [-1] * (sum(x[0].A < 1 for x in nuc) // 2)
        g = np.unique(np.concatenate([d.E for d, *_ in nuc]))
        g = g[(g >= emin * 0.2) & (g <= e[-1] * 1.0001)]
        u0, du = np.log(emin) - 1e-9, 5e-4
        k = np.exp(u0 + du * np.arange(int((np.log(e[-1] * 1.001) - u0) / du) + 2))
        at = np.searchsorted(z['reps'], rep)
        nrep = z['reps'].size
        V = np.array([np.bincount(at, c.V * (c.mat == m), nrep) for m in range(nm)])
        vm = V / V.sum(1, keepdims=True)
        self.Vc = np.array([np.bincount(at, c.V * (c.cls == m), nrep) for m in range(c.cls_mat.size)])      # of every class (an orbit's moderator or fuel)
        qs, qf, fl = z['qs'], z['qf'], z['fl']
        if factors is not None:                          # (band edges, [class][bands], k): constants.py's rebalancing of the scattering emission
            self.k = float(factors[2])
            x = np.asarray(factors[1])[:, self.bands(factors[0])]
            qs = qs * x[c.cls[z['reps']]].T[:, None].astype(np.float32)
        if unit == 'production':                         # per neutron produced instead of per neutron born
            qs, qf, fl = (v / np.float32(self.k) for v in (qs, qf, fl))
        avg = np.stack([qs[:, 0] @ vm.T, qf @ vm.T, fl[:, 0] @ vm.T], 1)
        aE, amu, ap, aoff, arow, aiso, leg = [], [], [], [0], [0], [], []
        for d, *_ in nuc:
            E_, tab = angular(d.path, d.name)
            iso = [i for i, (x, p) in enumerate(tab) if np.ptp(p) > 1e-9 * p.max()]
            aiso.append(E_[max(iso[0] - 1, 0)] if iso else 1e30)
            for x, p in tab:
                amu.append(x); ap.append(p / np.trapezoid(p, x)); aoff.append(aoff[-1] + x.size)
            leg.append((E_, np.array([2 * np.interp(MU, x, p) / np.trapezoid(p, x) for x, p in tab])))
            aE.append(E_); arow.append(arow[-1] + E_.size)
        self.e, self.nuc, self.reps, self.row = e, nuc, z['reps'], at
        self.V = V
        # the control's tables, midpoints of an equal-lethargy grid
        cu0, cn = np.log(emin), int((np.log(e[-1]) - np.log(emin)) / step) + 1
        Ec = np.exp(cu0 + step * (np.arange(cn) + 0.5))
        jb = np.clip(np.searchsorted(e, Ec, side='right') - 1, 0, e.size - 2)
        tot = np.array([m.total(Ec) for m in mixes])
        shape = (self.bc[jb] / Ec, 1.0)
        self._ct = [np.stack([v for m in range(nm) for v in (tot[m], shape[t] * avg[jb, t, m] / tot[m])], 1).astype(np.float32) for t in (0, 1)]
        ct = self._ct[0].copy()
        cs = np.array([N * d.on(2, Ec) for d, N, _ in nuc])
        ldu = 0.02
        El = np.exp(cu0 + ldu * (np.arange(int(cn * step / ldu) + 2) + 0.5))
        cl = np.zeros((len(nuc), El.size, MU.size))
        for i, (E_, t) in enumerate(leg):
            j = np.clip(np.searchsorted(E_, El) - 1, 0, E_.size - 2)
            f = np.clip((El - E_[j]) / (E_[j + 1] - E_[j]), 0, 1)[:, None]
            cl[i] = t[j] * (1 - f) + t[j + 1] * f
        used = np.unique(c.ptype)
        self.ctx = _Ctx(ncls=c.cls_mat.size, cls=A('cls', c.cls, np.int32), L=tuple(c.L), p=c.p, N=tuple(c.N), nl=c.nl, np=tuple(c.pins), nmat=nm, alike=int(used.size == 1), ptype=A('ptype', c.ptype, np.int32), nr=c.rr.size, rr=A('rr', c.rr, float), mod=A('mod', c.mod, np.int32), fuel=A('fuel', c.fuel, np.int32), R=c.R,
                        mat=A('mat', c.mat, np.int32), rep=A('rep', at, np.int32), op=A('op', op, np.int32),
                        ug=A('ug', g, float), un=g.size, u0=u0, du=du, uh=A('uh', np.clip(np.searchsorted(g, k, side='right') - 1, 0, g.size - 2), np.int32), hn=k.size,
                        st=A('st', np.array([m.total(g) for m in mixes]), np.float32), ss=A('ss', np.array([N * d.on(2, g) for d, N, _ in nuc]), np.float32),
                        nn=len(nuc), A=A('A', [d.A for d, *_ in nuc], float), nm=A('nm', [m for *_, m in nuc], np.int32), br=A('br', br, np.int32),
                        aE=A('aE', np.concatenate(aE), float), amu=A('amu', np.concatenate(amu), float), ap=A('ap', np.concatenate(ap), float),
                        aoff=A('aoff', aoff, np.int32), arow=A('arow', arow, np.int32), aiso=A('aiso', aiso, float),
                        be=A('be', e, float), nb=e.size - 1, bh=A('bh', np.clip(np.searchsorted(e, k, side='right') - 1, 0, e.size - 2), np.int32), nrep=nrep, bc=A('bc', self.bc, float),
                        qs=A('qs', qs, np.float32), qf=A('qf', qf, np.float32), fl=A('fl', fl, np.float32), tau=tau, prest=prest, ct=A('ct', ct, np.float32), cs=A('cs', cs, np.float32), cl=A('cl', cl, np.float32), cn=cn, cu0=cu0, cdu=step, ln=El.size, ldu=ldu)
        self.lib = library()

    def __call__(self, X, E, O, a=(1.0, 1.0), b=1.0, M=32, M2=1024, seed=1):
        n = len(E)
        out, t = np.zeros((n, 2)), np.zeros(3)
        p = lambda v: v.ctypes.data_as(C.c_void_p)
        X, E, O = (np.ascontiguousarray(v, float) for v in (X, E, O))
        ct = self._keep['ct']
        ct[:, 1::2] = a[0] * self._ct[0][:, 1::2] + a[1] * self._ct[1][:, 1::2]
        M, M2 = (np.ascontiguousarray(np.broadcast_to(v, n), np.int32) for v in (M, M2))
        self.lib.residual(C.byref(self.ctx), C.c_int64(n), p(X), p(E), p(O), C.c_double(a[0]), C.c_double(a[1]), C.c_double(b), p(M), p(M2), C.c_uint64(seed), p(out), p(t))
        self.secs = t
        return out

    def cancel(self, group, y, E2, u2, n1, n2, mat, names, rec, offset, members, s_max, d_max, E_min, box, kappa=0.0, importance=None):
        """Signed and absolute density with which the records of a candidate's group make it by two elastic collisions (fastres.c, pairs):
        group [n] of every candidate, y [n, 3] the image of its site and the axial length of its flight, n1 and n2 the nuclides of the
        two collisions as indices of names, mat the material at the site; rec: r, u, E, w of the records, members by group from offset."""
        c, n = self.cell, len(E2)
        if not hasattr(self, '_kn'):
            at = {(m, d.name): k for k, (d, _, m) in enumerate(self.nuc)}
            self._kn = np.array([[at.get((m, x), -1) for x in names] for m in range(c.mat.max() + 1)], np.int32)
            self._az = np.array([{d.name: d.A for d, *_ in self.nuc}.get(x, 2.0) for x in names])
            if (self._az <= 1).any():
                raise SystemExit('cancellation: a nuclide lighter than the neutron')
        o = np.argsort(group, kind='stable')
        g, go = np.unique(group[o], return_index=True)
        mo = np.r_[0, np.cumsum(offset[g + 1] - offset[g])].astype(np.int64)
        mem = members[np.repeat(offset[g] - mo[:-1], np.diff(mo)) + np.arange(mo[-1])].astype(np.int64)
        f = lambda v, t: np.ascontiguousarray(v, t)
        a = [f(v, t) for v, t in ((np.r_[go, n], np.int64), (mo, np.int64), (mem, np.int64), (y[o], float), (E2[o], float), (u2[o], float), (n1[o], np.int32), (n2[o], np.int32), (mat[o], np.int32))]
        b = [f(v, t) for v, t in ((self._az, float), (self._kn, np.int32), (rec['r'][:, :2], float), (rec['u'], float), (rec['E'], float), (rec['w'], float))]
        p = lambda v: v.ctypes.data_as(C.c_void_p)
        num, den, st, bx, d = np.zeros(n), np.zeros(n), np.zeros(4, np.int64), np.array(box, float), C.c_double
        self.lib.pairs(C.byref(self.ctx), C.c_int64(len(g)), *map(p, a), len(names), *map(p, b), d(s_max), d(d_max), d(E_min), d(kappa), p(bx), None if importance is None else p(importance), p(num), p(den), p(st))
        out = np.zeros((2, n))
        out[0, o], out[1, o] = num, den
        self.pair_stats = st
        return out

    def places(self, bank):
        """Where a table of importance [materials x 2 x energies of the totals' grid] (flat) holds every particle of a bank: by the material at its site,
        whether it is in its pin's cylinder or heads for it, and the interval of its energy."""
        r, u, E = (np.ascontiguousarray(v, float) for v in (bank['r'][:, :2], bank['u'], bank['E']))
        at, p = np.zeros(len(E), np.int64), lambda v: v.ctypes.data_as(C.c_void_p)
        self.lib.places(C.byref(self.ctx), C.c_int64(len(E)), p(r), p(u), p(E), p(at))
        return at

    def tally_setup(self, responses, edges, cells):
        """Tables of tally(): the responses 'U235:f', 'U238:a', 'flux' after nu-fission, the bands of the children, the class of every region."""
        g, c = self._keep['ug'], self.cell
        x = np.zeros((self.ctx.nmat, g.size, len(responses) + 1), np.float32)
        for m, mix in enumerate(self.mixes):
            if m == 0:
                continue
            at = {d.name: d for d, _ in mix.items}
            f = lambda d: d.on(18, g) if 18 in d.xs else np.zeros(g.size)
            x[m, :, 0] = sum(N * f(d) * d.nubar(g) for d, N in mix.items if 18 in d.xs)
            for i, r in enumerate(responses):
                if r == 'flux':
                    x[m, :, i + 1] = 1
                    continue
                n, k = r.split(':')
                if n in at:
                    d = at[n]
                    x[m, :, i + 1] = f(d) if k == 'f' else f(d) + sum(d.on(q, g) for q in d.xs if q == 102 or 103 <= q <= 117)
        mu, p, o = (self._keep[k] for k in ('amu', 'ap', 'aoff'))
        if np.size(cells) != c.R:
            raise ValueError(f'{np.size(cells)} classes for {c.R} regions')
        ac = np.zeros(mu.size)
        for a, b in zip(o[:-1], o[1:]):
            ac[a + 1:b] = np.cumsum(0.5 * (p[a + 1:b] + p[a:b - 1]) * np.diff(mu[a:b]))
        self._tal = (x, c.parent.astype(np.int32), np.ascontiguousarray(cells, np.int32), np.ascontiguousarray(edges, float), ac)

    def tally(self, bank, seed, stage=2.0, go=0.5, squares=None):
        """The flights of a bank in expectation: rates [regions of the field, 1 + responses], the children's net [classes, bands + 1] (the last:
        nu-fission), and the net loss; with squares [regions of the field, 1 + responses] also, for every particle, the sum over the regions of its
        squared scores per unit weight times squares."""
        x, par, cells, ob, ac = self._tal
        nc, nb = int(cells.max()) + 1, ob.size - 1
        rate, child, loss = np.zeros((self.cell.R0, x.shape[2])), np.zeros((nc, nb + 1)), np.zeros(1)
        p = lambda v: v.ctypes.data_as(C.c_void_p)
        sc, sq = (None, None) if squares is None else (np.ascontiguousarray(squares, float), np.zeros((len(bank['E']), x.shape[2])))
        r, u, E, w = (np.ascontiguousarray(v, float) for v in (bank['r'][:, :2], bank['u'], bank['E'], bank['w']))
        self.lib.tally(C.byref(self.ctx), C.c_int64(len(E)), p(r), p(u), p(E), p(w), p(x), x.shape[2], p(par), self.cell.R0, p(cells), nc, nb, p(ob), p(ac), C.c_double(stage), C.c_double(go),
                       C.c_uint64(seed), *(None if v is None else p(v) for v in (sc, sq)), p(rate), p(child), p(loss))
        return (rate, child, float(loss[0])) + (() if sq is None else (sq,))

    def bands(self, ob):
        """The band of every bin of the emission, by its midpoint."""
        return np.clip(np.searchsorted(ob, np.sqrt(self.e[1:] * self.e[:-1]), side='right') - 1, 0, len(ob) - 2)

    def lines(self, X, O, grp, ng, E, a, close=1.0, tau=10.0, reach=60.0, chunk=0, by_material=False, dtype=float):
        """Sums over the lines of each group of the angular flux at all energies E, from the emission in every class of
        regions (Cell._classes): [classes, ng, nE], or in every material. A chunk's lines are as long as its
        smallest total cross section needs, so the energies are taken in the order of that; none is longer than `reach` (cm): at
        ten MeV that is six optical depths."""
        lo = np.min([m.total(E) for m in self.mixes], 0)
        o = np.argsort(np.floor(np.log2(lo) * 4), kind='stable')
        p = lambda v: v.ctypes.data_as(C.c_void_p)
        chunk = chunk or (16 if E.size < 1000 else 256)
        X, O, grp = np.ascontiguousarray(X, float), np.ascontiguousarray(O, float), np.ascontiguousarray(grp, np.int32)
        nm = self.V.shape[0] if by_material else self.Vc.shape[0]
        self.ctx.ncls, self.ctx.cls = nm, self._keep['mat' if by_material else 'cls'].ctypes.data
        out = np.zeros((nm, ng, E.size), dtype)
        for b in range(0, E.size, chunk):
            e = np.ascontiguousarray(E[o[b:b + chunk]], float)
            y = np.zeros((nm, ng, e.size))
            self.lib.lines(C.byref(self.ctx), C.c_int64(len(X)), p(X), p(O), p(grp), ng, e.size, p(e), C.c_double(a[0]), C.c_double(a[1]), C.c_double(close), C.c_double(min(tau, reach * lo[o[b:b + chunk]].min())), p(y))
            out[:, :, o[b:b + chunk]] = y
        return out

    # the interface of first_flight.Emission
    @property
    def births(self):
        return float((self.V.sum(0) @ self._keep['qf'].T) @ np.diff(self.e))

    def emission(self, E, tag):
        """[classes, nE]: the emission of tag 0 (scattering) or 1 (fission) at energies E, integrated over the volume of every class of regions."""
        j = np.clip(np.searchsorted(self.e, E, side='right') - 1, 0, self.e.size - 2)
        return self.Vc @ (self._keep['qf'] if tag else self._keep['qs'][:, 0])[j].T * (1.0 if tag else self.bc[j] / E)

    def at(self, E, tag):
        return self.at_energy(E, tag)

    def at_energy(self, E, tag):
        j = np.clip(np.searchsorted(self.e, E, side='right') - 1, 0, self.e.size - 2)
        c = self.cell
        q = np.zeros((c.R, NM, E.size))
        if tag:
            q[:, 0] = self._keep['qf'][j][:, self.row].T
            return q
        _, op = c.representatives()
        Y = self._keep['qs'][j] * (self.bc[j] / E)[:, None, None]                 # [nE, NM, nrep]
        for o, (p_, sw, fx, fy) in enumerate(c.maps):
            r = np.flatnonzero(op == o)
            if r.size:
                y = Y[:, :, self.row[r]].transpose(2, 1, 0)
                a, b = (2, 1) if sw else (1, 2)
                sx, sy = (fy, fx) if sw else (fx, fy)
                d, g = (4, 3) if sw else (3, 4)
                q[r] = np.stack([y[:, 0], sx * y[:, a], sy * y[:, b], y[:, d], y[:, g], fx * fy * y[:, 5]], 1)
        return q


def angular(path, name):
    with h5py.File(path) as f:
        a = f[name]['reactions/reaction_002/product_0/distribution_0/angle']
        E, mu = a['energy'][()], a['mu'][()]
        off = np.append(a['mu'].attrs['offsets'], mu.shape[1]).astype(int)
        it = a['mu'].attrs.get('interpolation')
    if it is not None and (np.asarray(it) != 2).any():
        raise ValueError(f'{name}: angular tables with histogram interpolation')
    return E, [(mu[0, off[i]:off[i + 1]], mu[1, off[i]:off[i + 1]]) for i in range(E.size)]


if __name__ == '__main__':
    main()
