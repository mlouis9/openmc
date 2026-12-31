"""Energy spectra of fission neutrons, evaluated from the data file: nu-weighted sum of the prompt and delayed products."""
import h5py
import numpy as np


def _tab(g):
    """(E_in, [(E, pdf, interpolation)]) of a continuous tabular law."""
    d = g['distribution']
    y, off, it = d[()], d.attrs['offsets'].astype(int), d.attrs['interpolation'].astype(int)
    if (d.attrs['n_discrete_lines'] != 0).any() or (g['energy'].attrs['interpolation'][1] != 2).any():
        raise ValueError('discrete lines or an interpolation other than linear in the incident energy')
    end = np.append(off[1:], y.shape[1])
    return g['energy'][()], [(y[0, a:b], y[1, a:b], i) for a, b, i in zip(off, end, it)]


def _yield(p, E):
    g = p['yield']
    if g.attrs['type'] == b'Polynomial':
        return np.polynomial.polynomial.polyval(E, g[()])
    return _fun(g)(E)


def _fun(d):
    """A tabulated function of the incident energy with its own interpolation laws, constant beyond its ends."""
    from openmc.data import Tabulated1D
    t = Tabulated1D.from_hdf5(d)
    return lambda E: np.asarray(t(np.clip(E, t.x[0], t.x[-1])), float)


def _analytic(kind, par, E, top):
    """Density of the analytic spectra at E, cut at top as the sampling by rejection does."""
    x = np.linspace(0, 1, 4001)[1:] ** 2 * top
    if kind == 'maxwell':
        f = lambda e: np.sqrt(e) * np.exp(-e / par[0])
    elif kind == 'evaporation':
        f = lambda e: e * np.exp(-e / par[0])
    else:
        f = lambda e: np.exp(-e / par[0]) * np.sinh(np.sqrt(par[1] * e))
    n = np.trapezoid(np.r_[0, f(x)], np.r_[0, x])
    return np.where(E <= top, f(np.minimum(E, top)), 0.0) / n


class Chi:
    """nu chi(E | E_in) of one nuclide."""

    def __init__(self, path, name):
        self.parts = []
        with h5py.File(path) as f:
            r = f[name]['reactions']
            has = lambda k: k in r and any(q.startswith('product') and r[k][q].attrs['particle'] == b'neutron' for q in r[k])
            ks = ['reaction_018'] if has('reaction_018') else [k for k in ('reaction_019', 'reaction_020', 'reaction_021', 'reaction_038') if has(k)]
            Eg = np.geomspace(1e-5, 3e7, 400)
            x, tot = [], 0.0
            for k in ks:                                  # first, second, ... chance fission by their share of the cross section
                d = r[k]['294K/xs']
                y = np.zeros(f[name]['energy/294K'].size)
                y[int(d.attrs.get('threshold_idx', 0)):] = d[()]
                x.append(np.interp(Eg, f[name]['energy/294K'][()], y))
                tot = tot + x[-1]
            for k, y in zip(ks, x):
                for q in r[k]:
                    if not q.startswith('product') or r[k][q].attrs['particle'] != b'neutron':
                        continue
                    p = r[k][q]
                    if p.attrs['n_distribution'] != 1:
                        raise ValueError(f'{name}: several distributions per product')
                    g = p['distribution_0/energy']
                    kind = g.attrs['type'].decode()
                    nu = _yield(p, Eg) * np.where(tot > 0, y / np.where(tot > 0, tot, 1), 1.0 if k == ks[0] else 0.0)
                    if kind == 'continuous':
                        self.parts.append((Eg, nu, *_tab(g)))
                    elif kind in ('maxwell', 'evaporation', 'watt'):
                        self.parts.append((Eg, nu, kind, ([_fun(g[z]) for z in (('a', 'b') if kind == 'watt' else ('theta',))], float(g.attrs['u']))))
                    else:
                        raise ValueError(f'{name} {q}: {kind}')

    def __call__(self, Ein, E):
        """[len(Ein), len(E)] nu chi per eV. The law between tabulated incident energies is the sampled one: a random choice of
        the two tables with energies scaled between the interpolated end points."""
        out = np.zeros((Ein.size, E.size))
        for Eg, nu, Ei, t in self.parts:
            y = np.interp(Ein, Eg, nu)
            if isinstance(Ei, str):
                fs, u = t
                for i in np.flatnonzero((y > 0) & (Ein > u)):
                    out[i] += y[i] * _analytic(Ei, [float(f(Ein[i])) for f in fs], E, Ein[i] - u)
                continue
            a = np.clip(np.searchsorted(Ei, Ein, side='right') - 1, 0, max(Ei.size - 2, 0))
            f = np.clip((Ein - Ei[a]) / (Ei[a + 1] - Ei[a]), 0, 1) if Ei.size > 1 else np.zeros(Ein.size)
            for i in range(Ein.size):
                if y[i] == 0:
                    continue
                j = a[i]
                n = [j] if Ei.size == 1 else [j, j + 1]
                lo, hi = (sum(w * t[m][0][q] for m, w in zip(n, (1 - f[i], f[i]))) for q in (0, -1))
                for m, w in zip(n, (1 - f[i], f[i])):
                    if w <= 0:
                        continue
                    x, p, it = t[m]
                    s = (hi - lo) / (x[-1] - x[0])
                    z = x[0] + (E - lo) / s
                    v = np.interp(z, x, p, left=0, right=0) if it == 2 else np.where((z >= x[0]) & (z < x[-1]), p[np.clip(np.searchsorted(x, z, side='right') - 1, 0, x.size - 1)], 0)
                    out[i] += y[i] * w * v / s
        return out
