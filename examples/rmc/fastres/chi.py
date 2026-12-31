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
    v = g[()]
    if 'breakpoints' in g.attrs and (g.attrs['interpolation'] != 2).any():
        raise ValueError('yield interpolation')
    return np.interp(E, v[0], v[1])


class Chi:
    """nu chi(E | E_in) of one nuclide."""

    def __init__(self, path, name):
        self.parts = []
        with h5py.File(path) as f:
            r = f[name]['reactions']
            if 'reaction_018' not in r:
                return
            r = r['reaction_018']
            for k in r:
                if not k.startswith('product') or r[k].attrs['particle'] != b'neutron':
                    continue
                p = r[k]
                if p.attrs['n_distribution'] != 1:
                    raise ValueError(f'{name}: several distributions per product')
                g = p['distribution_0/energy']
                if g.attrs['type'] != b'continuous':
                    raise ValueError(f'{name} {k}: {g.attrs["type"]}')
                Eg = np.geomspace(1e-5, 3e7, 400)
                self.parts.append((Eg, _yield(p, Eg), *_tab(g)))

    def __call__(self, Ein, E):
        """[len(Ein), len(E)] nu chi per eV. The law between tabulated incident energies is the sampled one: a random choice of
        the two tables with energies scaled between the interpolated end points."""
        out = np.zeros((Ein.size, E.size))
        for Eg, nu, Ei, t in self.parts:
            y = np.interp(Ein, Eg, nu)
            a = np.clip(np.searchsorted(Ei, Ein, side='right') - 1, 0, max(Ei.size - 2, 0))
            f = np.clip((Ein - Ei[a]) / (Ei[a + 1] - Ei[a]), 0, 1) if Ei.size > 1 else np.zeros(Ein.size)
            for i in range(Ein.size):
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
