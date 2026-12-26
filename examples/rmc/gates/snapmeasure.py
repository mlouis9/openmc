"""Production-measure scoring of stored representations on POD snapshots (round 9 clean set and others).

Weights. Snapshot s was drawn uniformly from the add-back call's states, so the state's |w_s| = |D_s|/dens_s
is its share of the injected absolute weight (add-back dump hd_k_001.npz). Within a snapshot the 12 design
energies are log-uniform across the field group, which is not where production's weight sits (the thermal
group's 1e-5 eV tail dominates the design's |r| but carries little production weight). Each design energy e
of class c (material x field group) is therefore reweighted by omega_c(e) = h_c(e) / d_c(e): h_c is
production's sum |w| over the states of class c whose energy is nearest to e (in log), d_c the class's design
profile sum_s (|w_s|/|R2_s|) |R2_s(e)|. The weight of a point (s, e) is |w_s|/|R2_s| x omega_c(e).
A representation's score is the weighted sum |R2 - fit(R1)| over the weighted sum |R2| (fit on one
evaluation, scored on the independent other, so fitted noise is penalized).
"""
import glob
import os

import numpy as np

RF = 0.4096


def fib_local(n):
    k = np.arange(n) + 0.5
    c = 1 - 2 * k / n
    ph = np.pi * (1 + 5 ** 0.5) * k
    s = np.sqrt(1 - c ** 2)
    return np.column_stack([s * np.cos(ph), s * np.sin(ph), c])


class Snaps:
    def __init__(self, D):
        files = sorted(glob.glob(f'{D}/pod_*.npz'), key=lambda q: int(q.split('_')[-1][:-4]))
        R1, R2, x, grp, w, Xd, Ed = [], [], [], [], [], [], []
        Hs = []
        for p in files:
            k = int(p.split('_')[-1][:-4])
            z = np.load(p)
            hd = np.load(f'{D}/hd_{k}_001.npz')
            Hs.append(hd)
            R1.append(z['R1']); R2.append(z['R2']); x.append(z['x']); grp.append(z['grp']); Xd.append(z['Xd']); Ed.append(z['Ed'])
            w.append(np.abs(hd['D'][z['sel']]) / hd['dens'][z['sel']])
            self.GE = z['GE']
        n = sum(len(a) for a in w)
        self.n = n
        self.R1 = np.concatenate(R1).reshape(n, 2, 12, 12)
        self.R2 = np.concatenate(R2).reshape(n, 2, 12, 12)
        self.x = np.concatenate(x)
        self.grp = np.concatenate(grp)
        self.w = np.concatenate(w)
        Xd = np.concatenate(Xd).reshape(n, 2, 12, 12, 3)
        self.pos = Xd[:, :, 0, 0, :]
        self.Ed = np.concatenate(Ed).reshape(n, 2, 12, 12)[:, 0, 0, :]
        self.rad = np.hypot(self.x[:, 0], self.x[:, 1])
        self.fuel = self.rad < RF
        self.rpos = np.hypot(self.pos[..., 0], self.pos[..., 1])
        # production |w| by class and design energy
        r = np.concatenate([h['r'] for h in Hs]); E = np.concatenate([h['E'] for h in Hs])
        ww = np.concatenate([np.abs(h['D']) / h['dens'] for h in Hs])
        fu = np.hypot(r[:, 0], r[:, 1]) < RF
        g = np.clip(np.searchsorted(self.GE, E, side='right') - 1, 0, len(self.GE) - 2)
        self.share = {}
        self.omega = np.ones((n, 12))
        floor = np.abs(self.R2).sum((1, 2, 3))
        a = self.w / np.maximum(floor, 1e-300)
        for gg in np.unique(self.grp):
            for f in (True, False):
                s = (self.grp == gg) & (self.fuel == f)
                if not s.any():
                    continue
                le = np.log(self.Ed[s][0])
                edges = np.concatenate([[-np.inf], (le[1:] + le[:-1]) / 2, [np.inf]])
                m = (g == gg) & (fu == f)
                h = np.histogram(np.log(E[m]), edges, weights=ww[m])[0]
                dprof = (a[s, None] * np.abs(self.R2[s]).sum((1, 2))).sum(0)
                om = h / h.sum() / np.maximum(dprof / dprof.sum(), 1e-300)
                self.omega[s] = om
                self.share[(int(gg), f)] = ww[m].sum() / ww.sum()
        self.pw = a[:, None] * self.omega                    # point weight per (s, e)

    def classes(self, min_n=20):
        out = []
        lab = {0: 'th', 5: 'epi', 6: 'mid', 7: 'fast'}
        for g in (0, 5, 6, 7):
            for f in (True, False):
                s = np.nonzero((self.grp == g) & (self.fuel == f))[0]
                if len(s) >= min_n:
                    out.append((('F' if f else 'M') + lab[g], s))
        out.append(('ALL', np.arange(self.n)))
        return out

    def score(self, res, s, energy_weights=True):
        """res (n, 2, 12, 12) = R2 - fit; fraction left in class s."""
        pw = self.pw[s] if energy_weights else (self.pw[s] / self.omega[s])
        num = (pw * np.abs(res[s]).sum((1, 2))).sum()
        den = (pw * np.abs(self.R2[s]).sum((1, 2))).sum()
        return num / den

    def noise_res(self):
        return (self.R1 - self.R2) / np.sqrt(2)


def harm(kind):
    a, b, c = fib_local(12).T
    one = np.ones(12)
    return {'P0': [one],
            'CYL1': [one, a],
            'P1': [one, a, b, c],
            'CYL2': [one, a, a * a - b * b, 3 * c * c - 1],
            'P2': [one, a, b, c, a * b, a * c, b * c, a * a - b * b, 3 * c * c - 1],
            'CYL3': [one, a, a * a - b * b, 3 * c * c - 1, a * (3 * c * c - 1), a * (a * a - 3 * b * b)],
            'CYL4': [one, a, a * a - b * b, 3 * c * c - 1, a * (3 * c * c - 1), a * (a * a - 3 * b * b),
                     35 * c ** 4 - 30 * c ** 2 + 3, (a * a - b * b) * (7 * c * c - 1), a ** 4 - 6 * a * a * b * b + b ** 4],
            }[kind]


def fit_per_snapshot(S, kind, perpos=False, eblock=1):
    Hk = np.column_stack(harm(kind))
    P = Hk @ np.linalg.pinv(Hk)                                 # 12x12 projector per position
    Y1, Y2 = S.R1, S.R2
    if perpos:
        F = np.einsum('de,npeE->npdE', P, Y1)
    else:
        # region-flat: same coefficients at both positions -> project the position-mean
        m = Y1.mean(1, keepdims=True)
        F = np.repeat(np.einsum('de,npeE->npdE', P, m), 2, axis=1)
    if eblock > 1:
        F = np.concatenate([np.repeat(F[..., e:e + eblock].mean(-1, keepdims=True), min(eblock, 12 - e), -1)
                            for e in range(0, 12, eblock)], -1)
    return Y2 - F


def fit_shell_shared(S, kind, edges, weight=None):
    """One coefficient vector per (group, radial shell, design energy), shared by every design position in the
    shell (a cell calculation's degrees of freedom). Weighted mean of per-position harmonic coefficients of R1."""
    Hk = np.column_stack(harm(kind))
    Hp = np.linalg.pinv(Hk)
    C1 = np.einsum('kd,npdE->npkE', Hp, S.R1)
    sh = np.digitize(S.rpos, edges)
    wt = (S.pw.mean(1) if weight is None else weight)[:, None] * np.ones((1, 2))
    fit = np.zeros_like(S.R2)
    for g in np.unique(S.grp):
        for s in np.unique(sh[S.grp == g]):
            m = (S.grp[:, None] == g) & (sh == s)
            ww = wt * m
            cbar = np.einsum('np,npkE->kE', ww, C1) / ww.sum()
            i, p = np.nonzero(m)
            fit[i, p] = np.einsum('dk,kE->dE', Hk, cbar)
    return S.R2 - fit
