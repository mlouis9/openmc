"""Expected first-flight response of the fresh injection (fresh-injection
control).

The bank flown in generation n holds the residual injected at the end of
generation n-1, scaled by (s_s, s_f), whose expectation given the
amplitudes (a, b, k) used to make it is, per tag t,

    E[fresh_t] = s_t ( sum_u a_u (K Q_u)_t / k^[t = f]  -  b_t Q_t ),

with Q_u the field's emission of source tag u and K the CE collision
operator (scattering and fission emission of one flight and collision,
fission without the 1/k). The expected-value regional nu-fission tally r
of the fresh entries' flights therefore has the expectation

    E0 = sum_t s_t ( sum_u a_u rho[t, u] / k^[t = f] - b_t phi[t] ),
    phi[u] = <r, Q_u>,  rho[t, u] = <r, (K Q_u)_t>,

which this module estimates once from the field (positive source
particles, one flight and their children's flights). Replacing the fresh
entries' realized tally by E0 is exact for any estimate of phi and rho that
is independent of the run; its error is a run-fixed error of the size of the
estimate's own."""
import time
import numpy as np


class FieldSampler:
    """Exact importance sampler of the field's emission Q_t(x, E): region and
    group by V_r Q_{t,r,g}, fine bin within the group by the lift's midpoint
    mass, energy uniform in the bin, uniform in the region, isotropic, with
    weight M_t h(E) dE_j / (pi_j N) (positive; exact for the continuous lift)."""

    def __init__(self, rmc, rep):
        self.rmc, self.rep = rmc, rep
        self.G = rmc.field_groups()
        R = rep.R
        self.Q = {t: np.array([rmc.field_emission(r, t) for r in range(R)]) for t in 'sf'}
        self.fine = np.asarray(rep.fine)
        self.mid = 0.5 * (self.fine[:-1] + self.fine[1:])
        self.f2g = np.clip(np.searchsorted(self.G, self.mid, side='right') - 1, 0, len(self.G) - 2)

    def mass(self, t):
        return float((self.rep.V[:, None] * self.Q[t]).sum())

    def sample(self, t, n, rng):
        rep, rmc = self.rep, self.rmc
        P = rep.V[:, None] * self.Q[t]
        M = float(P.sum())
        c = np.cumsum(P.ravel())
        cell = np.minimum(np.searchsorted(c, rng.random(n) * c[-1], side='right'), P.size - 1)
        G = P.shape[1]
        reg, g = cell // G, cell % G
        # fine bin within the group by the lift's midpoint mass (per material
        # or region lift: evaluated at the region)
        E = np.empty(n)
        w = np.empty(n)
        order = np.argsort(reg * G + g, kind='stable')
        keys = (reg * G + g)[order]
        starts = np.r_[0, np.flatnonzero(np.diff(keys)) + 1]
        ends = np.r_[starts[1:], n]
        for s0, s1 in zip(starts, ends):
            idx = order[s0:s1]
            r_, g_ = int(reg[idx[0]]), int(g[idx[0]])
            js = np.flatnonzero(self.f2g == g_)
            m = rmc.field_shape(np.full(js.size, r_), self.mid[js], t) * np.diff(self.fine)[js]
            m = np.maximum(m, 0.0)
            if not m.sum() > 0:
                m = np.diff(self.fine)[js].copy()
            pi = m / m.sum()
            jj = js[np.minimum(np.searchsorted(np.cumsum(pi), rng.random(idx.size), side='right'), js.size - 1)]
            lo, hi = self.fine[jj], self.fine[jj + 1]
            Ei = lo + (hi - lo) * rng.random(idx.size)
            h = rmc.field_shape(np.full(idx.size, r_), Ei, t)
            pij = pi[np.searchsorted(js, jj)]
            E[idx] = Ei
            w[idx] = M * h * (hi - lo) / (pij * n)
        r = np.empty((n, 3))
        todo = np.arange(n)
        while todo.size:
            lo, hi = rep.lo[reg[todo]], rep.hi[reg[todo]]
            cand = lo + (hi - lo) * rng.random((todo.size, 3))
            ok = rmc.field_locate(cand) == reg[todo]
            r[todo[ok]] = cand[ok]
            todo = todo[~ok]
        mu = 2 * rng.random(n) - 1
        ph = 2 * np.pi * rng.random(n)
        st = np.sqrt(1 - mu ** 2)
        u = np.column_stack([st * np.cos(ph), st * np.sin(ph), mu])
        return dict(r=r, u=u, E=E, w=w)


def responses(rmc, rep, n, seed, batches=8, verbose=True):
    """phi[u, R] and rho[t, u, R] (fission children with nu, without 1/k),
    each with its batch standard error. n samples per source tag."""
    fs = FieldSampler(rmc, rep)
    R = rmc.field_n_regions()
    PHI = np.zeros((batches, 2, R))
    RHO = np.zeros((batches, 2, 2, R))
    t0 = time.time()
    nb = max(n // batches, 1)
    for b in range(batches):
        rng = np.random.default_rng(seed + 7919 * b)
        for iu, u in enumerate('sf'):
            p = fs.sample(u, nb, rng)
            B = rmc.Bank(r=p['r'], u=p['u'], E=p['E'], w=p['w'], tag=np.full(nb, iu, np.int32))
            o, st, aux = rmc.propagate_aux(B, nb, 1.0, seed=seed + 31 * b + iu, children=True,
                                           region_tally=True)
            ch = o.arrays(); o.free(); B.free()
            PHI[b, iu] = aux['region_nf_ev']
            for it in range(2):
                sel = ch['tag'] == it
                m = int(sel.sum())
                if m == 0:
                    continue
                C = rmc.Bank(r=ch['r'][sel], u=ch['u'][sel], E=ch['E'][sel], w=ch['w'][sel],
                             tag=np.full(m, it, np.int32))
                o2, st2, a2 = rmc.propagate_aux(C, m, 1.0, seed=seed + 97 * b + 11 * iu + it,
                                                children=False, region_tally=True)
                o2.free(); C.free()
                RHO[b, it, iu] = a2['region_nf_ev']
        if verbose:
            print(f'  fresh control: batch {b + 1}/{batches}  {time.time() - t0:.0f} s', flush=True)
    se = lambda X: X.std(0, ddof=1) / np.sqrt(batches)
    return dict(phi=PHI.mean(0), rho=RHO.mean(0), phi_se=se(PHI), rho_se=se(RHO),
                PHI=PHI, RHO=RHO, n=n, time=time.time() - t0)


def expected(resp, a, b, k, s):
    """E0[R]: the fresh entries' expected regional tally."""
    rho, phi = resp['rho'], resp['phi']
    out = np.zeros(phi.shape[1])
    for it in range(2):
        kf = k if it == 1 else 1.0
        out += s[it] * ((a[0] * rho[it, 0] + a[1] * rho[it, 1]) / kf - b[it] * phi[it])
    return out
