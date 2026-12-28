"""Load balancing of on-the-fly estimates of frozen-field quantities.

Several quantities the residual iteration needs are properties of the frozen
field (the per-tag production X and net loss L of its first-flight flux, the
field's part of every regional tally). They are estimated during the run and
accumulated as running means over the generations in which they are sampled.
Their error is common to all generations, so it adds to the variance of the
active average of the bank's part:

    Var(k_hat) = sigma_B^2 + sigma_C^2,   sigma_B^2 = tau Var(D) / (N L^2),
                                         sigma_C^2 = v_C / n_C,

with N active generations of the bank, n_C sampled generations of the
constants, v_C the variance (in k) of one sample. With t_B and t_C the time
per generation of the bank and per sample of the constants, the variance per
unit time is smallest when n_C t_C / (N t_B) = sqrt(v_C t_C / (tau Var t_B)),
which is equivalent to sigma_C^2 / sigma_B^2 = T_C / T_B (cumulative times).
The gate below samples the constants in a generation exactly when the
left-hand side exceeds the right-hand side, so accumulation stops while the
constants are precise enough and resumes when the bank's error has fallen
below theirs again. The decision uses only earlier generations.
"""
import os
import numpy as np


class Gate:
    """One sampled quantity's on/off decision (see module docstring)."""

    def __init__(self, name, n_min=4, inactive_max=12, tau_prior=3.0, ratio_cap=None):
        self.name = name
        self.n_min, self.inactive_max, self.tau_prior = n_min, inactive_max, tau_prior
        self.n = 0                     # samples taken
        self.T_C = 0.0                 # time spent sampling
        self.T_B = 0.0                 # time spent on everything else
        self.log = []                  # per generation: on, sigma_C^2, sigma_B^2, T_C/T_B
        self.n_active = 0              # samples taken in the active part

    def decide(self, active, var_sample, bank_var_mean):
        """active: whether the balance sums are running; var_sample: variance
        (in the target's units) of one sample, or None; bank_var_mean: the
        bank's variance of the active mean in the same units, or None."""
        if self.n < self.n_min:
            on = True
        elif not active:
            on = self.n < self.inactive_max
        elif var_sample is None or bank_var_mean is None or not bank_var_mean > 0:
            on = self.T_C < 0.1 * max(self.T_B, 1e-30)
        else:
            sc2 = var_sample / self.n
            on = sc2 / bank_var_mean > self.T_C / max(self.T_B, 1e-30)
        self.log.append(dict(on=bool(on), n=self.n, var=var_sample, bank=bank_var_mean,
                             tshare=self.T_C / max(self.T_B, 1e-30)))
        return on

    def count(self, active, var_sample, bank_var_mean, n_gen, m_max=8):
        """Number of samples to draw in this generation. In the active part
        the per-generation sampling density that minimizes the variance per
        unit time is m* = sqrt(v_C t_B / (v_B t_C)), with v_C the variance of
        one sample, v_B = N sigma_B^2 the bank's variance per generation, and
        t_B, t_C the time per generation and per sample; the gate draws
        enough samples to keep the cumulative count at m* times the number of
        active generations (none while the constants are ahead, up to m_max
        when they are behind). Outside the active part, as decide()."""
        if not active or var_sample is None or bank_var_mean is None or not bank_var_mean > 0 \
                or self.n < self.n_min or n_gen < 1:
            return 1 if self.decide(active, var_sample, bank_var_mean) else 0
        t_c = self.T_C / max(self.n, 1)
        t_b = self.T_B / max(len(self.log), 1)
        v_b = bank_var_mean * n_gen
        m_star = np.sqrt(var_sample * t_b / max(v_b * max(t_c, 1e-9), 1e-300))
        want = int(np.ceil(m_star * n_gen - self.n_active))
        m = int(min(max(want, 0), m_max))
        self.log.append(dict(on=bool(m > 0), m=m, n=self.n, var=var_sample, bank=bank_var_mean,
                             tshare=self.T_C / max(self.T_B, 1e-30), m_star=float(m_star)))
        return m

    def add_time(self, t_sample, t_other):
        self.T_C += t_sample
        self.T_B += t_other


def tau_batch(x, n_batch=8, prior=3.0, min_len=40):
    """Integrated autocorrelation by batch means, with a prior for short
    series, clamped to [1, 10]."""
    x = np.asarray(x, float)
    if x.size < min_len:
        return prior
    m = x[: (x.size // n_batch) * n_batch].reshape(n_batch, -1).mean(axis=1)
    v = x.var(ddof=1)
    if not v > 0:
        return prior
    tau = m.var(ddof=1) * (x.size // n_batch) / v
    return float(min(max(tau, 1.0), 10.0))


class ConstantBalancer:
    """Running means of X and L (2 tags each) with a gate; also keeps the
    bank's balance series D_n for sigma_B."""

    def __init__(self, reset_gen):
        self.reset = reset_gen
        self.gen = -1
        self.gate = Gate('constants')
        self.X, self.L = [], []        # per sample
        self.D = []                    # active generations
        self.Lbar = []
        self.on = False
        self._t_last = None
        self._t_sample = 0.0
        # precomputed constants (stage8 --const-fixed): dict(X, L) of the
        # frozen field, estimated once beforehand by independent samples;
        # the run then never samples them
        self.fixed = None

    def start_generation(self, k, P_B, A_B, L_now, t_now):
        """Called once per generation before the constants are used."""
        self.gen += 1
        if self._t_last is not None:
            self.gate.add_time(self._t_sample, max(t_now - self._t_last - self._t_sample, 0.0))
        self._t_last, self._t_sample = t_now, 0.0
        active = self.gen > self.reset
        if active:
            self.D.append(P_B - k * A_B)
            self.Lbar.append(L_now)
        self.k = k
        var_s = self.sample_var(k)
        bank = None
        if len(self.D) >= 10:
            L = np.mean(self.Lbar)
            bank = tau_batch(self.D) * np.var(self.D, ddof=1) / len(self.D) / L ** 2
        self.on = False if self.fixed is not None else self.gate.decide(active, var_s, bank)
        return self.on

    def sample_var(self, k):
        """Variance in k of one sample of (X, L) at unit amplitudes."""
        if len(self.X) < 3 or len(self.L) < 3:
            return None
        X = np.array(self.X).sum(axis=1)
        L = np.array(self.L).sum(axis=1)
        Lm = L.mean()
        return float(k ** 2 * (X.var(ddof=1) / X.mean() ** 2 + L.var(ddof=1) / Lm ** 2))

    def add(self, kind, value, t):
        (self.X if kind == 'X' else self.L).append(np.asarray(value, float))
        self._t_sample += t
        if kind == 'X':
            self.gate.n += 1

    def mean(self, kind):
        if self.fixed is not None:
            return np.asarray(self.fixed[kind], float)
        v = self.X if kind == 'X' else self.L
        return np.mean(v, axis=0) if v else None

    def sigma_c(self, k):
        if self.fixed is not None:
            return self.fixed.get('sigma_k')
        v = self.sample_var(k)
        return None if v is None else float(np.sqrt(v / max(len(self.X), 1)))

    def summary(self, k):
        on = [g['on'] for g in self.gate.log]
        return dict(samples=len(self.X), generations=len(on), on_share=float(np.mean(on)) if on else 0.0,
                    T_C=self.gate.T_C, T_B=self.gate.T_B, sigma_c=self.sigma_c(k),
                    tau=tau_batch(self.D) if self.D else None,
                    on=[int(x) for x in on])


class QoiAccumulator:
    """On-the-fly active average of regional rates R_i = (a . X_i + B_i) / f.

    X_i (per tag) is the frozen field's regional rate per unit amplitude, a
    running mean over the generations in which it is sampled (load balanced
    by a Gate against the bank part's variance, in RMS relative units over the
    regions). B_i is the bank's collision estimate of generation n. The active
    estimate after N generations is

        R_i = (sum_n a_n . Xbar_i + sum_n B_n,i) / sum_n f_n,

    recomputed with the latest Xbar, and its uncertainty combines the bank
    part (batch means over generations) with the field part's error
    (sample variance of X_i over samples / number of samples)."""

    def __init__(self, reset_gen, regions=None, density=True, m_max=8):
        self.reset = reset_gen
        self.density, self.m_max = density, m_max
        self.regions = regions
        self.gen = -1
        self.gate = Gate('qoi_field')
        self.Xs = []                      # samples [R, 2]
        self.a, self.B, self.f = [], [], []
        self._t_last, self._t_sample = None, 0.0

    def _sel(self, x):
        x = np.asarray(x, float)
        return x if self.regions is None else x[self.regions]

    def step(self, a, f, B, sample, t_now):
        """sample: callable returning X [R, 2] (fresh estimate); B [R]."""
        import time as _time
        self.gen += 1
        if self._t_last is not None:
            self.gate.add_time(self._t_sample, max(t_now - self._t_last - self._t_sample, 0.0))
        self._t_last, self._t_sample = t_now, 0.0
        active = self.gen > self.reset
        if active:
            self.a.append(np.asarray(a, float))
            self.B.append(self._sel(B))
            self.f.append(float(f))
        var_s, bank = self._variances()
        m = self.gate.count(active, var_s, bank, len(self.f), m_max=self.m_max) if self.density \
            else int(self.gate.decide(active, var_s, bank))
        for j in range(m):
            t0 = _time.perf_counter()
            X = np.asarray(sample(j), float)
            self.Xs.append(self._sel(X))
            self._t_sample += _time.perf_counter() - t0
            self.gate.n += 1
            if active:
                self.gate.n_active += 1
        Xbar = np.mean(self.Xs, axis=0)
        return (a[0] * Xbar[:, 0] + a[1] * Xbar[:, 1] + self._sel(B)) / f

    def _variances(self):
        """Per-sample relative variance of the field part of R and the bank
        part's relative variance of its active mean, both RMS over regions
        and both relative to the current estimate of R. The field part of R
        is abar X / fbar with abar the mean amplitude per tag."""
        if len(self.Xs) < 3 or len(self.B) < 10:
            return None, None
        A = np.array(self.a)
        F = np.array(self.f)
        abar = A.sum(axis=1).mean() / 2.0
        XF = np.array(self.Xs).sum(axis=2) * abar / F.mean()   # [n, R]
        Bn = np.array(self.B) / F[:, None]
        mean = XF.mean(axis=0) + Bn.mean(axis=0)
        ok = mean > 0
        vX = np.mean(XF[:, ok].var(axis=0, ddof=1) / mean[ok] ** 2)
        tau = np.mean([tau_batch(Bn[:, i]) for i in np.flatnonzero(ok)[:8]]) if Bn.shape[0] >= 40 else 1.5
        vB = np.mean(Bn[:, ok].var(axis=0, ddof=1) / mean[ok] ** 2) * tau / Bn.shape[0]
        return float(vX), float(vB)

    def summary(self):
        if not self.f:
            return None
        A = np.array(self.a)
        Xbar = np.mean(self.Xs, axis=0)
        Bs = np.array(self.B)
        F = np.array(self.f)
        field = A[:, :1] * Xbar[None, :, 0] + A[:, 1:] * Xbar[None, :, 1]
        R = (field.sum(axis=0) + Bs.sum(axis=0)) / F.sum()
        y = (field + Bs) / F[:, None]             # per generation, final Xbar
        nb = 10 if len(F) >= 50 else max(2, len(F) // 5)
        m = y[: (len(y) // nb) * nb].reshape(nb, -1, y.shape[1]).mean(axis=1)
        sd_bank = m.std(axis=0, ddof=1) / np.sqrt(nb)
        X = np.array(self.Xs).sum(axis=2)
        sd_field = X.std(axis=0, ddof=1) / np.sqrt(len(X)) * A.sum(axis=1).mean() / 2 / F.mean() \
            if len(X) > 1 else np.zeros_like(R)
        sd = np.sqrt(sd_bank ** 2 + sd_field ** 2)
        rel = sd / np.where(R > 0, R, np.inf)
        on = [g['on'] for g in self.gate.log]
        ms = [g.get('m', int(g['on'])) for g in self.gate.log]
        return dict(m_mean=float(np.mean(ms)) if ms else 0.0, R=R.tolist(), sd=sd.tolist(), sd_bank=sd_bank.tolist(), sd_field=sd_field.tolist(),
                    rel_rms=float(np.sqrt(np.mean(rel[R > 0] ** 2))),
                    rel_bank_rms=float(np.sqrt(np.mean((sd_bank / np.maximum(R, 1e-300))[R > 0] ** 2))),
                    rel_field_rms=float(np.sqrt(np.mean((sd_field / np.maximum(R, 1e-300))[R > 0] ** 2))),
                    samples=len(self.Xs), on_share=float(np.mean(on)) if on else 0.0,
                    T_C=self.gate.T_C, T_B=self.gate.T_B, n_active=len(F))


class RayQoi:
    """Regional nu-fission rates with the field part tallied on the residual
    rays (MG-consistent first-flight decomposition, no separate sampling):

        R_r = ( sum_n [ L_r(a_n) + D_r,n ] + sum_n B_r,n ) / sum_n f_n,

    L_r(a) = sum_g sigma_rg (a_s Phi_s,rg + a_f Phi_f,rg) the low part from the
    tandem MG sweeps (Phi accumulated over the run, ratio estimate), sigma_rg =
    int_g nuSigma_f(E) h_rg(E) dE with the region's flux lift h, and D_r,n the
    rays' CE-minus-reconstructed-MG first-flight difference of generation n
    (lane records of the MG rays, scaled by the MG stride). B the bank's
    collision estimate of nu-fission."""

    capture = False     # response = one nuclide's capture (rmc.long_ray_set_qoi_capture)

    def allocate(self, K, t_gen, t_q, k_min=4, k_max=512, n_min=8):
        """Variance-optimal number of tally-only energies per ray for the next
        generation. With the pin response's per-generation variance written as
        v_1 / K (rays' difference term, v_1 per energy) plus V_B (the rest:
        bank and add-back), and the generation's cost as c_1 K + C_B, the
        product (v_1/K + V_B)(c_1 K + C_B) is least at

            K* = sqrt(v_1 C_B / (V_B c_1)),

        where the difference term's variance share and its cost share are
        equal. v_1 from K_n (D_n/f_n - mean)^2 over the active generations,
        V_B from the variance of (B_n)/f_n, c_1 from the records' measured
        time; V_B from batch means once 40 generations are in, since the bank's term is
        autocorrelated. Returns (K_next, diagnostics)."""
        if len(self.f) < n_min:
            return K, None
        F = np.array(self.f)
        Dsrc = self.Dl if (getattr(self, 'ql_primary', False) and getattr(self, 'Dl', None)) else self.D
        yD = np.array(Dsrc[-len(F):]).sum(1) / F
        yB = np.array(self.B).sum(1) / F
        Kn = np.array(self._K_hist[-len(F):], float)
        v1 = float(np.mean(Kn * (yD - yD.mean()) ** 2) * len(F) / (len(F) - 1))
        VB = float(yB.var(ddof=1))
        if len(F) >= 40:
            # the bank's term is autocorrelated (tau of 5-7 generations): its asymptotic
            # variance per generation from 10 batch means replaces the white one
            nb = 10
            m_ = (len(yB) // nb) * nb
            VB = max(VB, float(yB[len(yB) - m_:].reshape(nb, -1).mean(1).var(ddof=1) * (m_ // nb)))
        c1 = max(t_q / max(K, 1), 1e-9)
        CB = max(t_gen - t_q, 1e-6)
        Ks = np.sqrt(v1 * CB / max(VB * c1, 1e-300))
        Kn_ = int(np.clip(4 * round(np.sqrt(Ks * K) / 4), k_min, k_max))   # damped (geometric mean)
        info = dict(K=K, K_star=float(Ks), K_next=Kn_, v1=v1, VB=VB, c1=c1, CB=CB,
                    var_share_D=float(v1 / K / (v1 / K + VB)), cost_share_D=float(c1 * K / (c1 * K + CB)))
        self.alloc_hist = getattr(self, 'alloc_hist', []) + [info]
        return Kn_, info

    def __init__(self, rmc, lr, lifts, reset_gen, regions, alt_lifts=None, nr_shapes=(), band_rays=0):
        self.lr, self.reset, self.regions = lr, reset_gen, np.asarray(regions)
        self.gen = -1
        self.fine, self.hphi, self.rows, self.sig = self._tables(rmc, lr, lifts)
        # tally-only shaped lifts: h_s(E) = h(E) s(E) / <s>_bin with s the
        # piecewise-linear interpolant (on the union grid) of the narrow-
        # resonance shape 1 / (Sigma_t,m(E) + Sigma_e) of the region's
        # material; any fixed h keeps L + D exact, so each shape is a
        # paired alternative decomposition of the same rays
        self.nr = [self._nr_tables(rmc, lr, float(se)) for se in nr_shapes]
        # band-lane decomposition (band_rays > 0): D_b = CE minus the rays' own
        # band-lane fission, L_b the band model's first-flight fission from
        # band sweeps of the frozen field (both tags, accumulated), with exact
        # lane constants int_lane nuSigma_f(E) dE / (E mass) for the decode
        # gk = 1 / (E mass) of the lanes; L_b + D_b is exact for the same
        # reason as L + D
        self.band_rays = int(band_rays)
        self.rmc = rmc
        if self.band_rays > 0:
            self.nfl = self._lane_nf(rmc, lr)
            self.Phi_b = None
            self.n_b = 0
            self.Db, self.Fb = [], []
        self.Dnr = [[] for _ in self.nr]
        self.nr_se = [float(se) for se in nr_shapes]
        # a second lift set for the same decomposition: any fixed h makes
        # L + D exact (L and D use the same h), so the field's lifts can be
        # replaced by better-fitting ones for the tally alone
        self.alt = self._tables(rmc, lr, alt_lifts) if alt_lifts else None
        self.D2 = []
        self.k_mg = None
        self.a, self.D, self.B, self.f = [], [], [], []

    @staticmethod
    def _tables(rmc, lr, lifts):
        import h5py
        edges = np.array(rmc.field_groups())
        with h5py.File(lifts) as lf:
            fine = lf['fine_edges'][()]
            hphi = lf['h_phi'][()].reshape(-1, fine.size - 1)
            if 'region_rows' in lf:
                rows = lf['region_rows'][()]
            else:
                mids = lf['material_ids'][()]
                id2row = {int(m): j for j, m in enumerate(mids)}
                rows = np.array([id2row.get(int(lr.ctx['mats'].get(int(mi), -1)), 0) if mi >= 0 else 0
                                 for mi in lr.region_mat])
        R, G = len(lr.V), edges.size - 1
        sig = np.zeros((R, G))
        for mi, mid in lr.ctx['mats'].items():
            regs = np.flatnonzero(lr.region_mat == mi)
            if regs.size == 0:
                continue
            for g in range(G):
                pts = np.union1d(np.asarray(lr.ctx['grids'][g], float),
                                 fine[(fine >= edges[g]) & (fine <= edges[g + 1])])
                pts = pts[(pts >= max(edges[g], 1e-5)) & (pts <= edges[g + 1])]
                # the QOI response: nu-fission, or one nuclide's capture (--qoi-capture),
                # the same cross section the rays' records carry in pf
                nf = rmc.xs_capture(mid, pts) if RayQoi.capture else rmc.xs(mid, pts)[2]
                if not np.any(nf > 0):
                    continue
                jb = np.clip(np.searchsorted(fine, 0.5 * (pts[:-1] + pts[1:]), side='right') - 1, 0, fine.size - 2)
                seg = 0.5 * (nf[:-1] + nf[1:]) * np.diff(pts)
                for r in regs:
                    sig[r, g] = float(np.sum(seg * hphi[rows[r], jb]))
        return fine, hphi, rows, sig

    @staticmethod
    def _lane_nf(rmc, lr):
        """Lane nu-fission constants [R, NL] of every region's material."""
        ctx = lr.ctx
        off = np.asarray(lr.off, np.int64)
        G = off.size - 1
        R = len(lr.V)
        nfl = np.zeros((R, int(off[-1])))
        for mi, mid in ctx['mats'].items():
            regs = np.flatnonzero(lr.region_mat == mi)
            if regs.size == 0:
                continue
            row = np.zeros(int(off[-1]))
            for g in range(G):
                inf = ctx['info'].get((mi, g))
                if inf is None:
                    continue
                e = np.asarray(ctx['grids'][g], float)
                band = np.asarray(inf['band'], np.int64)
                mass = np.asarray(inf['mass'], float)
                _, _, nf = rmc.xs(mid, e)
                if not np.any(nf > 0):
                    continue
                # int (a + b E) / E dE over each interval, nuSigma_f linear in E
                E1, E2 = e[:-1], e[1:]
                b_ = (nf[1:] - nf[:-1]) / (E2 - E1)
                a_ = nf[:-1] - b_ * E1
                v = a_ * np.log(E2 / E1) + b_ * (E2 - E1)
                lanes = np.bincount(band, weights=v, minlength=mass.size) / mass
                n_ = min(lanes.size, int(off[g + 1] - off[g]))
                row[off[g]:off[g] + n_] = lanes[:n_]
            nfl[regs] = row
        return nfl

    def _nr_tables(self, rmc, lr, se):
        """Shape tables of one escape cross section se: per material the
        union grid with s at its points, the bin means <s> on the lift's
        fine bins, and sigma_rg of the shaped lift (exact product integral
        of the two piecewise-linear factors on every grid interval)."""
        edges = np.array(rmc.field_groups())
        fine, hphi, rows = self.fine, self.hphi, self.rows
        R, G = len(lr.V), edges.size - 1
        sig = np.zeros((R, G))
        grid, sval, smean = {}, {}, {}
        for mi, mid in lr.ctx['mats'].items():
            regs = np.flatnonzero(lr.region_mat == mi)
            pts = np.unique(np.concatenate([np.asarray(lr.ctx['grids'][g], float) for g in range(G)] + [fine]))
            pts = pts[(pts >= max(fine[0], 1e-5)) & (pts <= fine[-1])]
            tot, _, nf = rmc.xs(mid, pts)
            sv = 1.0 / (tot + se)
            # bin means of the piecewise-linear s over each fine bin
            jb = np.clip(np.searchsorted(fine, 0.5 * (pts[:-1] + pts[1:]), side='right') - 1, 0, fine.size - 2)
            dE = np.diff(pts)
            sint = 0.5 * (sv[:-1] + sv[1:]) * dE
            sm = np.bincount(jb, weights=sint, minlength=fine.size - 1) / np.maximum(np.diff(fine), 1e-300)
            sm = np.where(sm > 0, sm, 1.0)
            grid[mi], sval[mi], smean[mi] = pts, sv, sm
            if regs.size == 0 or not np.any(nf > 0):
                continue
            # int over each interval of (linear nf)(linear s)
            a0, a1, b0, b1 = nf[:-1], nf[1:], sv[:-1], sv[1:]
            prod = dE * (a0 * b0 / 3.0 + (a0 * b1 + a1 * b0) / 6.0 + a1 * b1 / 3.0)
            gidx = np.clip(np.searchsorted(edges, 0.5 * (pts[:-1] + pts[1:]), side='right') - 1, 0, G - 1)
            for r in regs:
                v = prod * hphi[rows[r], jb] / sm[jb]
                sig[r] = np.bincount(gidx, weights=v, minlength=G)
        return dict(grid=grid, sval=sval, smean=smean, sig=sig)

    def step(self, a, f, B, k_mg, k_n, stride):
        """After a generation: the rays' difference term from its lane records."""
        self.gen += 1
        lr = self.lr
        tl = lr._last_tallies
        R = len(lr.V)
        qsel = None
        if tl is not None and len(tl.get('E', [])) and 'lane' in tl and np.any(tl['lane'] == -2):
            # tally-only energies (lr_qoi_K): the difference term from them alone
            qsel = tl['lane'] == -2
        def diff(fine, hphi, rows):
            D = np.zeros(R)
            if tl is not None and len(tl.get('E', [])):
                ok = np.isfinite(tl['m0']) & np.isfinite(tl['m1'])
                if qsel is not None:
                    ok &= qsel
                reg = tl['region'][ok]
                jf = np.clip(np.searchsorted(fine, tl['E'][ok], side='right') - 1, 0, fine.size - 2)
                h = hphi[rows[reg], jf]
                d = tl['fce'][ok] - tl['ck'][ok] * tl['pf'][ok] * h * (a[0] * tl['m0'][ok] + a[1] * tl['m1'][ok])
                # fce carries nuSigma_f k_n / k_mg: back to nuSigma_f
                D = np.bincount(reg, weights=d, minlength=R) * stride * k_mg / k_n
                # diagnostic: the fuel regions' difference term by energy band
                fu = np.isin(reg, self.regions)
                bnd = np.searchsorted([1.0, 1e3, 1e5], tl['E'][ok][fu])
                self._dband = np.bincount(bnd, weights=d[fu], minlength=4) * stride * k_mg / k_n
            return D
        self._dband = np.zeros(4)
        D = diff(self.fine, self.hphi, self.rows)
        Dl = None
        if getattr(self, 'ql', None) is not None and tl is not None and 'ml0' in tl:
            # the QOI's RESOLVE lanes on the same rays (patch 0099): d = CE less the lanes'
            # flux at the record's energy, sum_l U_l(E) int psi_l / E per tag
            okq = np.isfinite(tl['ml0']) & np.isfinite(tl['ml1'])
            if qsel is not None:
                okq &= qsel
            regq = tl['region'][okq]
            dq = tl['fce'][okq] - tl['ck'][okq] * tl['pf'][okq] * (a[0] * tl['ml0'][okq] + a[1] * tl['ml1'][okq])
            Dl = np.bincount(regq, weights=dq, minlength=R) * stride * k_mg / k_n
        if qsel is not None and self.gen > self.reset:
            # local parts of the tally-only records (diagnostic of a known-mean
            # control): CE q/Sigma and the lifted MG q_g/Sigma_g over each
            # scored length
            okl = qsel & np.isfinite(tl['fb'])
            regl = tl['region'][okl]
            jfl = np.clip(np.searchsorted(self.fine, tl['E'][okl], side='right') - 1, 0, self.fine.size - 2)
            hl = self.hphi[self.rows[regl], jfl]
            dl_ = tl['fr'][okl] - tl['ck'][okl] * tl['pf'][okl] * hl * tl['fb'][okl]
            k_mg_, k_n_ = k_mg, k_n
            self.Dloc = getattr(self, 'Dloc', []) + [
                (np.bincount(regl, weights=dl_, minlength=R) * stride * k_mg_ / k_n_)[self.regions]]
        if getattr(lr, 'd_beta', 0.0) and tl is not None and len(tl.get('E', [])):
            # lagged D-importance of the ray energies: per fine bin of the
            # proposal, the rms over ray-energies of sum_r (c_r / R_r)^2 with
            # c the raw (unweighted) contribution d pE of the fuel regions
            ok = np.isfinite(tl['m0']) & np.isfinite(tl['m1'])
            if qsel is not None:
                ok &= qsel
            reg = tl['region'][ok]
            dd = tl['fce'][ok] - tl['ck'][ok] * tl['pf'][ok] * self.hphi[self.rows[reg], np.clip(
                np.searchsorted(self.fine, tl['E'][ok], side='right') - 1, 0, self.fine.size - 2)] * \
                (a[0] * tl['m0'][ok] + a[1] * tl['m1'][ok])
            Pm = self.lr.mg_flux()
            Rref = np.maximum((self.sig * (a[0] * Pm[0] + a[1] * Pm[1])).sum(1), 1e-300)
            fu = np.isin(reg, self.regions)
            c = dd[fu] * tl['pE'][ok][fu] / Rref[reg[fu]]
            Eu, inv = np.unique(tl['E'][ok][fu], return_inverse=True)
            c2 = np.bincount(inv, weights=c ** 2, minlength=Eu.size)
            rs_ = getattr(self, 'resp', None)
            if rs_ is not None and os.environ.get('RMC_RESP_PROP') == '1':
                # response-aware importance (depletion rates): the same relative
                # contributions for every micro response, d sigma_x / nuSigma_f
                # over the response's low part, averaged over the responses and
                # given half the weight (any lagged proposal is exact)
                vals, nsf = rs_.rmc.response_eval(rs_.info['mat_index'], Eu)
                ratio = np.where(nsf[:, None] > 0, vals / np.where(nsf[:, None] > 0, nsf[:, None], 1.0), 0.0)
                Lx = np.maximum(rs_.low_all(a), 1e-300)                     # [R, NX]
                regf = reg[fu]
                cx = (dd[fu] * tl['pE'][ok][fu])[:, None] * ratio[inv] / Lx[regf]
                # each response normalized to unit total importance before the
                # mean (RMC_RESP_PROP_NORM=0: the plain mean, which the response
                # with the smallest rate dominates)
                cx2 = cx ** 2
                if os.environ.get('RMC_RESP_PROP_NORM', '1') == '1':
                    cx2 = cx2 / np.maximum(cx2.sum(0, keepdims=True), 1e-300)
                c2x = np.bincount(inv, weights=cx2.mean(1), minlength=Eu.size)
                n1, n2 = c2.sum(), c2x.sum()
                if n1 > 0 and n2 > 0:
                    c2 = 0.5 * c2 / n1 + 0.5 * c2x / n2
            ee = lr.e_edges
            jb = np.clip(np.searchsorted(ee, Eu, side='right') - 1, 0, ee.size - 2)
            if not hasattr(self, '_dimp_s2'):
                self._dimp_s2 = np.zeros(ee.size - 1)
                self._dimp_n = np.zeros(ee.size - 1)
            self._dimp_s2 += np.bincount(jb, weights=c2, minlength=ee.size - 1)
            self._dimp_n += np.bincount(jb, minlength=ee.size - 1)
            seen = self._dimp_n > 0
            dE = np.diff(ee)
            rms = np.sqrt(self._dimp_s2 / np.maximum(self._dimp_n, 1)) * dE
            p0 = getattr(lr, 'p_E0', np.ones(ee.size - 1))
            scale = rms[seen].sum() / max(p0[seen].sum(), 1e-300)
            lr.d_prop = np.where(seen, rms, scale * p0)
        dband = self._dband.copy()
        Dalt = {}
        if tl is not None and len(tl.get('E', [])) and 'fr' in tl:
            # diagnostics: the rays' CE fission less the isotropic control's
            # (fr) and less the band lane's (fb), per region
            ok_ = np.isfinite(tl['fce'])
            sc_ = stride * k_mg / k_n
            for key_ in ('fr', 'fb'):
                Dalt[key_] = np.bincount(tl['region'][ok_], weights=(tl['fce'] - tl[key_])[ok_], minlength=R) * sc_
            Dalt['fce'] = np.bincount(tl['region'][ok_], weights=tl['fce'][ok_], minlength=R) * sc_
        Db = None
        if self.band_rays > 0:
            # band sweeps of both tags at unit amplitude (accumulated)
            sd_ = 7_000_003 + 101 * (self.gen + 1)
            Ps, _ = self.rmc.band_sweep(self.band_rays, dead=40.0, active=200.0, seed=sd_, tags=1)
            Ms = self.rmc.band_sweep_mg()
            Pf, _ = self.rmc.band_sweep(self.band_rays, dead=40.0, active=200.0, seed=sd_ + 7, tags=2)
            Mf = self.rmc.band_sweep_mg()
            P2 = np.stack([Ps, Pf])
            self.Phi_b = P2 if self.Phi_b is None else self.Phi_b + P2
            self.n_b += 1
            if Ms is not None and Mf is not None:
                # paired difference on the same rays: band-model minus MG-model
                # first-flight nu-fission per region and tag (unit amplitude)
                dl = np.stack([(self.nfl * Ps).sum(1) - (self.sig * Ms).sum(1),
                               (self.nfl * Pf).sum(1) - (self.sig * Mf).sum(1)])
                self.dlt = getattr(self, 'dlt', []) + [dl]
            if tl is not None and len(tl.get('E', [])):
                ok_ = np.isfinite(tl['fce']) & np.isfinite(tl['fb'])
                sc_ = stride * k_mg / k_n
                Db = np.bincount(tl['region'][ok_], weights=(tl['fce'] - tl['fb'])[ok_], minlength=R) * sc_
                Fb = np.bincount(tl['region'][ok_], weights=tl['fb'][ok_], minlength=R) * sc_
            else:
                Db, Fb = np.zeros(R), np.zeros(R)
        Dnr = []
        if self.nr and tl is not None and len(tl.get('E', [])):
            ok = np.isfinite(tl['m0']) & np.isfinite(tl['m1'])
            reg = tl['region'][ok]
            E_ = tl['E'][ok]
            jf = np.clip(np.searchsorted(self.fine, E_, side='right') - 1, 0, self.fine.size - 2)
            h0 = self.hphi[self.rows[reg], jf]
            mat = self.lr.region_mat[reg]
            for t_ in self.nr:
                fac = np.ones(len(E_))
                for mi in t_['grid']:
                    sel = mat == mi
                    if np.any(sel):
                        fac[sel] = np.interp(E_[sel], t_['grid'][mi], t_['sval'][mi]) / t_['smean'][mi][jf[sel]]
                d = tl['fce'][ok] - tl['ck'][ok] * tl['pf'][ok] * h0 * fac * (a[0] * tl['m0'][ok] + a[1] * tl['m1'][ok])
                Dnr.append(np.bincount(reg, weights=d, minlength=R) * stride * k_mg / k_n)
        D2 = diff(*self.alt[:3]) if self.alt is not None else None
        if self.gen > self.reset:
            rs_ = getattr(self, 'resp', None)
            if rs_ is not None:
                ex_ = getattr(self, 'extra', None) or {}
                crx = None
                for c_ in (getattr(self, 'cone', None), getattr(self, 'p1', None)):
                    # the cone part and the field's first-moment part, per unit a_s (as R in summary)
                    if c_ is not None and c_.get('n', 0) > 0 and 'Rx' in c_:
                        v_ = np.asarray(c_['Rx'], float) / c_['n']
                        crx = v_ if crx is None else crx + v_
                rs_.step(a, f, tl, qsel, stride, k_mg, k_n, ex_.get('rx'), crx)
            self._K_hist = getattr(self, '_K_hist', []) + [getattr(self, 'K_cur', 1)]
            self.a.append(np.asarray(a, float))
            self.D.append(D[self.regions])
            if Dl is not None:
                self.Dl = getattr(self, 'Dl', []) + [Dl[self.regions]]
            self.Dband = getattr(self, 'Dband', []) + [dband]
            for i_, d_ in enumerate(Dnr):
                self.Dnr[i_].append(d_[self.regions])
            if Db is not None:
                self.Db.append(Db[self.regions])
                self.Fb.append(Fb[self.regions])
            if Dalt:
                if not hasattr(self, 'Dalt'):
                    self.Dalt = {key_: [] for key_ in Dalt}
                for key_, v_ in Dalt.items():
                    self.Dalt[key_].append(v_[self.regions])
            if D2 is not None:
                self.D2.append(D2[self.regions])
            self.B.append(np.asarray(B, float)[self.regions])
            bp_ = getattr(self, 'bank_pin', None)
            if bp_ is not None:
                # the row (row.py): the bank part of every pin's rate
                self.Bpin = getattr(self, 'Bpin', []) + [np.asarray(bp_, float)[:, self.regions]]
            self.f.append(float(f))
            ml = getattr(self.lr, '_mg_last', None)
            if ml is not None:
                # this generation's own MG flux (its rays only): the low part
                # with it shows the run-level noise of the accumulated Phi
                Ln_ = np.where(ml[1] > 0, ml[1], np.inf)
                Phi_n = 4.0 * np.pi * self.lr.V[None, :, None] * ml[0] / Ln_[None, :, None]
                L_own = (self.sig * (a[0] * Phi_n[0] + a[1] * Phi_n[1])).sum(1)[self.regions]
                self.L_own = getattr(self, 'L_own', []) + [L_own]
            qlast = getattr(self.lr, '_ql_last', None)
            if qlast is not None and getattr(self, 'ql', None) is not None:
                # this generation's own QOI-lane flux (its rays only): the lane low
                # part with it, whose run mean is the accumulated low part's noise
                Lq_ = np.where(qlast[1] > 0, qlast[1], np.inf)
                Phq = 4.0 * np.pi * self.lr.V[None, :, None] * qlast[0] / Lq_[None, :, None]
                self.Ll_own = getattr(self, 'Ll_own', []) + [(self.ql['S'] * (a[0] * Phq[0] + a[1] * Phq[1])).sum(1)[self.regions]]
            ex = getattr(self, 'extra', None)
            if ex:
                if not hasattr(self, 'Bx'):
                    self.Bx = {}
                for key, v in ex.items():
                    if key == 'rx':
                        continue
                    self.Bx.setdefault(key, []).append(np.asarray(v, float)[self.regions])

    def _row_summary(self, F):
        """The row (row.py): every pin's bank part per generation. The JSON
        holds the whole-fuel series [gen, pin]; the per-region series go to
        the sidecar row_npz (float32) when it is set."""
        Bp = np.array(self.Bpin) / F[:, None, None]              # [gen, pin, region]
        out = dict(B_pin_whole_gen=Bp.sum(2).tolist(), n_pin=int(Bp.shape[1]))
        path = getattr(self, 'row_npz', None)
        if path and getattr(self, 'final', False):      # not at the per-generation snapshots
            np.savez(path, B_pin=Bp.astype(np.float32), F=F, regions=np.asarray(self.regions))
            out['row_npz'] = str(path)
        return out

    def low_band(self, a):
        """L_b per fuel region at amplitudes a: lane constants times the
        accumulated band sweeps (region-integrated, unit amplitude)."""
        P = self.Phi_b / max(self.n_b, 1)
        return (self.nfl * (a[0] * P[0] + a[1] * P[1])).sum(1)[self.regions]

    def _band_summary(self, A, Bn, F):
        Db, Fb = np.array(self.Db), np.array(self.Fb)
        Lb = np.array([self.low_band(a) for a in A])
        extra = {}
        if getattr(self, 'dlt', None):
            # paired version: L_b = L (accumulated MG) + mean paired difference
            dl = np.array(self.dlt)                      # [n, 2, R]
            dm = dl.mean(0)
            Lp = np.array([self.low(a) + (a[0] * dm[0] + a[1] * dm[1])[self.regions] for a in A])
            Rp = (Lp + Db + Bn).sum(0) / F.sum()
            pos_ = Rp > 0
            # statistical error of the paired correction (common to all generations)
            dsd = np.sqrt(dl[:, 0].var(0, ddof=1) + dl[:, 1].var(0, ddof=1)) / np.sqrt(len(dl))
            extra = dict(Rp=Rp.tolist(), Lp_gen=(Lp / F[:, None]).tolist(),
                         paired_noise_rms=float(np.sqrt(np.mean((dsd[self.regions][pos_] / (Rp[pos_] * F.mean())) ** 2))),
                         paired_shift_rms=float(np.sqrt(np.mean((dm.sum(0)[self.regions][pos_] / (Rp[pos_] * F.mean())) ** 2))))
        R = (Lb + Db + Bn).sum(0) / F.sum()
        nb = 10 if len(F) >= 50 else max(2, len(F) // 5)
        def bm(v):
            m = v[: (len(v) // nb) * nb].reshape(nb, -1, v.shape[1]).mean(axis=1)
            return m.std(axis=0, ddof=1) / np.sqrt(nb)
        pos = R > 0
        rel = lambda s_: float(np.sqrt(np.mean((s_[pos] / R[pos]) ** 2)))
        # in-situ gate: the rays' band-lane fission against the swept L_b
        gate = (Fb.mean(0) - Lb.mean(0)) / np.maximum(Lb.mean(0), 1e-300)
        gate_sd = Fb.std(0, ddof=1) / np.sqrt(len(Fb)) / np.maximum(Lb.mean(0), 1e-300)
        return dict(Rb=R.tolist(), rel_rms_b=rel(bm((Lb + Db + Bn) / F[:, None])),
                    rel_diff_rms_b=rel(bm(Db / F[:, None])), Db_gen=(Db / F[:, None]).tolist(),
                    Lb_gen=(Lb / F[:, None]).tolist(), band_gate=float(np.sum(gate[pos] / gate_sd[pos] ** 2) / np.sum(1 / gate_sd[pos] ** 2)),
                    band_gate_sd=float(1 / np.sqrt(np.sum(1 / gate_sd[pos] ** 2))), band_sweeps=self.n_b, **extra)

    def _lane_summary(self, A, F):
        Dl = np.array(self.Dl)
        for c_ in (getattr(self, 'cone', None), getattr(self, 'p1', None)):
            if c_ is not None and c_['n'] > 0:
                Dl = Dl + A[-len(Dl):, :1] * (c_['R'] / c_['n'])[self.regions][None, :]
        Ll = np.array([self.low_lane(a) for a in A[-len(Dl):]])
        out = dict(Dl_gen=(Dl / F[-len(Dl):, None]).tolist(), Ll_gen=(Ll / F[-len(Dl):, None]).tolist())
        if getattr(self.lr, 'ql_frozen', None) is not None:
            # program S1: the same run's lane low part with its own accumulated
            # lane flux, for the paired comparison (the lane part is a tally
            # only, so the two estimators share every particle)
            fz, self.lr.ql_frozen = self.lr.ql_frozen, None
            try:
                La = np.array([self.low_lane(a) for a in A[-len(Dl):]])
            finally:
                self.lr.ql_frozen = fz
            out['Ll_acc_gen'] = (La / F[-len(Dl):, None]).tolist()
            out['ql_frozen'] = True
        if getattr(self.lr, 'ql_log_I', None):
            # raw lane ingredients of every generation, inactive included
            # (rmc.predictive.operation-log lane contract): S-contracted lane
            # integrals [g, tag, QOI region] and track lengths [g, QOI region];
            # the production flux is 4 pi V sum(I) / sum(len)
            out['lane_I_gen'] = np.array(self.lr.ql_log_I).tolist()
            out['lane_length_gen'] = np.array(self.lr.ql_log_len).tolist()
            out['lane_V'] = np.asarray(self.lr.V, float)[self.lr.ql_reg].tolist()
            if getattr(self.lr, 'gcl_log_I', None):
                out['gcl_I_gen'] = np.array(self.lr.gcl_log_I, float).tolist()
            if getattr(self.lr, 'gcl_mg_log', None):
                out['gcl_mg_I_gen'] = np.array(self.lr.gcl_mg_log, float).tolist()
            if getattr(self.lr, 'resp_rx_log', None):
                out['resp_rx_I_gen'] = np.array(self.lr.resp_rx_log, float).tolist()
        if getattr(self, 'Ll_own', None):
            Lo = np.array(self.Ll_own)[-len(Dl):]
            out['Ll_own_gen'] = (Lo / F[-len(Dl):, None]).tolist()
        return out

    def low_lane(self, a):
        """L with the QOI's RESOLVE lanes: S [R, NL] (int Sigma U_l / E dE) times the rays'
        accumulated lane flux (patch 0099)."""
        Phi = self.lr.ql_flux()
        return (self.ql['S'] * (a[0] * Phi[0] + a[1] * Phi[1])).sum(1)[self.regions]

    def low(self, a, sig=None):
        Phi = self.lr.mg_flux()          # [2, R, G] region-integrated, unit amplitude
        L = ((self.sig if sig is None else sig) * (a[0] * Phi[0] + a[1] * Phi[1])).sum(1)
        return L[self.regions]

    def summary(self):
        if not self.f:
            return None
        A = np.array(self.a)
        Dn, Bn, F = np.array(self.D), np.array(self.B), np.array(self.f)
        for c_ in (getattr(self, 'cone', None), getattr(self, 'p1', None)):
            if c_ is not None and c_['n'] > 0:
                # the correction's first flight (cone part and the field's
                # first-moment part: constants per unit a_s, estimated
                # independently of the iteration over the whole run)
                Dn = Dn + A[:, :1] * (c_['R'] / c_['n'])[self.regions][None, :]
        Ln = np.array([self.low(a) for a in A])          # final accumulated low-order flux
        y = (Ln + Dn + Bn) / F[:, None]
        R = (Ln + Dn + Bn).sum(0) / F.sum()
        nb = 10 if len(F) >= 50 else max(2, len(F) // 5)
        def bm(v):
            m = v[: (len(v) // nb) * nb].reshape(nb, -1, v.shape[1]).mean(axis=1)
            return m.std(axis=0, ddof=1) / np.sqrt(nb)
        sd = bm(y)
        sd_bank = bm(Bn / F[:, None])
        sd_diff = bm(Dn / F[:, None])
        pos = R > 0
        rel = lambda s: float(np.sqrt(np.mean((s[pos] / R[pos]) ** 2)))
        rs_ = getattr(self, 'resp', None)
        return dict(resp=rs_.summary() if rs_ is not None else None,
                    R=R.tolist(), sd=sd.tolist(), rel_rms=rel(sd), rel_bank_rms=rel(sd_bank), rel_diff_rms=rel(sd_diff),
                    low_share=float((Ln.sum(0) / (Ln + Dn + Bn).sum(0)).mean()),
                    diff_share=float((Dn.sum(0) / (Ln + Dn + Bn).sum(0)).mean()), n_active=len(F),
                    B_gen=(Bn / F[:, None]).tolist(), D_gen=(Dn / F[:, None]).tolist(),
                    **(self._row_summary(F) if getattr(self, 'Bpin', None) else {}),
                    capture=RayQoi.capture,
                    K_hist=list(getattr(self, '_K_hist', [])), alloc=getattr(self, 'alloc_hist', []),
                    Dband_gen=(np.array(getattr(self, 'Dband', [])) / F[:len(getattr(self, 'Dband', [])), None]).tolist(),
                    **(self._band_summary(A, Bn, F) if self.band_rays > 0 and self.Db else {}),
                    nr_shapes=self.nr_se,
                    Dalt_gen={key_: (np.array(v_) / F[:len(v_), None]).tolist() for key_, v_ in getattr(self, 'Dalt', {}).items()},
                    Dnr_gen=[(np.array(v) / F[:len(v), None]).tolist() for v in self.Dnr],
                    Lnr_gen=[(np.array([self.low(a_, t_['sig']) for a_ in A]) / F[:, None]).tolist() for t_ in self.nr],
                    L_gen=(Ln / F[:, None]).tolist(), F_gen=F.tolist(),
                    **(self._lane_summary(A, F) if getattr(self, 'Dl', None) else {}),
                    Dloc_gen=(np.array(getattr(self, 'Dloc', [])) / F[:len(getattr(self, 'Dloc', [])), None]).tolist(),
                    L_own_gen=(np.array(getattr(self, 'L_own', [])) / F[:len(getattr(self, 'L_own', [])), None]).tolist(),
                    Bx_gen={key: (np.array(v) / F[:, None]).tolist() for key, v in getattr(self, 'Bx', {}).items()},
                    **(dict(D2_gen=(np.array(self.D2) / F[:, None]).tolist(),
                            L2_gen=(np.array([self.low(a_, self.alt[3]) for a_ in A]) / F[:, None]).tolist())
                       if self.D2 else {}))
