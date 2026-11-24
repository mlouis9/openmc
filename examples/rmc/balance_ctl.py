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
        self.on = self.gate.decide(active, var_s, bank)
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
        v = self.X if kind == 'X' else self.L
        return np.mean(v, axis=0) if v else None

    def sigma_c(self, k):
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
