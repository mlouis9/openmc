"""The residual Monte Carlo iteration (Stage 6), with a frozen field shape.

Each generation (docs/source/methods/rmc.rst, methods_rmc_iteration):

1. Amplitudes b of the field candidate F = b Q^MG are chosen from earlier
   generations only.
2. The candidate bank is the residual of the field (records weighted with
   the current a, b, k) plus the children of the current bank's forward
   flights.
3. f = k (b_f <1, Q^MG_f> + <1, candidate_f>), k_next = k g with
   g = f**damping (g = f by default).
4. Tag s is scaled by 1/g and tag f by k / (k_next g); the field amplitudes
   become a_next = (b_s / g, b_f k / (k_next g)).
5. The bank is compressed to at most N_B sites by unbiased resampling.

The iteration only sees a backend, with the operations below, so the same
code runs on the deterministic toy (ToyBackend, gate G6.1) and on OpenMC
(OpenMCBackend):

- field_mass(t): <1, Q^MG_t> of the frozen field at unit amplitude;
- residual(t, n, a, b, k, seed): a bank of the field's residual of tag t;
- propagate(bank, n, k, seed): the children of a bank's forward flights;
- empty(), concat(x, y), tag_sum(bank, t), abs_weight(bank), size(bank),
  scale(bank, s_s, s_f), resample(bank, n, seed).
"""
from dataclasses import dataclass, field
import math
import os
import time
import zlib

import crn
import numpy as np


_CLOG = {}


def _cell_log_append(path, row):
    """Accumulate the generation's cell sums and rewrite the log (patch 0106)."""
    for k_, v_ in row.items():
        _CLOG.setdefault(k_, []).append(np.asarray(v_, float))
    np.savez(path, **{k_: np.stack(v_) for k_, v_ in _CLOG.items()})


class EstimatorFailure(RuntimeError):
    """The estimated fission production f was not positive. It is never
    clipped: the run stops so that the cause can be diagnosed."""


# ---------------------------------------------------------------------------
# Amplitude rules: chosen before the generation's samples
# ---------------------------------------------------------------------------

class FixedAmplitudes:
    """b = (b_s, b_f), the default (1, 1) of Scheme C."""

    def __init__(self, b=(1.0, 1.0)):
        self.b = tuple(b)

    def __call__(self, state, backend):
        return self.b


class KRatioAmplitudes:
    """b = (1, k_field / k_n): Scheme C with the fission tag's mass matched.
    The field's fission emission has mass 1/k_field per unit production and
    the CE source's has 1/k_n, so b_f = k_field / k_n removes the systematic
    net fission weight of the bank. Fixed before the generation's samples
    (k_n is the previous generation's estimate)."""

    def __init__(self, k_field):
        self.k_field = float(k_field)

    def __call__(self, state, backend):
        return (1.0, self.k_field / state.k)


class MatchedAmplitudes:
    """b = A a / k-scaling: the field's tag masses are matched to what its
    current first-flight flux emits, so the residual carries no part
    proportional to a - b. With X_u (CE nu-fission production) and L_u (net
    loss) of the first-flight flux of field part u, and M_t the tag masses,
    the field's scattering emission from part u has mass M_u - L_u (no
    leakage) and its fission emission X_u / k, hence
        b_s = sum_u a_u (M_u - L_u) / M_s,   b_f = sum_u a_u X_u / (k M_f).
    X and L are the backend's running means over earlier generations, fixed
    before the generation's samples. The 2x2 map a -> b has a Perron root
    near one (fixed by the normalization) and a second root near x - y (the
    s-from-s and f-from-s fractions), so the split between tags is anchored.
    Falls back to kratio until the running means exist."""

    def __init__(self, k_field):
        self.k_field = float(k_field)
        self.last = None

    def __call__(self, state, backend):
        XL = backend.tag_transfer() if hasattr(backend, 'tag_transfer') else None
        if XL is None:
            return (1.0, self.k_field / state.k)
        X, L = XL
        M = (backend.field_mass('s'), backend.field_mass('f'))
        a = state.a
        b_s = (a[0] * (M[0] - L[0]) + a[1] * (M[1] - L[1])) / M[0]
        b_f = (a[0] * X[0] + a[1] * X[1]) / (state.k * M[1])
        self.last = (b_s, b_f)
        return (b_s, b_f)


class BlendedAmplitudes:
    """b = b_kratio + gamma (b_matched - b_kratio). The matched rule makes b
    follow a, so the field amplitude performs a random walk whose only
    restoring force is the bank's share of the production, and the split
    between field and bank drifts over many generations. The kratio rule
    (b fixed before the generation, independent of a) has no memory but
    puts the normalization noise back as a field-shaped term (a - b) Q^F.
    The blend is an AR(1) in a with coefficient about gamma, so gamma
    trades the persistence of the split against that term. b is fixed
    before the generation's samples for every gamma, so the iteration is
    exact for any gamma in [0, 1]."""

    def __init__(self, k_field, gamma):
        self.m = MatchedAmplitudes(k_field)
        self.k_field = float(k_field)
        self.gamma = float(gamma)

    def __call__(self, state, backend):
        bk = (1.0, self.k_field / state.k)
        bm = self.m(state, backend)
        return tuple(x + self.gamma * (y - x) for x, y in zip(bk, bm))


class BankFeedbackAmplitudes:
    """b = b_kratio + gamma <1, dQ_t> / <1, Q^MG_t>: the fixed rule plus a
    share gamma of the bank's signed tag sum, so that a persistent net weight
    of the bank in tag t is moved into the field's amplitude and returned to
    the residual as field-shaped weight of the opposite sign, which the
    cancellation can meet. The bank's sums are known before the generation's
    samples, so the iteration is exact for any gamma; the rule has no memory
    in a (unlike the matched rule), so it adds no random walk."""

    def __init__(self, k_field, gamma, gamma_f=None):
        self.k_field = float(k_field)
        self.gamma = float(gamma)
        # per-tag shares (patch 0105): the fission tag's field mass is small, so the same share
        # there moves a large field-shaped weight and destabilizes the bank
        self.gammas = (self.gamma, self.gamma if gamma_f is None else float(gamma_f))

    def __call__(self, state, backend):
        bk = (1.0, self.k_field / state.k)
        if state.bank is None or len(state.bank.get('w', ())) == 0:
            return bk
        return tuple(x + g_ * backend.tag_sum(state.bank, t) / backend.field_mass(t)
                     for x, t, g_ in zip(bk, 'sf', self.gammas))


class FollowAmplitudes:
    """b = a: the field emits what its normalized flux produces, so its
    residual a K phi^MG - a Q^MG carries no part proportional to a - b. With
    fixed b, a fluctuation of f moves a away from b and adds (a - b) times
    the field's production, which for scattering is many times f, to the
    residual of the next generation."""

    def __call__(self, state, backend):
        return tuple(state.a)


class MassMatching:
    """Per-tag mass matching: the field carries each tag's current mass,
    b_t = a_t + <1, dQ_t> / <1, Q^MG_t>, from the bank's exact signed tag
    sums, approached from the previous b by the damping factor."""

    def __init__(self, damping=1.0):
        self.damping = damping

    def __call__(self, state, backend):
        out = []
        for i, t in enumerate('sf'):
            target = state.a[i] + backend.tag_sum(state.bank, t) / backend.field_mass(t)
            out.append(state.b[i] + self.damping * (target - state.b[i]))
        return tuple(out)


# ---------------------------------------------------------------------------
# The iteration
# ---------------------------------------------------------------------------

@dataclass
class Config:
    N: dict = field(default_factory=lambda: {'s': 1000, 'f': 1000})
    N_delta: int = 1000          # flights per generation
    N_B: int = 10_000            # bank size after resampling
    amplitudes: object = field(default_factory=FixedAmplitudes)
    seed: int = 1
    # Normalization damping lam in (0, 1]: the bank and field are normalized
    # by g = f**lam instead of f, and k_{n+1} = k_n g. lam = 1 is the plain
    # iteration; smaller lam lets a noisy f move the normalization less, at
    # the price of a slower approach of the fundamental mode. The generation
    # estimate k_n f / P_n (P_n the production of the incoming state) is
    # recorded as k_next either way.
    damping: float = 1.0
    # History macrostep m (cf-0111): the population is normalized, the
    # eigenvalue is updated and the amplitudes follow only at generations n
    # with (n + 1) % m == 0. Inside a block the step is the unnormalized
    # transport (g = 1, k held), so the field amplitude stays at b and the
    # residual carries no (a - b) B Q^F term; the block's production noise
    # enters the normalization once, at its boundary. Every choice is made
    # before the generation's samples (exact for any m); m = 1 is the plain
    # iteration.
    macrostep: int = 1
    # Estimate the field's fission production directly (backend
    # field_production) instead of through the sampled fission residual's mass
    field_production: bool = False
    # Eigenvalue update. 'production': k_{n+1} = k_n g, the ratio of
    # successive fission productions. 'balance': each generation estimates
    # the production P_n and the net loss L_n (absorption less the gain of
    # multiplying scatterings) of its own flux; both tags are normalized by
    # the production alone, and k_{n+1} = sum P / sum L over the last
    # balance_window generations (all of them if 0). The balance estimate
    # has no memory of earlier eigenvalues: a generation's noise enters the
    # sums once instead of being carried by k for a neutron lifetime. Needs
    # backend.field_loss and backend.bank_balance.
    k_update: str = 'production'
    k_fixed: float = 0.0            # k_update 'fixed' (patch 0104): the eigenvalue held at this value
    balance_window: int = 0
    # Generation at which the balance sums restart (negative: never). Set it
    # to a generation after the start-up transient, so that the cumulative
    # sums do not carry it for the rest of the run.
    balance_reset: int = -1
    # Count the bank's fission production with the flights' collision
    # estimator (backend.bank_balance) instead of the fission children's
    # weights
    collision_production: bool = False


@dataclass
class State:
    k: float
    a: tuple
    b: tuple
    bank: object
    n: int = 0
    P: float = 1.0      # production of this state relative to unit (damping)
    balance: list = field(default_factory=list)   # (P_n, L_n) of past generations


def seed_of(base, n, label):
    """A seed per generation and purpose, independent of the others."""
    return (base * 1_000_003 + n * 7919 + zlib.crc32(label.encode())) % (2**63)


def initial_state(backend, k):
    """The converged MG field at unit amplitudes, an empty bank."""
    return State(k=k, a=(1.0, 1.0), b=(1.0, 1.0), bank=backend.empty())


def generation(state, backend, cfg):
    t0 = time.perf_counter()
    n, k = state.n, state.k
    b = cfg.amplitudes(state, backend)

    # Residual of the field, then the bank's children
    cand = backend.empty()
    if getattr(backend, 'lr', None) is not None and getattr(backend.lr, 'bank_prop', 0.0):
        # the incoming bank, for an add-back proposal along the bank (patch 0098)
        backend.lr.bank_cells_src = state.bank
    for t in 'sf':
        r = backend.residual(t, cfg.N[t], state.a, b, k, seed_of(cfg.seed, n, 'res_' + t))
        cand = backend.concat(cand, r)
    residual_f = backend.tag_sum(cand, 'f')
    w_inj0 = backend.abs_weight(cand) if hasattr(backend, 'abs_weight') else float('nan')
    null_diag = None
    if getattr(backend, 'null_eta', 0.0):
        # the variance-law probe (stage8 --null-inject): a zero-mean addition of the injection's shape
        cand, null_diag = backend.null_inject(cand, seed_of(cfg.seed, n, 'null'))
    # round 25 (balance.py): the injection's coarse nets at their expectation, or scaled (oracle)
    lab_ = os.environ.get('RMC_LAB')                    # "module": gates/<module>.py's run(backend, state, cfg), then exit
    if lab_:
        import importlib
        import sys as sys_
        sys_.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'gates'))
        importlib.import_module(lab_).run(backend, state, cfg)
        raise SystemExit(0)
    vl_ = os.environ.get('RMC_VALUE_LAB')               # gates/value_lab.py: the injected particles' values
    if vl_ and str(n) in vl_.split(',')[0].split(':'):
        import sys as sys_
        sys_.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'gates'))
        import value_lab
        g_, m_, M_, o_ = vl_.split(',')
        value_lab.record(backend.rmc, cand, k, int(m_), int(M_), seed_of(cfg.seed, n, 'value_lab') % (2 ** 31),
                         o_.replace('.npz', f'_{n}.npz'), backend.fuel_index)
        value_lab.record_flights(backend.rmc, state.bank, k, 40, seed_of(cfg.seed, n, 'value_fl') % (2 ** 31),
                                 o_.replace('.npz', f'_{n}.fl.npz'), backend.fuel_index)
    bal = getattr(backend, 'balance', None)
    bal_i = bal_c = None
    row_diag = None
    if hasattr(backend, 'row_assign'):
        # the row (row.py): every injected particle to a uniformly drawn pin
        cand, row_diag = backend.row_assign(cand, seed_of(cfg.seed, n, 'row'))
    if bal is not None:
        cand, bal_i = bal.injection(cand, state.a, k)
        ck_ = os.environ.get('RMC_BAL_CHECK')          # "generation,flights": gate of the children's expectation
        if ck_ and int(ck_.split(',')[0]) == n:
            bal.check(state.bank, k, int(ck_.split(',')[1]), seed_of(cfg.seed, n, 'bal_check'))
    if crn.keyed() and 'w' in cand:
        cand['key'] = crn.injection_keys(n, len(cand['w']))
    # response atlas (patch 0101): the injected population and the bank of chosen generations
    dmp_ = os.environ.get('RMC_INJ_DUMP')
    if dmp_ and str(n) in os.environ.get('RMC_INJ_DUMP_GENS', '').split(','):
        sv_ = {('inj_' + k_): np.asarray(v_) for k_, v_ in cand.items()
               if k_ in ('r', 'u', 'E', 'w', 'tag', 'org', 'age')}
        sv_.update({('bank_' + k_): np.asarray(v_) for k_, v_ in state.bank.items()
                    if k_ in ('r', 'u', 'E', 'w', 'tag', 'org', 'age')})
        np.savez(f'{dmp_}_{n:03d}.npz', k=float(k), **sv_)
    # cell log (patch 0106): signed and absolute weight per coarse cell at each fixed point
    clog = os.environ.get('RMC_CELL_LOG')
    CL = None
    if clog:
        import cells
        CL = dict(n=n, k=k, a=np.asarray(state.a, float), inj=cells.sums(cand), bank=cells.sums(state.bank))
    # atlas booking (patch 0102, atlas_book.py): identities and importance sums; no particle changes
    abk = getattr(backend, 'atlas_book', None)
    bank_in = state.bank
    if abk is not None:
        cand, bank_in = abk.begin(n, cand, state.bank)
    p1f = getattr(backend, 'p1_score', None)
    p1_inj = p1f(cand) if p1f is not None else None      # gate P1: sum_s w_s u_j(s) over the injection
    imp = getattr(backend, 'imp_score', None)
    H = {}
    if imp is not None:
        H['inj'] = imp(cand)
        H['bank'] = imp(state.bank)
    # second-moment accounting (sm_importance.py): the population's shape
    # importance sum at fixed points of the generation; diagnostic only
    smf = getattr(backend, 'sm_score', None)
    SM = {}
    if smf is not None:
        SM['inj'] = smf(cand, split='org')
        SM['bank'] = smf(state.bank, split='age')
    # variational estimator (patch 0097): u-weighted population sums at the same points
    vrf = getattr(backend, 'vr_score', None)
    VR = {}
    if vrf is not None:
        VR['inj'] = vrf(cand, split='org')
        VR['bank'] = vrf(state.bank)
    t1 = time.perf_counter()
    backend._gen_n = n
    bbk = getattr(backend, 'bank_book', None)
    if bbk is not None:
        bbk.before_flights(n)
    children = backend.propagate(bank_in, cfg.N_delta, k, seed_of(cfg.seed, n, 'flight'))
    if bbk is not None:
        bbk.after_flights(n)
    if bal is not None:
        children, bal_c = bal.children(children)
    if CL is not None:
        CL['children'] = cells.sums(children)
    if abk is not None:
        children = abk.flights(n, children)
    children_f = backend.tag_sum(children, 'f')
    if imp is not None:
        H['children'] = imp(children)
        H['exp'] = getattr(backend, '_imp_exp', None)
    if vrf is not None:
        VR['children'] = vrf(children, split='tag')
        VR['pass'] = getattr(backend, '_vr_last', None)
        if hasattr(backend, 'bank_balance'):
            bb_ = backend.bank_balance()
            VR['P_B'] = None if bb_ is None else float(bb_[0])
    if smf is not None:
        SM['children'] = smf(children, split='tag')
        SM['flight_tally'] = backend.sm_tally() if hasattr(backend, 'sm_tally') else None
        if hasattr(backend, 'sm_children_exp'):
            SM['children_exp'] = backend.sm_children_exp()
    if 'key' in cand and 'key' not in children:
        children = dict(children)
        children['key'] = np.zeros(len(children['w']), np.uint64)
    cand = backend.concat(cand, children)
    t2 = time.perf_counter()

    # Sign cancellation (Stage 8), if the backend has one: it acts on the
    # unnormalized candidate, before f is formed from its tag sums
    cancel_info = None
    if hasattr(backend, 'cancel'):
        cand, cancel_info = backend.cancel(cand, b, seed_of(cfg.seed, n, 'cancel'))
    if CL is not None:
        CL['cancelled'] = cells.sums(cand)
    if abk is not None:
        abk.point(n, 'cancelled', cand)
    if imp is not None:
        H['cancelled'] = imp(cand)
    if vrf is not None:
        VR['cancelled'] = vrf(cand)
    if smf is not None:
        SM['cancelled'] = smf(cand)
    t3 = time.perf_counter()

    # Fission production, eigenvalue, normalization (never clipped). With a
    # field production estimator, the field's part (b_f <Q_f> plus the mass
    # of its fission residual, whose expectation is a . X / k with X the CE
    # nu-fission production of the field's flux per source tag) is estimated
    # directly, and only the bank's fission children are counted from the
    # candidate; both forms have the same expectation.
    field_f = b[1] * backend.field_mass('f')
    bank_bal = backend.bank_balance() if hasattr(backend, 'bank_balance') else None
    if cfg.field_production and hasattr(backend, 'field_production'):
        bank_P = bank_bal[0] if cfg.collision_production else k * children_f
        f = backend.field_production(state.a, seed_of(cfg.seed, n, 'field_production')) \
            + bank_P
        if bal is not None:
            f += bal.production_shift(state.a)
    else:
        f = k * (field_f + backend.tag_sum(cand, 'f'))
    if not f > 0.0:
        raise EstimatorFailure(f'generation {n}: fission production f = {f}')
    boundary = cfg.macrostep <= 1 or (n + 1) % cfg.macrostep == 0
    g = f ** cfg.damping if boundary else 1.0
    balance, loss = state.balance, None
    if cfg.k_update == 'balance':
        loss = backend.field_loss(state.a, seed_of(cfg.seed, n, 'field_loss')) + bank_bal[1]
        if bal is not None:
            loss += bal.loss_shift(state.a)
        if n == cfg.balance_reset:
            balance = []
        balance = (balance + [(f, loss)])[-cfg.balance_window:]
        k_next = sum(x[0] for x in balance) / sum(x[1] for x in balance)
        if not k_next > 0.0:
            raise EstimatorFailure(f'generation {n}: balance eigenvalue {k_next}')
    elif cfg.k_update == 'fixed':
        k_next = cfg.k_fixed
    elif cfg.macrostep > 1:
        # the population has grown by f since the last boundary (where it was
        # normalized to unit scale), i.e. by f**(1/m) per generation
        k_next = k * f ** (1.0 / cfg.macrostep) if boundary else k
    else:
        k_next = k * g
    if not boundary:
        k_next = k            # held inside a macrostep block (the balance sums still accumulate)
    s_s, s_f = 1.0 / g, k / (k_next * g)
    cand = backend.scale(cand, s_s, s_f)
    a_next = (b[0] * s_s, b[1] * s_f)
    if CL is not None:
        CL.update(scaled=cells.sums(cand), f=f, k_next=k_next, b=np.asarray(b, float), s_s=s_s, s_f=s_f,
                  P_B=(bank_bal[0] if bank_bal is not None else np.nan))
    if abk is not None:
        abk.point(n, 'scaled', cand)
    if vrf is not None:
        VR['scaled'] = vrf(cand)
        VR['s_s'], VR['s_f'] = s_s, s_f
        VR['a'] = [float(state.a[0]), float(state.a[1])]
        VR['b'] = [float(b[0]), float(b[1])]
        VR['k'] = float(k)
        VR['f'] = float(f)
        if getattr(backend, 'vr_field_points', 4000) > 0:
            VR['field'] = backend.vr_field(seed_of(cfg.seed, n, 'vr_field'), getattr(backend, 'vr_field_points', 4000))
    if smf is not None:
        SM['scaled'] = smf(cand)
        SM['s_s'], SM['s_f'] = s_s, s_f
    if imp is not None:
        H['scaled'] = imp(cand)
        H['s_s'], H['s_f'] = s_s, s_f
        if bank_bal is not None:
            H['P_B'], H['A_B'] = bank_bal[0], bank_bal[1]

    # Generation estimate: production after one generation over production
    # before it (state.P = 1 without damping)
    diag = dict(n=n, k=k, k_next=k * f / state.P, f=f, loss=loss,
                k_balance=None if loss is None else f / loss, a_s=state.a[0], a_f=state.a[1],
                b_s=b[0], b_f=b[1],
                rho=k * (field_f + residual_f) / f,
                W_abs=backend.abs_weight(cand), sum_s=backend.tag_sum(cand, 's'),
                sum_f=backend.tag_sum(cand, 'f'), size=backend.size(cand),
                time_residual=t1 - t0, time_flights=t2 - t1, time_cancel=t3 - t2,
                cancel=cancel_info)
    if p1_inj is not None:
        diag['p1_inj'] = p1_inj
    # Correction tally of this generation's flux (field part plus the
    # flights of the incoming bank), if the backend has one
    if hasattr(backend, 'tally'):
        diag['tally'] = backend.tally(state.a, f, seed_of(cfg.seed, n, 'tally'))
    if hasattr(backend, 'row_rebalance'):
        cand, rb_ = backend.row_rebalance(cand)
        if row_diag is not None:
            row_diag['rebalance'] = rb_
    import cellrebal
    if cellrebal.on():
        # round 24: the single pin's coarse rebalance of the bank's signed weight to a fixed table
        cand, cr_ = cellrebal.apply(cand, n)
        if cr_ is not None:
            diag['cell_rebalance'] = cr_
    if row_diag is not None:
        diag['row'] = row_diag
    if null_diag is not None:
        diag['null'] = null_diag
    if bal is not None:
        diag['balance'] = dict(inj=bal_i, child=bal_c)
        bal.record(n, bal_i, bal_c)
        cand = bal.order(cand)
    if vl_ and str(n) in vl_.split(',')[0].split(':'):
        np.savez(vl_.split(',')[3].replace('.npz', f'_{n}.pre.npz'), f=f, N_B=cfg.N_B, n_inj=len(cand['w']) - backend.size(children),
                 **{q: np.asarray(cand[q], np.float32 if q != 'tag' else np.int8) for q in ('r', 'E', 'w', 'tag')},
                 **{q: np.asarray(cand[q]) for q in ('org', 'age') if q in cand})
    diag['W_inj'] = w_inj0                  # the injection's absolute weight (before any null addition)
    if crn.keyed() and 'key' in cand:
        cand = crn.resample(cand, cfg.N_B, n)
    else:
        cand = backend.resample(cand, cfg.N_B, seed_of(cfg.seed, n, 'resample'))
    diag['size_resampled'] = backend.size(cand)
    if abk is not None:
        abk.point(n, 'combed', cand)
        abk.end(n, cand)
    if bbk is not None:
        bbk.end_of_generation(n, cand)
    if CL is not None:
        CL['combed'] = cells.sums(cand)
        _cell_log_append(clog, CL)
    if vrf is not None:
        VR['combed'] = vrf(cand)
        diag['vr'] = VR
    if smf is not None:
        SM['combed'] = smf(cand)
        diag['sm'] = SM
    if imp is not None:
        H['combed'] = imp(cand)
        diag['imp'] = H
        if hasattr(backend, 'imp_end'):
            backend.imp_end()
    diag['time'] = time.perf_counter() - t0
    return State(k=k_next, a=a_next, b=b, bank=cand, n=n + 1, P=f / g, balance=balance), diag


def run(backend, cfg, k0, n_generations, state=None, callback=None):
    """n_generations from the initial state (or a given one). Returns the
    final state and the per-generation diagnostics."""
    state = initial_state(backend, k0) if state is None else state
    rows = []
    for _ in range(n_generations):
        if getattr(backend, 'twin', None) is not None:
            import twin as twin_
            state, d = twin_.generation(state, backend, cfg)
        else:
            state, d = generation(state, backend, cfg)
        rows.append(d)
        if callback is not None:
            callback(state, d)
    return state, rows


# ---------------------------------------------------------------------------
# The deterministic toy backend (gate G6.1)
# ---------------------------------------------------------------------------

class ToyBackend:
    """Expected values on the four-region toy (normalization_toy.py): a bank
    is an exact pair of signed vectors (tag s, tag f); the residual and the
    flights apply the CE operators; resampling is the identity, which is its
    expectation."""

    def __init__(self):
        import normalization_toy as toy
        self.toy = toy

    def field_mass(self, t):
        return float((self.toy.us if t == 's' else self.toy.uf).sum())

    def empty(self):
        return {'s': np.zeros(self.toy.R), 'f': np.zeros(self.toy.R)}

    def concat(self, x, y):
        return {t: x[t] + y[t] for t in 'sf'}

    def tag_sum(self, bank, t):
        return float(bank[t].sum())

    def abs_weight(self, bank):
        return float(np.abs(bank['s'] + bank['f']).sum())

    def size(self, bank):
        return self.toy.R

    def scale(self, bank, s_s, s_f):
        return {'s': s_s * bank['s'], 'f': s_f * bank['f']}

    def resample(self, bank, n, seed):
        return bank

    def _produce(self, Qs, Qf, k):
        t = self.toy
        Ss, Ff, _ = t.step(Qs, Qf, k, t.S_ce, t.F_ce, t.G_ce)
        return Ss, Ff

    def residual(self, t, n, a, b, k, seed):
        toy = self.toy
        Ss, Ff = self._produce(a[0] * toy.us, a[1] * toy.uf, k)
        out = self.empty()
        if t == 's':
            out['s'] = Ss - b[0] * toy.us
        else:
            out['f'] = Ff - b[1] * toy.uf
        return out

    def propagate(self, bank, n, k, seed):
        Ss, Ff = self._produce(bank['s'], bank['f'], k)
        # Production and net loss of the bank's flux: what enters a flight
        # either scatters or is lost
        self._balance = (k * Ff.sum(), bank['s'].sum() + bank['f'].sum() - Ss.sum())
        return {'s': Ss, 'f': Ff}

    def bank_balance(self):
        return self._balance

    def field_loss(self, a, seed):
        toy = self.toy
        Qs, Qf = a[0] * toy.us, a[1] * toy.uf
        Ss, _ = self._produce(Qs, Qf, 1.0)
        return float(Qs.sum() + Qf.sum() - Ss.sum())


# ---------------------------------------------------------------------------
# The OpenMC backend
# ---------------------------------------------------------------------------

class OpenMCBackend:
    """Residual records and forward flights in an openmc.lib session with
    the frozen field loaded (with volumes, so that its masses are defined).
    Banks are dicts of numpy arrays (r, u, E, w, tag) between generations;
    flights copy them into a C++ bank."""

    def __init__(self, residual_options=None, c=0.0, lam=0.0):
        import openmc.lib.rmc as rmc
        self.rmc = rmc
        self.opts = dict(residual_options or {})
        self.c, self.lam = c, lam
        self._mass = {t: rmc.field_mass(t) for t in 'sf'}
        if not all(math.isfinite(m) for m in self._mass.values()):
            raise ValueError('Load the field with a volume file: its masses are needed.')

    def field_mass(self, t):
        return self._mass[t]

    @staticmethod
    def empty():
        return dict(r=np.zeros((0, 3)), u=np.zeros((0, 3)), E=np.zeros(0),
                    w=np.zeros(0), tag=np.zeros(0, dtype=np.int32))

    @staticmethod
    def concat(x, y):
        # xrw (1: the weight may depend on the direction, 0: an analog flight
        # child) is filled with 1 where a part does not carry it
        if ('xrw' in x) != ('xrw' in y):
            x, y = dict(x), dict(y)
            for z in (x, y):
                if 'xrw' not in z:
                    z['xrw'] = np.ones(len(z['w']), dtype=np.int8)
        if ('xan' in x) != ('xan' in y):
            # analog-weight flag of flight children (one-collision births),
            # 0 where a part does not carry it
            x, y = dict(x), dict(y)
            for z in (x, y):
                if 'xan' not in z:
                    z['xan'] = np.zeros(len(z['w']), dtype=np.int8)
        if ('xr' in x) != ('xr' in y):
            # grandparent record index (diagnostic dumps), -1 where absent
            x, y = dict(x), dict(y)
            for z in (x, y):
                if 'xr' not in z:
                    z['xr'] = np.full(len(z['w']), -1, dtype=np.int64)
        return {key: np.concatenate([x[key], y[key]]) for key in x}

    @staticmethod
    def tag_sum(bank, t):
        return float(bank['w'][bank['tag'] == {'s': 0, 'f': 1}[t]].sum())

    @staticmethod
    def abs_weight(bank):
        return float(np.abs(bank['w']).sum())

    @staticmethod
    def size(bank):
        return len(bank['w'])

    @staticmethod
    def scale(bank, s_s, s_f):
        out = dict(bank)
        out['w'] = bank['w'] * np.where(bank['tag'] == 1, s_f, s_s)
        return out

    @staticmethod
    def resample(bank, n, seed):
        """Unbiased compression to n sites (systematic selection by |w|,
        each kept site with weight sgn(w) W_abs / n). A bank of at most n
        sites is kept as it is."""
        m = len(bank['w'])
        if m <= n:
            return bank
        a = np.abs(bank['w'])
        W = a.sum()
        if W == 0.0:
            return OpenMCBackend.empty()
        rng = np.random.default_rng(seed)
        points = (rng.random() + np.arange(n)) * (W / n)
        idx = np.searchsorted(np.cumsum(a), points, side='right')
        idx = np.minimum(idx, m - 1)
        out = {key: bank[key][idx] for key in bank}
        out['w'] = np.sign(bank['w'][idx]) * (W / n)
        return out

    def residual(self, t, n, a, b, k, seed):
        rmc = self.rmc
        rec = rmc.residual_sample(t, n, seed=seed, **self.opts)
        w = rmc.residual_weights(rec, n, a, b, k, self.c, self.lam)
        keep = w != 0.0
        return dict(r=rec['r'][keep], u=rec['u'][keep], E=rec['E'][keep],
                    w=w[keep], tag=rec['tag'][keep].astype(np.int32))

    def propagate(self, bank, n, k, seed):
        rmc = self.rmc
        if len(bank['w']) == 0:
            return self.empty()
        b = rmc.Bank(**bank)
        out, _, _ = rmc.propagate(b, n, k, seed=seed)
        arr = out.arrays()
        out.free()
        b.free()
        return arr
