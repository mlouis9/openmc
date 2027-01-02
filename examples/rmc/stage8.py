"""The RMC iteration with sign cancellation and correction tallies (Stage 8),
and its first end-to-end measurement on the graphite pincell.

    python stage8.py --work rmc_visual_work --variant combined --replicas 3
    python stage8.py --work rmc_visual_work --reference   # CE Monte Carlo reference

The tuned campaign of results/stage8 (combined variants):

    python stage8.py --variant combined --inactive 40 --active 60 \
        --N-delta 200000 --N-B 40000 --tally-points 10000 --tally-mg-points 400000
    python stage8.py --reference --ref-batches 70 --ref-inactive 20 --replicas 4

Variants (VARIANTS): the residual estimator per tag, the cancellers, and the
low term's treatment. Each replica runs --inactive + --active generations of
driver.generation with Stage8Backend; per generation it records k, f, the
amplitudes, W_abs before and after cancellation, and the correction
tally of the fission rate by field region. The reference is OpenMC's
eigenvalue calculation with the same physics, tallying fission by fuel
region (cell x source-region mesh), in independent replicas, with its run
time, so that figures of merit compare like with like.
"""
import argparse
import json
import os
import sys
import math
import time
from pathlib import Path

import h5py
import numpy as np

import openmc

import cancellation as canc
import controlled_residual_study as cs
import driver
import crn
import pipeline
import problems

TAIL = dict(tail='roulette', cutoff=math.exp(-4))
DENSITY_ROUTE = dict(directions='isotropic', n_directions=8, **TAIL)
DENSITY_FREE_F = dict(directions='isotropic', n_directions=8, all_sampler=True, **TAIL)

# name: residual options per tag, cancellers
VARIANTS = {
    'none': dict(opts={'s': DENSITY_ROUTE, 'f': DENSITY_ROUTE}),
    'binned': dict(opts={'s': DENSITY_ROUTE, 'f': DENSITY_ROUTE}, netting=True),
    'binned_exact_low': dict(opts={'s': DENSITY_ROUTE, 'f': DENSITY_FREE_F},
                             netting=True, low_exact={'f'}),
    'exact': dict(opts={'s': DENSITY_ROUTE, 'f': DENSITY_FREE_F}, pooling=True,
                  regional=True),
    'combined': dict(opts={'s': DENSITY_ROUTE, 'f': DENSITY_FREE_F}, pooling=True,
                     regional=True, netting=True),
    # History-based flights: a generation is fission to fission. The regional
    # kernel needs isotropic tag-f parents of each child, which a history
    # no longer has, so it is left out.
    # Grouped cancellation at fission births (deterministic mixture over
    # emission records), without and with netting
    'grouped': dict(opts={'s': DENSITY_ROUTE, 'f': DENSITY_FREE_F}, pooling=True,
                    grouped=True),
    'grouped_net': dict(opts={'s': DENSITY_ROUTE, 'f': DENSITY_FREE_F}, pooling=True,
                        grouped=True, netting=True),
    # The field's residual in the netting bins from forward rays (CE minus
    # multigroup deposits on the same rays), accumulated over the
    # generations; no residual particles are sampled
    'forward': dict(opts={}, netting=True, forward=True),
    # Binned control variate: the residual records of 'combined' (unbiased,
    # with their own within-bin structure), whose bin totals are replaced by
    # the forward rays' correlated totals; the difference is placed with the
    # field's shape. Unbiased as a measure for any placement shape.
    'bcv': dict(opts={'s': DENSITY_ROUTE, 'f': DENSITY_FREE_F}, pooling=True,
                regional=True, netting=True, forward=True, records=True),
    # The same without the regional cancellation of fission children
    'bcv_nr': dict(opts={'s': DENSITY_ROUTE, 'f': DENSITY_FREE_F}, pooling=True,
                   netting=True, forward=True, records=True),
    'history': dict(opts={'s': DENSITY_ROUTE, 'f': DENSITY_FREE_F}, pooling=True,
                    netting=True, history=True),
    # The band field (band_field.py): continuous forward points against the
    # band partner (tag s: parts 8 and 1, tag f: part 7) and the constant
    # bracket of the partner's expected emission less the field's own,
    # added to the netting bins (placed with the field's shape)
    'band': dict(opts={}, netting=True, band=True),
    # The band residual with history flights: a generation is fission to
    # fission. The residual (points and the bracket, the latter as particles
    # at the field's resolution: region x fine lift bin) is flown through its
    # whole CE scattering chain, and only the fission births are netted
    # (tag f bins, the field's fission shape). '_net' also nets the injected
    # residual, with the field's placement, before its flight.
    'band_history': dict(opts={}, netting=True, band=True, history=True),
    'band_history_net': dict(opts={}, netting=True, band=True, history=True,
                             net_injection=True),
    # Tandem (tandem.py): the field is advanced by one low-order sweep of
    # itself each generation and the bank receives the paired difference
    # c - m only (unbooked); band field (sweep: band sweep; points: parts 8,
    # 1, 7, with the sweep's non-elastic emission booked) or multigroup field
    # (sweep: random ray; points: parts 0, 1, 2 for tag s, 0 for tag f)
    'tandem_band': dict(opts={}, netting=True, tandem='band'),
    # Exact cancellation only (no binned netting): the band residual with the
    # bracket as particles; grouped fission births (--exact-fission) and the
    # two-collision grouped weights of elastic grandchildren in graphite
    # (--exact-scatter, exact_scatter.py)
    'band_exact': dict(opts={}, band=True, bracket_particles=True),
    # The band residual with the bracket as particles (region x fine bin,
    # exact at the field's resolution) and binned netting only every
    # --net-every generations; the candidate in between is kept as it is
    # (comb resampling only), with optional exact grouped cancellation
    # (--exact-fission, --exact-scatter)
    'band_bp': dict(opts={}, netting=True, band=True, bracket_particles=True),
    # The long-ray residual (long_ray.py): T1, T2 on long rays, the data term
    # T3 on sub-bins, the bracket T4 against a running-average control flux;
    # exact grouped cancellation only (band_lr) or binned netting (band_lr_net)
    'band_lr': dict(opts={}, band=True, bracket_particles=True, long_ray=True),
    'band_lr_net': dict(opts={}, netting=True, band=True, bracket_particles=True, long_ray=True),
    'tandem_mg': dict(opts={}, netting=True, tandem='mg'),
    # Frozen counterpart of tandem_mg: the same points, the multigroup bracket
    # precomputed from --frozen-sweeps random ray sweeps of the field
    'frozen_mg': dict(opts={}, netting=True, tandem='mg', frozen=True),
}


def curve(xy, box=None, bits=7):
    """Position of points along Hilbert's curve through their box: neighbours on it are neighbours in the plane."""
    lo, hi = (xy.min(0), xy.max(0)) if box is None else (np.array(box[::2]), np.array(box[1::2]))
    side = (hi - lo).max()                                # square cells, in a long box as well
    x, y = np.clip(((xy - lo) / side * 2 ** bits).astype(np.int64), 0, 2 ** bits - 1).T
    d, s = np.zeros(len(xy), np.int64), 2 ** (bits - 1)
    while s:
        rx, ry = ((x & s) > 0).astype(np.int64), ((y & s) > 0).astype(np.int64)
        d += s * s * ((3 * rx) ^ ry)
        flip = (ry == 0) & (rx == 1)
        x, y = np.where(flip, s - 1 - (x & (s - 1)), x & (s - 1)), np.where(flip, s - 1 - (y & (s - 1)), y & (s - 1))
        x, y = np.where(ry == 0, y, x), np.where(ry == 0, x, y)
        s >>= 1
    return d


class Stage8Backend(driver.OpenMCBackend):
    def _ff_diag(self, bank, fr_, sd_ff):
        """Diagnostic of the booked first flight: when a generation's booked
        absolute total exceeds 2.5 times the running median, the fresh entries
        are bisected by chunks to locate the entries that carry the score, and
        those entries are written with their states and booked contributions."""
        rmc = self.rmc
        tot = float(np.abs(self._ff_pending).sum())
        hist = self.__dict__.setdefault('_ffd_hist', [])
        hist.append(tot)
        gi = len(hist)
        if gi < 10 or tot < 2.5 * np.median(hist[:-1]):
            return
        idx = np.nonzero(fr_)[0]
        sub = {key: np.ascontiguousarray(bank[key][idx]) for key in ('r', 'u', 'E', 'w', 'tag')}
        j = int(np.argmax(np.abs(self._ff_pending)))

        def score(sel):
            bb = rmc.Bank(**{key: np.ascontiguousarray(v[sel]) for key, v in sub.items()})
            o = rmc.ev_first_flight(bb, 4.0, 0.25, seed=sd_ff)
            bb.free()
            return o
        # chunk contributions to the worst region, then entries in the worst chunks
        csz = 200
        ch = [np.arange(s, min(s + csz, len(idx))) for s in range(0, len(idx), csz)]
        cj = np.array([score(c)[j] for c in ch])
        top = np.argsort(-np.abs(cj))[:4]
        ent, val = [], []
        for c in top:
            for e in ch[c]:
                v = score(np.array([e]))[j]
                if v != 0.0:
                    ent.append(int(e)); val.append(float(v))
        ent, val = np.array(ent, int), np.array(val)
        o = np.argsort(-np.abs(val))[:50]
        out = os.environ['RMC_FF_DIAG'] + f'_g{gi:03d}.npz'
        np.savez(out, gen=gi, region=j, total=self._ff_pending[j], chunk=cj, ent=ent[o], val=val[o],
                 r=sub['r'][ent[o]], u=sub['u'][ent[o]], E=sub['E'][ent[o]], w=sub['w'][ent[o]],
                 wabs=np.abs(sub['w']), Eall=sub['E'], rall=sub['r'])

    def resample(self, bank, n, seed):
        """With an analog completion region and comp_entries > 0, the
        entries below E_c and above it are compressed separately (n and
        comp_entries sites), each unbiased; otherwise the usual compression."""
        if getattr(self, 'ff_cond', 0) and 'age' in bank and len(bank['w']):
            # conditioned first flight: the fresh (age 0) particles of the
            # normalized candidate book the expectation of what their combed
            # copies' first flights would tally (comb, flight selection and
            # flight distance integrated out); the copies then fly untallied
            fr_ = np.asarray(bank['age']) == 0
            t_ff = time.perf_counter()
            if fr_.any():
                bf_ = self.rmc.Bank(**{key: np.ascontiguousarray(bank[key][fr_]) for key in ('r', 'u', 'E', 'w', 'tag')})
                sd_ff = int(seed) % (2 ** 62) + 17
                self._ff_pending = self.rmc.ev_first_flight(bf_, 4.0, 0.25, seed=sd_ff)
                bf_.free()
                if os.environ.get('RMC_FF_DIAG'):
                    self._ff_diag(bank, fr_, sd_ff)
            else:
                self._ff_pending = np.zeros(self.rmc.field_n_regions())
            self._ff_time = time.perf_counter() - t_ff
        na = int(getattr(self, 'comp_entries', 0) or 0)
        comp = getattr(self, 'completion', None)
        if na <= 0 or comp is None or len(bank['w']) == 0:
            return driver.OpenMCBackend.resample(bank, n, seed)
        inA = np.asarray(bank['E']) < comp[0]
        A = driver.OpenMCBackend.resample({k_: v_[inA] for k_, v_ in bank.items()}, na, seed + 1)
        R = driver.OpenMCBackend.resample({k_: v_[~inA] for k_, v_ in bank.items()}, n, seed)
        if len(A.get('w', ())) == 0:
            return R
        if len(R.get('w', ())) == 0:
            return A
        return {k_: np.concatenate([R[k_], A[k_]]) for k_ in R}

    def __init__(self, files, mesh, variant, N_B, tally_points=20_000, tally_mg_points=0,
                 n_sub=1, coarsen=(3, 3)):
        import openmc.lib.rmc as rmc
        super().__init__({})
        self.v = variant
        self.files = files
        self.rep = canc.Representation(rmc, files, mesh, n_sub=n_sub, coarsen=coarsen)
        placement = variant.get('placement', 'field')
        self.netting = (canc.BinnedNetting(self.rep, N_B, exact_low=(placement == 'field'),
                                           placement=placement)
                        if variant.get('netting') else None)
        self.low_exact = set(variant.get('low_exact', set()))
        self.pool = canc.DestinationPooling(rmc, files) if variant.get('pooling') else None
        self.regional = canc.RegionalCancellation(rmc) if variant.get('regional') else None
        self.grouped = (canc.GroupedFissionCancellation(rmc, self.rep)
                        if variant.get('grouped') else None)
        self.tallier = (canc.CorrectionTally(rmc, n_points=tally_points,
                                             mg_points=tally_mg_points)
                        if tally_points > 0 else None)
        self.nu = tally_mg_points > 0      # the low + correction tally is nu-fission
        self.no_tally = tally_points <= 0  # eigenvalue only
        self._bank_tally = np.zeros(rmc.field_n_regions())
        self.info = {}
        self.res_opts = {}   # per-tag overrides of the residual options
        self._X_mg = None    # field_production: the MG part, once
        self._fp_sum, self._fp_n = np.zeros(2), 0
        self._fl_sum, self._fl_n, self.fl_points = np.zeros(2), 0, 5000
        self._flight_stats = None
        # Precomputed (X_s, X_f) and (L_s, L_f) of the frozen field, if given:
        # they replace the per-generation estimates
        self.constants = None
        self.loss_estimator = 'backward'
        # Forward residual in the bin basis: running sums over generations
        self.fwd_rays, self.fwd_energies = 40_000, 8
        self._fwd_d = self._fwd_m = 0.0
        self._fwd_n = self._fwd_mn = 0
        self.fwd_mg_rays = 10_000
        self.n_control = 4000
        self._F = None
        self._P_s = None
        self._M_fixed = None
        self.fwd_n_out, self.fwd_n_out_f = 1, 0
        self.net_every = 1   # netting every net_every generations
        self.fp_points, self.fp_energies, self.k_mg = 10_000, 4, None
        self.band_bracket, self.band_n1 = None, 0.25
        self.band_rays, self.band_sample, self._bsum, self._bn = 0, 0, (0.0, 0.0), 0
        self.band_angular, self._ang = False, 0.0
        self.diag = None
        self._t_loss = 0.0
        self.exact2, self._x2prev = None, None
        self.x2_s_max = self.x2_d_max = 2.0
        self.x2_group = 8

    def cone_update(self, seed):
        """One more independent estimate of the cone correction's first-flight
        constants (per unit a_s): nu-fission X, absorption L and the regional
        nu-fission R, accumulated over the run. The field's first-moment part
        (--field-p1) has its own accumulator, never fixed."""
        p = getattr(self, 'p1', None)
        if p is not None:
            X, L, Rr = self.rmc.p1_first_flight(p['nper'], seed=int(seed) * 11 + 54321)
            if 'Rx' in p:
                p['Rx'] = p['Rx'] + self.rmc.p1_first_flight.last_rx
            p['X'] += X
            p['L'] += L
            p['R'] = p['R'] + Rr
            p['X2'] += X * X
            p['L2'] += L * L
            p['n'] += 1
        c = getattr(self, 'cone', None)
        if c is None or c.get('fixed'):
            return
        X, L, Rr = self.rmc.cone_first_flight(c['nper'], seed=int(seed) * 7 + 12345)
        if 'Rx' in c:
            c['Rx'] = c['Rx'] + self.rmc.cone_first_flight.last_rx
        c['X'] += X
        c['L'] += L
        c['R'] = c['R'] + Rr
        c['X2'] += X * X
        c['L2'] += L * L
        c['n'] += 1

    def cone_XL(self):
        """First-flight X, L of the control's correction (cone part plus the
        field's first-moment part), per unit a_s."""
        X = L = 0.0
        for c in (getattr(self, 'cone', None), getattr(self, 'p1', None)):
            if c is not None and c['n'] > 0:
                X += c['X'] / c['n']
                L += c['L'] / c['n']
        return X, L

    def residual(self, t, n, a, b, k, seed):
        self._k_cur = k
        self._amp = (tuple(float(x) for x in a), tuple(float(x) for x in b))
        self.cone_update(seed)
        if self.v.get('tandem'):
            return self._tandem_points(t, n, a, b, k, seed)
        if self.v.get('band'):
            return self._band_points(t, n, a, b, k, seed)
        if not self.v.get('forward'):
            return self._records(t, n, a, b, k, seed)
        if t == 's':
            self._forward_step(seed)
            self._abk = (a, b, k)
        if not self.v.get('records'):
            # Biased form: the bin totals are injected at netting with the
            # field's shape (_forward_residual)
            return self.empty()
        out = self._records(t, n, a, b, k, seed)
        if t == 's':
            self._P_s = out
            return out
        # Binned control variate: the records' bin totals are replaced by
        # the forward totals c; the difference has zero expectation in every
        # bin and is placed with the field's shape
        rep = self.rep
        P = self.concat(self._P_s, out)
        key = rep.bins(P)
        ok = key >= 0
        delta = self._forward_control() - np.bincount(key[ok], weights=P['w'][ok],
                                                      minlength=rep.n_bins())
        ctrl, info = self._control_particles(delta, seed)
        self.info['control'] = info
        return self.concat(out, ctrl)

    def _band_points(self, t, n, a, b, k, seed):
        """Forward points of the band field: tag s, the CE-minus-partner
        elastic part (part 8) and the CE non-elastic part (part 1); tag f,
        part 7. The bracket enters at netting (_band_bracket)."""
        rmc = self.rmc
        if getattr(self, 'lr', None) is not None:
            # long-ray residual: both tags are made with the tag-s call
            if t == 's':
                self._abk = (a, b, k)
                # correlated-statepoint runs: the lagged statistics that shape
                # this generation's draws are saved (node) or loaded (step)
                crn.share('lr', self.lr, ('S', 'n', '_phi_c', '_phi_n', '_ad', '_lane_n', '_lane_s2',
                                          '_lane_bound'))
                rq_ = getattr(self, 'ray_qoi', None)
                if rq_ is not None:
                    crn.share('rq', rq_, ('_dimp_s2', '_dimp_n', '_dband'))
                self._lr_out = self.lr.generation(a, b, k, seed)
                self.info['long_ray'] = self.lr.info
            return self._rec(self._lr_out[t])
        if t == 's':
            self._abk = (a, b, k)
            if self.band_rays > 0:
                self._band_sweeps(seed + 977)
        parts = ((8, n, 0.45), (1, max(int(n * self.band_n1), 1), 0.5)) if t == 's' else ((7, n, 0.5),)
        out = self.empty()
        for i, (part, m, lam) in enumerate(parts):
            t_pt = time.perf_counter()
            pts, _ = rmc.forward_points(t, part, m, a=a, k=k, lam=lam, seed=seed + 101 * i)
            t_pt = time.perf_counter() - t_pt
            if self.band_angular and t == 's' and part == 8:
                # running direction-bin distribution of the partner's emission
                key = self.rep.bins(dict(r=pts['r'], u=pts['u'], E=pts['E'],
                                         tag=np.zeros(len(pts['E']), dtype=np.int32)))
                ok = key >= 0
                self._ang = self._ang + np.bincount(key[ok], weights=pts['w_mg'][ok],
                                                    minlength=self.rep.n_bins())
            w = pts['w_ce'] - pts['w_mg']
            pooled = part == 8 and t == 's' and getattr(self, 'xpool', None) is not None
            if pooled:
                # reweighted in cancel() together with the bank's grandchildren;
                # every point is kept (the mixture weights zero-weight ones too)
                self.xpool.set_points(pts, w, rmc.forward_points_src(len(w)))
            elif part == 8 and getattr(self, 'pck', 0):
                w = self._points_exact(pts, w, seed + 211 * i)
            keep = np.ones(len(w), bool) if pooled else w != 0.0
            if self.diag is not None:
                self.diag.part(t, part, pts, w, keep, t_pt)
            out = self.concat(out, self._rec(dict(
                r=pts['r'][keep], u=pts['u'][keep], E=pts['E'][keep], w=w[keep],
                tag=np.full(int(keep.sum()), 0 if t == 's' else 1, dtype=np.int32))))
        if self.v.get('history') or self.v.get('bracket_particles'):
            out = self.concat(out, self._bracket_particles(t, n, seed + 7))
        return out

    def _points_exact(self, pts, w, seed):
        """Exact cancellation of the elastic points at injection: every point
        whose ray is shorter than pck_dmax is reweighted over its ray's group
        by the deterministic mixture of the rays' point densities given
        their source sites (rmc.point_ray_sums)."""
        rmc = self.rmc
        m = len(w)
        src = rmc.forward_points_src(m)
        rec = dict(src, g=pts['g_in'])
        zz = self.rep.zone[np.maximum(src['r0'], 0)]
        rng = np.random.default_rng(seed)
        order = np.lexsort((rng.random(m), np.round(src['x0'][:, 1], 2), np.round(src['x0'][:, 0], 2),
                            zz, src['y'], pts['g_in']))
        G = self.pck
        gid = np.empty(m, dtype=np.int64)
        gid[order] = np.arange(m) // G
        c = np.flatnonzero(src['dist'] < self.pck_dmax)
        info = dict(points=m, eligible=int(c.size), W_points=float(np.abs(w).sum()),
                    W_elig_before=float(np.abs(w[c]).sum()))
        t0 = time.perf_counter()
        if c.size:
            g_of = gid[c]
            starts = g_of * G
            ends = np.minimum(starts + G, m)
            lens = ends - starts
            off = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
            idx = np.concatenate([order[s0:e0] for s0, e0 in zip(starts, ends)]).astype(np.int64)
            num, den = rmc.point_ray_sums(pts['r'][c], pts['E'][c], pts['u'][c], off, idx, rec,
                                          self.pck_dmax)
            ok = den > 0
            w = w.copy()
            w[c[ok]] = num[ok] / den[ok]
            info['zero_den'] = int((~ok).sum())
        info['W_elig_after'] = float(np.abs(w[c]).sum())
        info['time'] = time.perf_counter() - t0
        self.info['pck'] = info
        return w

    def _tandem_points(self, t, n, a, b, k, seed):
        """Tandem residual of the loaded field a F: the sweep u (kept for the
        swap at netting), the field's fresh net loss, and the paired points."""
        import tandem as tdm
        rmc = self.rmc
        out = self.empty()
        if t == 's':
            self._abk = (a, b, k)
            # net loss of this generation's field flux, afresh (the field changes)
            if not self.v.get('frozen'):
                _, L, _, _ = rmc.field_first_flight_rates(self.fl_points, 1, seed=seed + 5)
                self._tandem_L = float(a[0] * L[0] + a[1] * L[1])
            if self.v.get('frozen'):
                self.tandem.b = b
            self._booked = self.tandem.sweep(a, k, seed + 13) or {}
            if self._booked.get(0) is not None:
                bp = tdm._cell_particles(rmc, self.rep, self._booked[0], 0, n,
                                         np.random.default_rng(seed + 17))
                if bp is not None:
                    out = self.concat(out, bp)
            parts = (((8, n, 0.45), (1, max(int(n * self.band_n1), 1), 0.5))
                     if self.v['tandem'] == 'band' else
                     ((0, n, 0.5), (1, max(int(n * self.band_n1), 1), 0.5), (2, max(n // 4, 1), 0.5)))
        else:
            parts = ((7, n, 0.5),) if self.v['tandem'] == 'band' else ((0, n, 0.5),)
            if self._booked.get(1) is not None:
                bp = tdm._cell_particles(rmc, self.rep, self._booked[1], 1, max(n // 4, 1),
                                         np.random.default_rng(seed + 19))
                if bp is not None:
                    out = self.concat(out, bp)
        for i, (part, m, lam) in enumerate(parts):
            pts, _ = rmc.forward_points(t, part, m, a=a, k=k, lam=lam, seed=seed + 101 * i)
            w = pts['w_ce'] - pts['w_mg']
            keep = w != 0.0
            out = self.concat(out, dict(r=pts['r'][keep], u=pts['u'][keep], E=pts['E'][keep],
                                        w=w[keep], tag=np.full(int(keep.sum()), 0 if t == 's' else 1,
                                                               dtype=np.int32)))
        return out

    def field_mass(self, t):
        if self.v.get('tandem') and not self.v.get('frozen'):
            return float(self.rmc.field_mass(t))
        return super().field_mass(t)

    def _bracket_cells(self, t):
        """The bracket of tag t at (region, fine lift bin), [R, n_fine], for
        the current (a, b, k)."""
        a, b, k = self._abk
        B = self.band_bracket
        if t == 's':
            return a[0] * B['E'][0] + a[1] * B['E'][1] - b[0] * B['F_s']
        return (a[0] * B['P'][0] + a[1] * B['P'][1]) / k - b[1] * B['F_f']

    def _bracket_particles(self, t, n, seed):
        """The bracket as about n particles: cells (region, fine bin) by |c|
        with stochastic rounding, each particle uniform in its region and its
        fine bin, isotropic, weight c / E[n_cell]. Exact at the field's own
        resolution (flat in the region, flat in the fine bin)."""
        rep, rng = self.rep, np.random.default_rng(seed)
        c = self._bracket_cells(t)
        a = np.abs(c).ravel()
        W = a.sum()
        if not W > 0.0:
            return self.empty()
        expect = n * a / W
        nb = np.floor(expect + rng.random(a.size)).astype(np.int64)
        live = np.flatnonzero(nb > 0)
        cell = np.repeat(live, nb[live])
        w = np.repeat(c.ravel()[live] / expect[live], nb[live])
        nF = c.shape[1]
        reg, j = cell // nF, cell % nF
        m = len(cell)
        r = np.empty((m, 3))
        todo = np.arange(m)
        while todo.size:
            lo, hi = rep.lo[reg[todo]], rep.hi[reg[todo]]
            cand = lo + (hi - lo) * rng.random((todo.size, 3))
            ok = self.rmc.field_locate(cand) == reg[todo]
            r[todo[ok]] = cand[ok]
            todo = todo[~ok]
        E = rep.fine[j] + rng.random(m) * (rep.fine[j + 1] - rep.fine[j])
        mu = 2 * rng.random(m) - 1
        ph = 2 * np.pi * rng.random(m)
        st = np.sqrt(np.maximum(0.0, 1 - mu**2))
        u = np.column_stack([st * np.cos(ph), st * np.sin(ph), mu])
        return self._rec(dict(r=r, u=u, E=E, w=w,
                              tag=np.full(m, 0 if t == 's' else 1, dtype=np.int32)))

    def _band_sweeps(self, seed):
        """One generation's band sweeps of the field's tag-s and tag-f
        sources (band_rays rays each), collided with the band tables and added
        to the running means of E_y and P_y: constants of the frozen field
        whose estimate improves over the generations, independent between
        replicas."""
        E, P = [], []
        # the tag-f source's sweep needs fewer rays (its emission is 1.6% of
        # the tag-s source's)
        for tag, rays in ((1, self.band_rays), (2, max(1, self.band_rays // 4))):
            Phi, off = self.rmc.band_sweep(rays, dead=40.0, active=200.0, seed=seed + tag,
                                           tags=tag, n_sample=self.band_sample)
            c = self.band_tables.collide(Phi, off, self.band_region_mat, which=('el', 'fp'))
            E.append(c['el'])
            P.append(c['fp'])
        self._bsum = (self._bsum[0] + np.array(E), self._bsum[1] + np.array(P))
        self._bn += 1

    def _band_bracket(self):
        """Bin amplitudes of the bracket for the current (a, b, k)."""
        a, b, k = self._abk
        B = dict(self.band_bracket)
        if self.band_rays > 0:
            B['E'], B['P'] = self._bsum[0] / self._bn, self._bsum[1] / self._bn
        e_s = a[0] * B['E'][0] + a[1] * B['E'][1]
        c_f = (a[0] * B['P'][0] + a[1] * B['P'][1]) / k - b[1] * B['F_f']
        if not self.band_angular:
            return self.rep.cell_amplitudes(e_s - b[0] * B['F_s'], c_f)
        # Diagnostic: the partner's expected elastic emission spread over the
        # direction bins as the partner's own points are (running sums), the
        # field's emission (isotropic) evenly
        rep = self.rep
        out = rep.cell_amplitudes(-b[0] * B['F_s'], c_f)
        amp = rep.cell_amplitudes(e_s, np.zeros_like(c_f))
        h = rep.n_bins() // 2
        A = amp[:h].reshape(rep.Z, rep.NE, rep.D)
        S = np.asarray(self._ang[:h]).reshape(rep.Z, rep.NE, rep.D) if np.ndim(self._ang) else None
        tot = A.sum(axis=2, keepdims=True)
        if S is not None:
            ssum = S.sum(axis=2, keepdims=True)
            share = np.where(ssum > 0, S / np.where(ssum > 0, ssum, 1.0), 1.0 / rep.D)
            A = tot * share
        out[:h] += A.ravel()
        return out

    def _records(self, t, n, a, b, k, seed):
        rmc = self.rmc
        rec = rmc.residual_sample(t, n, seed=seed, **{**self.v['opts'][t],
                                                      **self.res_opts.get(t, {})})
        bb = list(b)
        if t in self.low_exact:
            bb['sf'.index(t)] = 0.0            # the low term enters at netting
        w = rmc.residual_weights(rec, n, a, tuple(bb), k, 0.0, 0.0)
        if t == 'f' and self.pool is not None:
            out, info = self.pool(rec, w, n, b[1], np.random.default_rng(seed))
            self.info['pooling'] = info
            return self._rec(out)
        keep = w != 0.0
        return self._rec(dict(r=rec['r'][keep], u=rec['u'][keep], E=rec['E'][keep],
                              w=w[keep], tag=rec['tag'][keep].astype(np.int32)))

    def _forward_step(self, seed):
        """One generation's forward rays: the CE-minus-multigroup deposits
        (fwd_rays rays of fwd_energies energies) and the multigroup-only
        deposits (fwd_mg_rays rays), each added to its running sum. Both are
        constants of the frozen field."""
        rmc = self.rmc
        tb = self.rep.forward_tables()
        d, _ = rmc.forward_residual_bins(self.fwd_rays, tb, n_E=self.fwd_energies,
                                         n_out=self.fwd_n_out, n_out_f=self.fwd_n_out_f,
                                         seed=seed)
        self._fwd_d = self._fwd_d + d
        self._fwd_n += 1
        if self.fwd_mg_rays > 0 and self._M_fixed is None:
            _, m = rmc.forward_residual_bins(self.fwd_mg_rays, tb, seed=seed + 7,
                                             mg_only=True)
            self._fwd_m = self._fwd_m + m
            self._fwd_mn += 1

    def _forward_control(self):
        """Bin totals of the residual for the current amplitudes, from the
        running means D (CE minus multigroup deposits) and M (multigroup
        deposits) per source tag; F_t is the field's own emission by bin:
          tag s: a . (D + M) - b_s F_s,    tag f: a . (D + M) / k - b_f F_f.
        Without multigroup-only rays, M is replaced by the multigroup
        identities of the field (M_s + M_f = F_s in tag s, k_MG F_f in tag f),
        which hold only as far as the field is converged."""
        rep = self.rep
        if self._F is None:
            self._F = (-rep.low_term((1.0, 0.0)), -rep.low_term((0.0, 1.0)))
        a, b, k = self._abk
        h = rep.n_bins() // 2
        D = self._fwd_d / self._fwd_n
        c = np.empty(rep.n_bins())
        if self._M_fixed is not None or self._fwd_mn > 0:
            M = self._M_fixed if self._M_fixed is not None else self._fwd_m / self._fwd_mn
            tot = a[0] * (D[0] + M[0]) + a[1] * (D[1] + M[1])
            c[:h] = tot[:h] - b[0] * self._F[0][:h]
            c[h:] = tot[h:] / k - b[1] * self._F[1][h:]
        else:
            # M_f from the identities is not available separately: use the
            # biased form of the earlier 'forward' variant with M_f = 0
            tot = a[0] * D[0] + a[1] * D[1]
            c[:h] = tot[:h] + (a[0] - b[0]) * self._F[0][:h]
            c[h:] = tot[h:] / k + (a[0] * self.k_mg / k - b[1]) * self._F[1][h:]
        return c

    def _control_particles(self, delta, seed):
        out = canc.control_particles(self.rep, delta, self.n_control,
                                     np.random.default_rng(seed + 11))
        if out is None:
            return self.empty(), dict(W=0.0)
        return self._rec(out), dict(W=float(np.abs(delta).sum()), n=int(len(out['w'])))

    def _rec(self, bank):
        """Fresh residual particles are directional (no emission record)."""
        return (canc.with_records(bank) if (self.grouped is not None or self.exact2 is not None)
                else bank)

    def empty(self):
        return self._rec(driver.OpenMCBackend.empty())

    # ---- second-moment accounting (patch 0095, sm_importance.py) ----
    def sm_load(self, info, fuel):
        """Deflated future regional tallies g[region, energy bin, Q] for diag['sm'] (the
        two independent half-tables a and b when present); they change no particle."""
        tabs = [np.asarray(info[k_], float) for k_ in ('gv_a', 'gv_b') if k_ in info] or \
            [np.asarray(info['gv'] if 'gv' in info else info['m'], float)]
        self._sm = dict(tabs=tabs, e=np.asarray(info['e_edges'], float),
                        fuel=np.asarray(fuel, int), S=np.asarray(info['S'], float), Ybar=float(info['Ybar']))
        self.sm_score = self._sm_score

    def vr_load(self, path, fuel, J=4, mode='p1', trace=None, trace_tau=12.0, field_path=None):
        """Trial importance u of the variational estimator (vr_adjoint.py, patch 0097):
        U[region, group, 4] = (H, u1) on the field's groups. It changes no particle."""
        import vr_adjoint as vra
        d = np.load(path)
        if 'fine' in d and 'u' in d:
            # the tandem RESOLVE adjoint (vr_resolve.py, patch 0098): u[region, fine bin], an
            # isotropic emission importance on the frozen field's own mesh; one column
            qm = -np.ones(self.rmc.field_n_regions(), np.int32)
            qm[np.asarray(fuel, int)] = 0
            U = np.ascontiguousarray(np.asarray(d['u'], float)[:, :, None])
            info_ = json.loads(str(d['info']))
            self._vr_U2 = U
            self._vr = dict(U=U, e=np.asarray(d['fine'], float), J=int(J), R=float(info_['R']), qmap=qm,
                            fuel=np.asarray(fuel, int), mode='resolve', vra=vra, info=info_)
            self.vr_score = self._vr_score
            return
        U = np.asarray(d['U'], float).copy()
        if mode == 'p0':
            U[:, :, 1:] = 0.0
        qm = -np.ones(self.rmc.field_n_regions(), np.int32)
        qm[np.asarray(fuel, int)] = 0
        # two blocks: the P1 trial importance and its P0 part (both scored in one pass)
        U0 = U.copy()
        U0[:, :, 1:] = 0.0
        self._vr_U2 = np.ascontiguousarray(np.concatenate([U, U0], axis=2))
        self._vr = dict(U=np.ascontiguousarray(U), e=np.asarray(d['edges'], float), J=int(J), R=float(d['R']),
                        qmap=qm, fuel=np.asarray(fuel, int), mode=mode, vra=vra,
                        info=json.loads(str(d['info'])))
        self.vr_score = self._vr_score
        if trace:
            # the traced trial importance: the MG characteristic of the adjoint emission
            # q_dag = s_dag + S^T H + F^T H / k along each state's own direction
            import openmc.lib as olib
            fd = vra.field_data(field_path)
            mm = fd['rm']
            H = np.asarray(d['H'], float)
            kk = float(d['k'])
            qd = np.asarray(d['sdag'], float) + np.einsum('rio,ro->ri', fd['ss'][mm], H) + \
                fd['nsf'][mm] * (fd['chi'][mm] * H).sum(1, keepdims=True) / kk
            qd[mm < 0] = 0.0
            idx = {int(mid_): int(m_._index) for mid_, m_ in olib.materials.items()}
            id2row = {int(x): i for i, x in enumerate(np.asarray(fd['mid'], int))}
            st = np.zeros((max(idx.values()) + 1, fd['G']))
            for mid_, i_ in idx.items():
                if mid_ in id2row:
                    st[i_] = fd['st'][id2row[mid_]]
            self.rmc.vr_trace_set(qd, st, H, fd['edges'], tau_max=trace_tau)
            self._vr['trace'] = dict(M=int(trace[0]), J=int(trace[1]), tau=trace_tau)

    def _vr_u(self, pop, both=False):
        vr = self._vr
        reg = self.rmc.field_locate(np.asarray(pop['r']))
        G = vr['U'].shape[1]
        g = np.clip(np.searchsorted(vr['e'], np.asarray(pop['E']), side='right') - 1, 0, G - 1)
        if vr['mode'] == 'resolve':
            v = vr['U'][np.maximum(reg, 0), g, 0]
            v[reg < 0] = 0.0
            return (v, v.copy()) if both else v
        v = vr['vra'].table_value(vr['U'], reg, g, np.asarray(pop['u'], float))
        if not both:
            return v
        v0 = vr['U'][np.maximum(reg, 0), g, 0]
        v0[reg < 0] = 0.0
        return v, v0

    def vr_lane_setup(self, resolve_dir, lanes_npz, M, J, n_sub, n_q, n_inj=20000, tau_rr=4.0):
        """Directional trial importance u_t = I_LO(x, Omega, E), the lane adjoint along
        each state's line (patch 0099), and the frozen part's states."""
        import pickle
        rmc = self.rmc
        lo = pickle.load(open(Path(resolve_dir) / 'lo.pkl', 'rb'))
        ln = np.load(lanes_npz)
        # the lanes with their basis U (as --qoi-lanes loads them), so that the two share slot 2
        blocks = {(mi, g): (ln[f'grid_{g}'], ln[f'U_{mi}_{g}'], lo.D[(mi, g)]) if f'U_{mi}_{g}' in ln
                  else (lo.grids[g], None, lo.D[(mi, g)]) for (mi, g) in lo.D}
        rmc.resolve_load(len(lo.mats), lo.G, blocks, lo.cross, {}, slot=2)
        rmc.lane_line_set(2, ln['phid'], ln['off'], ln['fine'], ln['gof'], ln['P'], scale=1.0, tau_rr=tau_rr,
                          rr_p=0.5)
        vr = self._vr
        vr['trace'] = dict(M=int(M), J=int(J), tau=tau_rr)
        # the children's flat control: the stored u on the same fine bins (expect_multi's table)
        rmc.lane_flat_set(vr['U'][:, :, 0])
        vr['lane'] = dict(n_sub=int(n_sub), n_q=int(n_q), n_inj=int(n_inj))
        # frozen part's proposal: regions by |Q0| |u| mass, fine bins within, energy
        # log-uniform in the bin; Q0 per tag from the field itself
        u = vr['U'][:, :, 0]
        fe = vr['e']
        nF = fe.size - 1
        R_ = u.shape[0]
        Em = np.sqrt(np.maximum(fe[:-1], 1e-5) * fe[1:])
        reg_all = np.repeat(np.arange(R_), nF)
        Eall = np.tile(Em, R_)
        dE = np.tile(np.diff(fe), R_)
        q_s = np.abs(rmc.field_evaluate(reg_all, Eall, 's')).reshape(R_, nF) * dE.reshape(R_, nF)
        q_f = np.abs(rmc.field_evaluate(reg_all, Eall, 'f')).reshape(R_, nF) * dE.reshape(R_, nF)
        imp = np.abs(u) + 0.05 * np.abs(u).mean()
        tgt = (q_s + q_f) * imp                              # per unit volume
        Vr = self._vr_V
        mass_r = (tgt.sum(1) * Vr)
        vr['q0'] = dict(p_bin=tgt / np.maximum(tgt.sum(1, keepdims=True), 1e-300), mass_r=mass_r,
                        V=Vr, fe=fe)
        print(f"  vr lane: lanes {ln['phid'].shape}, M {M} J {J}, bank subsample {n_sub}, field states {n_q}",
              flush=True)

    def _vr_q0_states(self, n_q, seed):
        """Fresh states of the frozen field: uniform box points thinned by region, a fine
        bin by the proposal, log-uniform energy in it, isotropic direction. Returns
        the states and their Horvitz-Thompson weights W_s, W_f (Q0_t 4 pi / density)."""
        rmc = self.rmc
        q0 = self._vr['q0']
        rng = np.random.default_rng(seed)
        lo_, hi_ = self._vr_box
        Vb = float(np.prod(np.asarray(hi_) - np.asarray(lo_)))
        Vr = q0['V']
        # region acceptance alpha_r so that accepted states follow mass_r
        n_box = int(max(20 * n_q, 200_000))
        dens = q0['mass_r'] / q0['mass_r'].sum() * n_q / (n_box * Vr / Vb)
        alpha = np.minimum(1.0, dens)
        X = lo_ + (np.asarray(hi_) - lo_) * rng.random((n_box, 3))
        reg = rmc.field_locate(X)
        ok = reg >= 0
        acc = np.zeros(n_box, bool)
        acc[ok] = rng.random(ok.sum()) < alpha[reg[ok]]
        X, reg = X[acc], reg[acc]
        n = len(reg)
        pb = q0['p_bin'][reg]
        cdf = np.cumsum(pb, axis=1)
        j = np.minimum((cdf < rng.random(n)[:, None] * cdf[:, -1:]).sum(1), pb.shape[1] - 1)
        fe = q0['fe']
        a_, b_ = np.log(np.maximum(fe[j], 1e-5)), np.log(fe[j + 1])
        E = np.exp(a_ + (b_ - a_) * rng.random(n))
        mu = rng.uniform(-1, 1, n)
        ph = rng.uniform(0, 2 * np.pi, n)
        sq = np.sqrt(1 - mu ** 2)
        U = np.column_stack([sq * np.cos(ph), sq * np.sin(ph), mu])
        pE = pb[np.arange(n), j] / (E * (b_ - a_))            # density per unit energy
        ht = Vb / (n_box * alpha[reg])                        # 1 / density of the position
        W_s = rmc.field_evaluate(reg, E, 's') * 4 * np.pi * ht / pE
        W_f = rmc.field_evaluate(reg, E, 'f') * 4 * np.pi * ht / pE
        return X, U, E, W_s, W_f

    def _vr_lane_pass(self, b, bank, k, seed, aZ, w, exf=None):
        """Bank part S = sum w s_t (a Poisson subsample by |w|) and the frozen part F at
        fresh field states, s_t = a_Z + E[u_t(children)] - u_t(z)."""
        vr = self._vr
        rmc = self.rmc
        tr = vr['trace']
        L = vr['lane']
        out = {}
        t0 = time.perf_counter()
        rng = np.random.default_rng(seed + 80808)
        aw = np.abs(w)
        p = np.minimum(1.0, L['n_sub'] * aw / aw.sum())
        sel = np.flatnonzero(rng.random(len(w)) < p)
        sub = rmc.Bank(np.asarray(bank['r'], float)[sel], np.asarray(bank['u'], float)[sel],
                       np.asarray(bank['E'], float)[sel], w[sel] / p[sel],
                       np.asarray(bank["tag"])[sel] if "tag" in bank else np.zeros(len(sel), np.int32))
        ut, et = rmc.flight_expect_trace(sub, k, M=tr['M'], J=tr['J'], seed=seed + 70707)
        ws = w[sel] / p[sel]
        # children: flat control from the whole-line pass (exf) plus the traced deviation
        st = aZ[sel] + exf[sel] + et - ut
        age = np.asarray(bank['age'], int)[sel] if 'age' in bank else np.ones(len(sel), int)
        out.update(S_t=float((ws * st).sum()), M_t=float((ws * ut).sum()), E_t=float((ws * (exf[sel] + et)).sum()),
                   E_dev=float((ws * et).sum()),
                   aZ_sub=float((ws * aZ[sel]).sum()), n_sub=int(len(sel)),
                   w2aZ2_sub=float(((w[sel] * aZ[sel]) ** 2 / p[sel]).sum()),
                   w2st2_sub=float(((w[sel] * st) ** 2 / p[sel]).sum()))
        for nm_, m_ in (('fresh', age == 0), ('aged', age > 0)):
            out['w2aZ2_sub_' + nm_] = float(((w[sel][m_] * aZ[sel][m_]) ** 2 / p[sel][m_]).sum())
            out['w2st2_sub_' + nm_] = float(((w[sel][m_] * st[m_]) ** 2 / p[sel][m_]).sum())
        t1 = time.perf_counter()
        # the frozen part at fresh field states
        if L['n_q'] <= 0:
            out.update(time_bank=t1 - t0)
            return out
        a_amp, b_amp = getattr(self, '_amp', ((1.0, 1.0), (1.0, 1.0)))
        X, U, E, W_s, W_f = self._vr_q0_states(L['n_q'], seed + 90909)
        qb = rmc.Bank(X, U, E, np.ones(len(E)), np.zeros(len(E), np.int32))
        ex2, ot = rmc.flight_expect_multi(qb, k, self._vr_U2, vr['e'], J=vr['J'], rr_tau=2.0, rr_p=0.6,
                                          seed=seed + 61601, qmap=vr['qmap'], p1=False, tally='both')
        aZq = ot[:, 0] - vr['R'] * ot[:, 1]
        uq, eq = rmc.flight_expect_trace(qb, k, M=tr['M'], J=tr['J'], seed=seed + 71717)
        eq = eq + ex2[:, 0]
        A = aZq + eq
        Wa = a_amp[0] * W_s + a_amp[1] * W_f
        Wb = b_amp[0] * W_s + b_amp[1] * W_f
        Fz = Wa * A - Wb * uq
        out.update(F=float(Fz.sum()), F_R0=float((Wa * aZq).sum()), F_ur=float((Wa * eq - Wb * uq).sum()),
                   F_n=int(len(E)), F_w2=float((Fz ** 2).sum()), F_R0w2=float(((Wa * aZq) ** 2).sum()),
                   F_u0=float(((W_s + W_f) * uq).sum()), F_Q=float((W_s + W_f).sum()),
                   time_bank=t1 - t0, time_field=time.perf_counter() - t1)
        return out

    def _vr_score(self, pop, split=None):
        """M_u = sum_i w_i u(z_i) of a population, with classes."""
        if len(pop['w']) == 0:
            return dict(n=0, all=0.0)
        w = np.asarray(pop['w'], float)
        uv, u0v = self._vr_u(pop, both=True)
        wu = w * uv
        out = dict(n=int(len(w)), all=float(wu.sum()), abs=float(np.abs(wu).sum()), w2u2=float((wu ** 2).sum()),
                   p0=float((w * u0v).sum()), W=float(np.abs(w).sum()))
        rq_ = getattr(self, 'ray_qoi', None)
        if split == 'org' and self._vr.get('lane') and (rq_ is None or rq_.gen >= rq_.reset - 1):
            # <u_t, r>: the traced importance on a Poisson subsample of the injected (by |w|)
            t_ = time.perf_counter()
            self._vr_inj_ctr = getattr(self, '_vr_inj_ctr', 0) + 1
            rng = np.random.default_rng(424242 + 7919 * self._vr_inj_ctr)
            aw = np.abs(w)
            p = np.minimum(1.0, self._vr['lane']['n_inj'] * aw / aw.sum())
            sel = np.flatnonzero(rng.random(len(w)) < p)
            ut = self.rmc.vr_trace_u(np.asarray(pop['r'], float)[sel], np.asarray(pop['u'], float)[sel],
                                     np.asarray(pop['E'], float)[sel])
            wt = w[sel] / p[sel] * ut
            out['tr'] = float(wt.sum())
            out['tr_w2'] = float(((w[sel] * ut) ** 2 / p[sel]).sum())
            if 'org' in pop:
                o = np.asarray(pop['org'], int)[sel]
                for c_, m_ in (('addback', np.isin(o, (4, 5))), ('rays', np.isin(o, (1, 6))),
                               ('placed', np.isin(o, (2, 3, 7, 8)))):
                    out['tr_' + c_] = float(wt[m_].sum())
            out['tr_n'], out['tr_time'] = int(len(sel)), time.perf_counter() - t_
        if split == 'org' and self._vr.get('trace') and not self._vr.get('lane'):
            ut = self.rmc.vr_trace_u(np.asarray(pop['r'], float), np.asarray(pop['u'], float),
                                     np.asarray(pop['E'], float))
            out['tr'] = float((w * ut).sum())
        if split == 'org' and 'org' in pop:
            o = np.asarray(pop['org'], int)
            for c_, m_ in (('addback', np.isin(o, (4, 5))), ('rays', np.isin(o, (1, 6))),
                           ('placed', np.isin(o, (2, 3, 7, 8)))):
                out[c_] = float(wu[m_].sum())
                out[c_ + '_w2u2'] = float((wu[m_] ** 2).sum())
            for tg in (0, 1):
                out['tag%d' % tg] = float(wu[np.asarray(pop['tag']) == tg].sum())
        if split == 'tag':
            f = np.asarray(pop['tag']) == 1
            out['s'], out['f'] = float(wu[~f].sum()), float(wu[f].sum())
        return out

    def _vr_pass(self, b, bank, k, seed):
        """Expected pass of the incoming bank under u: per particle the expected children
        importance E_u(C | z) (P1 table on each child's direction), the flight's expected
        capture and nu-fission in the fuel, and u(z) itself; sums for diag['vr']."""
        vr = self._vr
        t0 = time.perf_counter()
        w = np.asarray(bank['w'], float)
        if vr['mode'] == 'resolve':
            ex2, ot = self.rmc.flight_expect_multi(b, k, self._vr_U2, vr['e'], J=vr['J'], rr_tau=2.0, rr_p=0.6,
                                                   seed=seed + 60601, qmap=vr['qmap'], p1=False, tally='both')
            ex2 = np.column_stack([ex2[:, 0], ex2[:, 0]])
        else:
            ex2, ot = self.rmc.flight_expect_multi(b, k, self._vr_U2, vr['e'], J=vr['J'], rr_tau=2.0, rr_p=0.6,
                                                   seed=seed + 60601, qmap=vr['qmap'], p1=True, tally='both')
        ex, ex0 = ex2[:, 0], ex2[:, 1]
        cap, nf = ot[:, 0], ot[:, 1]
        uz, uz0 = self._vr_u(bank, both=True)
        R = vr['R']
        aZ = cap - R * nf
        sd = aZ + ex - uz
        sd0 = aZ + ex0 - uz0
        age = np.asarray(bank['age'], int) if 'age' in bank else np.ones(len(w), int)
        out = dict(T_c=float((w * cap).sum()), T_p=float((w * nf).sum()), E_u=float((w * ex).sum()),
                   M_bank=float((w * uz).sum()), S_dag=float((w * sd).sum()),
                   w2aZ2=float(((w * aZ) ** 2).sum()), w2s2=float(((w * sd) ** 2).sum()),
                   E_u0=float((w * ex0).sum()), M_bank0=float((w * uz0).sum()), S_dag0=float((w * sd0).sum()),
                   w2s02=float(((w * sd0) ** 2).sum()), time=0.0)
        tr = vr.get('trace') if not vr.get('lane') else None
        if tr:
            t1 = time.perf_counter()
            ut, et = self.rmc.flight_expect_trace(b, k, M=tr['M'], J=tr['J'], seed=seed + 70707)
            sdt = aZ + et - ut
            out.update(E_ut=float((w * et).sum()), M_bankt=float((w * ut).sum()), S_dagt=float((w * sdt).sum()),
                       w2st2=float(((w * sdt) ** 2).sum()), time_trace=time.perf_counter() - t1)
            for nm_, m_ in (('fresh', age == 0), ('aged', age > 0)):
                out['S_dagt_' + nm_] = float((w[m_] * sdt[m_]).sum())
                out['w2st2_' + nm_] = float(((w[m_] * sdt[m_]) ** 2).sum())
        for nm_, m_ in (('fresh', age == 0), ('aged', age > 0)):
            out['S_dag_' + nm_] = float((w[m_] * sd[m_]).sum())
            out['T_c_' + nm_] = float((w[m_] * cap[m_]).sum())
            out['T_p_' + nm_] = float((w[m_] * nf[m_]).sum())
            out['w2aZ2_' + nm_] = float(((w[m_] * aZ[m_]) ** 2).sum())
            out['w2s2_' + nm_] = float(((w[m_] * sd[m_]) ** 2).sum())
        rq_ = getattr(self, 'ray_qoi', None)
        self._vr_lane_now = bool(vr.get('lane')) and (rq_ is None or rq_.gen >= rq_.reset - 1)
        if self._vr_lane_now:
            out.update(self._vr_lane_pass(b, bank, k, seed, aZ, w, exf=ex))
        out['time'] = time.perf_counter() - t0
        self._vr_last = out

    def vr_field(self, seed, n_points):
        """The field's CE capture and nu-fission in the fuel per tag (a = 1), from
        backward traces at n_points points: [C_s, C_f, X_s, X_f]."""
        t0 = time.perf_counter()
        rmc = self.rmc
        rmc.field_tally_capture(True)
        box = self._vr.get('box')
        if box is not None:
            rmc.field_tally_box(box[0], box[1])
        try:
            cap, nf, _, ctl, _ = rmc.field_tally(n_points, 4, seed=seed, extra=True)
        finally:
            rmc.field_tally_capture(False)
            rmc.field_tally_box(None)
        fu = self._vr['fuel']
        return [float(cap[fu, 0].sum()), float(cap[fu, 1].sum()), float(nf[fu, 0].sum()),
                float(nf[fu, 1].sum()), time.perf_counter() - t0, float(ctl[fu, 0].sum())]

    def vr_lifted_capture(self, lifts, volumes, field_path, n_sub=40):
        """L_c = sum_r V_r sum_g phi_rg int_g Sigma_c(E) h_rg(E) dE over the fuel: the exact
        expectation of the field tally's lifted control (h the region's group-normalized
        lifted flux shape, piecewise constant on the fine bins; Sigma_c integrated on n_sub
        log points per fine bin)."""
        import h5py
        rmc = self.rmc
        with h5py.File(lifts) as lf:
            fe = lf['fine_edges'][()]
            hp = lf['h_phi'][()].reshape(-1, fe.size - 1)
            rows = lf['region_rows'][()]
        with h5py.File(volumes) as vf:
            V = vf['V_A'][()]
        with h5py.File(field_path) as f_:
            G = int(f_.attrs['n_groups'])
            ge = f_['group_edges'][()]
            phi = f_['regions/phi'][()].reshape(-1, G)
            rmid = f_['regions/material_id'][()]
        fu = self._vr['fuel']
        mids = np.unique(rmid[fu])
        lo = np.maximum(fe[:-1], 1e-5)
        t = (np.arange(n_sub) + 0.5) / n_sub
        Eg = np.exp(np.log(lo)[:, None] + np.log(fe[1:] / lo)[:, None] * t[None, :])
        dE = (fe[1:] - lo)
        gb = np.clip(np.searchsorted(ge, np.sqrt(lo * fe[1:]), side='right') - 1, 0, G - 1)
        L = 0.0
        for mid in mids:
            sc = rmc.xs_capture(int(mid), Eg.ravel()).reshape(Eg.shape)
            # log-uniform midpoint rule: int over the bin = mean of sigma E times ln(E2/E1)
            ib = (sc * Eg).mean(1) * np.log(fe[1:] / lo)
            for r in fu[rmid[fu] == mid]:
                L += V[r] * float((phi[r, gb] * hp[rows[r]] * ib).sum())
        return L

    def _sm_anti(self, b, bank, k, seed):
        """Diagnostic (patch 0096, env RMC_SM_ANTI=FILE.jsonl): the direction variance of the
        bank's look-ahead value. Every banked state z = (x, Omega, E) is re-evaluated by the
        expected pass (table a, tally and children) at an isotropic direction Omega_1, at
        -Omega_1, at an independent isotropic Omega_2, and at Omega_1 again on another random
        stream. With f the projected relative look-ahead value per pin, per distinct state
        (identical x, Omega, E merged, weights summed to W_s)
            Var_Omega f = (E(f_1 - f_2)^2 - E(f_1 - f_1')^2) / 2   (pass noise removed)
            Var odd     = (E(f_1 - f_-1)^2 - E(f_1 - f_1')^2) / 4
        and sum_s W_s^2 Var_Omega f is the direction-composition variance that the bank would
        carry if its directions were drawn independently and isotropically per distinct state.
        Antithetic pairs (Omega, -Omega) at half weight change it by the factor 2 Var_even / Var."""
        sm = self._sm
        S, Yb = sm['S'], sm['Ybar']
        tab = sm['tabs'][0]
        arr = dict(r=np.asarray(bank['r'], float), E=np.asarray(bank['E'], float),
                   w=np.asarray(bank['w'], float), tag=np.asarray(bank.get('tag', np.zeros(len(bank['w']))), np.int32))
        u0 = np.asarray(bank['u'], float)
        n = len(arr['w'])
        key = np.round(np.concatenate([arr['r'], u0, np.log(arr['E'])[:, None]], 1), 9)
        _, inv = np.unique(key, axis=0, return_inverse=True)
        inv = inv.ravel()
        ns = int(inv.max()) + 1
        W = np.bincount(inv, weights=arr['w'], minlength=ns)
        first = np.full(ns, -1)
        first[inv[::-1]] = np.arange(n)[::-1]
        rng = np.random.default_rng(seed + 31337)
        mu = 2 * rng.random((2, ns)) - 1
        ph = 2 * np.pi * rng.random((2, ns))
        st = np.sqrt(1 - mu * mu)
        U = np.stack([st * np.cos(ph), st * np.sin(ph), mu], 2)
        P = (np.eye(len(S)) - np.outer(S, np.ones(len(S)))) / Yb
        J = int(os.environ.get('RMC_SM_ANTI_J', '8'))
        t0 = time.perf_counter()

        def look(u, sd):
            bb = self.rmc.Bank(r=arr['r'][first], u=u, E=arr['E'][first], w=np.ones(ns), tag=arr['tag'][first])
            ex, et = self.rmc.flight_expect_multi(bb, k, tab, sm['e'], J=J, rr_tau=2.0, rr_p=0.6, seed=sd,
                                                  qmap=sm['qmap'])
            bb.free()
            return ((ex + et) @ P.T) / S
        s1 = seed + 4242
        f1, fm, f2, f1r = look(U[0], s1), look(-U[0], s1), look(U[1], s1), look(U[0], s1 + 99991)
        dn2 = ((f1 - f1r) ** 2).mean(1)
        d12 = ((f1 - f2) ** 2).mean(1)
        do2 = ((f1 - fm) ** 2).mean(1)
        var_f = 0.5 * (d12 - dn2)
        var_o = 0.25 * (do2 - dn2)
        org = np.asarray(bank['org'])[first] if 'org' in bank else np.full(ns, -1)
        age = np.asarray(bank['age'])[first] if 'age' in bank else np.full(ns, -1)
        cls = np.where(age == 0, np.where(np.isin(org, (4, 5)), 0, np.where(np.isin(org, (1, 6)), 1, 2)),
                       np.where(arr['tag'][first] == 1, 3, 4))
        names = ['fresh add-back', 'fresh ray sites', 'fresh placed', 'aged f', 'aged s']
        res = dict(gen=int(getattr(self, '_sm_anti_n', 0)), n=n, n_states=ns, J=J, time=0.0)
        W2 = W ** 2
        for c_, nm in enumerate(names + ['all']):
            m_ = (cls == c_) if c_ < 5 else np.ones(ns, bool)
            res[nm] = dict(n_states=int(m_.sum()), W_abs=float(np.abs(W[m_]).sum()),
                           sumW2=float(W2[m_].sum()),
                           sum_w2_particles=float(np.bincount(inv, weights=arr['w'] ** 2, minlength=ns)[m_].sum()),
                           comp=float((W2[m_] * var_f[m_]).sum()), odd=float((W2[m_] * var_o[m_]).sum()),
                           noise=float((W2[m_] * 0.5 * dn2[m_]).sum()))
        res['time'] = time.perf_counter() - t0
        self._sm_anti_n = res['gen'] + 1
        with open(os.environ['RMC_SM_ANTI'], 'a') as f_:
            f_.write(json.dumps(res) + '\n')

    def sm_control(self, J=4, rr_tau=2.0, rr_p=0.6):
        self._sm.update(control=True, J=int(J), rr=(float(rr_tau), float(rr_p)))

    def _sm_score(self, bank, split=None):
        """Per table t (suffix '' for a, '_b' for b): sum_i w_i g(z_i) (a Q-vector) of a
        population, and per class: injection by origin (add-back, ray sites, placed,
        other) with the per-particle squares of its relative shape contributions, the
        bank by age (fresh, aged), the children by tag; also sum |w g| and the count."""
        sm = self._sm
        Q = sm['tabs'][0].shape[2]
        if len(bank['w']) == 0:
            out = dict(n=0)
            for t_, _ in enumerate(sm['tabs']):
                sfx = '' if t_ == 0 else '_b'
                out['all' + sfx] = [0.0] * Q
                out['abs' + sfx] = [0.0] * Q
            return out
        w = np.asarray(bank['w'], float)
        reg = self.rmc.field_locate(np.asarray(bank['r']))
        eb = np.clip(np.searchsorted(sm['e'], np.asarray(bank['E']), side='right') - 1, 0, sm['tabs'][0].shape[1] - 1)
        out = dict(n=int(len(w)))
        for t_, tab in enumerate(sm['tabs']):
            sfx = '' if t_ == 0 else '_b'
            mv = tab[np.maximum(reg, 0), eb]
            mv[reg < 0] = 0.0
            wm = w[:, None] * mv
            out['all' + sfx] = wm.sum(0).tolist()
            out['abs' + sfx] = np.abs(wm).sum(0).tolist()
            if split == 'org' and 'org' in bank:
                o = np.asarray(bank['org'], int)
                cls = {'addback': np.isin(o, (4, 5)), 'rays': np.isin(o, (1, 6)),
                       'placed': np.isin(o, (2, 3, 7, 8))}
                cls['other'] = ~(cls['addback'] | cls['rays'] | cls['placed'])
                S_, Yb_ = sm['S'], sm['Ybar']
                pm = (wm - wm.sum(1, keepdims=True) * S_[None, :]) / (Yb_ * S_[None, :])
                for c_, s_ in cls.items():
                    out[c_ + sfx] = wm[s_].sum(0).tolist()
                    out[c_ + '_iid2' + sfx] = (pm[s_] ** 2).sum(0).tolist()
                    out[c_ + '_n'] = int(s_.sum())
            elif split == 'age' and 'age' in bank:
                a = np.asarray(bank['age'], int)
                out['fresh' + sfx] = wm[a == 0].sum(0).tolist()
                out['aged' + sfx] = wm[a > 0].sum(0).tolist()
            elif split == 'tag':
                f = np.asarray(bank['tag']) == 1
                out['s' + sfx] = wm[~f].sum(0).tolist()
                out['f' + sfx] = wm[f].sum(0).tolist()
        return out

    def sm_children_exp(self):
        """Per table, the conditional expectation of M(children) given the incoming bank, and its time."""
        e_ = getattr(self, '_sm_exp', None)
        if e_ is None:
            return None
        return dict(all=e_[0], all_b=e_[1] if len(e_) > 1 else None, time=getattr(self, '_sm_exp_time', 0.0),
                    tally=getattr(self, '_sm_exp_tally', None))

    def sm_tally(self):
        """The bank's regional tally of the flights just flown, over the fuel regions."""
        return np.asarray(self._bank_tally, float)[self._sm['fuel']].tolist()

    def imp_load(self, path, expect=False, J=4, rr_tau=2.0, rr_p=0.6, learn=0, alpha=0.3,
                 fine_edges=None):
        """Load an MG importance h[region, group] (mg_adjoint.py) for the
        per-generation importance diagnostics of driver.generation; with
        expect, the expected-value pass of every flown bank as well. With
        learn > 0 and fine_edges, the importance is h_MG plus a correction
        per (material, fine energy bin) learned over the first learn
        generations by temporal-difference updates toward the expected
        one-flight value x + K h at the bank's sites (the importance is
        frozen afterwards, so the controlled estimator stays exact)."""
        d = np.load(path)
        h0 = np.asarray(d['h'], float)
        e0 = np.asarray(d['edges'], float)
        self._imp = dict(h=h0, edges=e0, h0=h0, e0=e0, expect=expect, J=J, rr_tau=rr_tau, rr_p=rr_p,
                         learn=int(learn), alpha=float(alpha), gen=0, pending=None)
        self.imp_score = self._imp_score
        if learn and fine_edges is not None:
            fe = np.asarray(fine_edges, float)
            mid = np.sqrt(np.maximum(fe[:-1], 1e-5) * fe[1:])
            g_of = np.clip(np.searchsorted(e0, mid, side='right') - 1, 0, h0.shape[1] - 1)
            rm = np.maximum(np.asarray(d['region_mat'], int), 0)
            self._imp.update(fe=fe, g_of=g_of, rm=rm, delta=np.zeros((rm.max() + 1, len(fe) - 1)))
            self._imp_rebuild()

    def _imp_rebuild(self):
        ip = self._imp
        ip['h'] = ip['h0'][:, ip['g_of']] + ip['delta'][ip['rm']]
        ip['edges'] = ip['fe']

    def _imp_learn(self, bank, ex):
        """Per (material, fine bin) mean of x + K h - h_MG at the flown
        sites; applied at the end of the generation (imp_end)."""
        ip = self._imp
        reg = self.rmc.field_locate(bank['r'])
        ok = reg >= 0
        j = np.clip(np.searchsorted(ip['fe'], bank['E'], side='right') - 1, 0, len(ip['fe']) - 2)
        m = ip['rm'][np.maximum(reg, 0)]
        y = ex[:, 0] - self._k_imp * ex[:, 1] + ex[:, 2] + ex[:, 3]
        t = y - ip['h0'][np.maximum(reg, 0), ip['g_of'][j]]
        key = (m * (len(ip['fe']) - 1) + j)[ok]
        nk = ip['delta'].size
        cnt = np.bincount(key, minlength=nk)
        sm = np.bincount(key, weights=t[ok], minlength=nk)
        ip['pending'] = (cnt.reshape(ip['delta'].shape), sm.reshape(ip['delta'].shape))

    def imp_end(self):
        ip = getattr(self, '_imp', None)
        if ip is None or ip.get('pending') is None:
            return
        cnt, sm = ip['pending']
        ip['pending'] = None
        seen = cnt > 0
        mean = np.where(seen, sm / np.maximum(cnt, 1), 0.0)
        a = ip['alpha']
        # bins seen for the first time take the batch mean; others relax
        first = seen & (ip.setdefault('seen', np.zeros_like(seen)) == 0)
        ip['delta'] = np.where(first, mean, np.where(seen, (1 - a) * ip['delta'] + a * mean, ip['delta']))
        ip['seen'] = ip['seen'] | seen
        self._imp_rebuild()
        self.imp_score = self._imp_score

    def p1_load(self, path):
        """Gate P1 (round 21): per-region importance tables u [J, R, EB] on the field's regions and
        an energy grid (gates/p1_tables.py), logged per generation over the injection
        (driver.generation: diag['p1_inj'], sum_s w_s u_j(s) per QOI region j)."""
        d = np.load(path)
        u = np.asarray(d['u'], np.float32)
        treg = [int(r) for r in np.asarray(d['regions'], int)]
        rq = getattr(self, 'ray_qoi', None)
        if rq is not None:
            # the tables in the order of the ray QOI's regions (the order of every per-region log)
            qreg = [int(r) for r in np.asarray(rq.regions).reshape(-1)]
            missing = [r for r in qreg if r not in treg]
            if missing:
                raise ValueError(f'--p1-table: no table for QOI regions {missing[:5]}')
            u = u[[treg.index(r) for r in qreg]]
            treg = qreg
        self._p1 = dict(u=u.reshape(u.shape[0], -1), EB=u.shape[2], edges=np.asarray(d['edges'], float),
                        regions=np.asarray(treg, int))
        self.p1_score = self._p1_score

    def _p1_score(self, bank):
        p = self._p1
        if len(bank['w']) == 0:
            return [0.0] * p['u'].shape[0]
        reg = self.rmc.field_locate(bank['r'])
        b = np.clip(np.searchsorted(p['edges'], bank['E'], side='right') - 1, 0, p['EB'] - 1)
        ok = reg >= 0
        idx = (reg[ok].astype(np.int64) * p['EB'] + b[ok])
        w = np.asarray(bank['w'], float)[ok]
        Z = np.zeros(p['u'].shape[0])
        for c0 in range(0, idx.size, 200000):
            sl = slice(c0, c0 + 200000)
            Z += p['u'][:, idx[sl]].astype(float) @ w[sl]
        return Z.tolist()

    def _imp_h(self, bank):
        h, e = self._imp['h'], self._imp['edges']
        reg = self.rmc.field_locate(bank['r'])
        g = np.clip(np.searchsorted(e, bank['E']) - 1, 0, h.shape[1] - 1)
        return np.where(reg >= 0, h[np.maximum(reg, 0), g], 0.0)

    def _imp_score(self, bank):
        """Importance sums of a bank: sum w h over all sites and per tag,
        and sum |w h|."""
        if len(bank['w']) == 0:
            return [0.0, 0.0, 0.0, 0.0]
        wh = bank['w'] * self._imp_h(bank)
        f = bank['tag'] == 1
        return [float(wh.sum()), float(wh[~f].sum()), float(wh[f].sum()), float(np.abs(wh).sum())]

    def null_inject(self, cand, seed):
        """Variance-law probe (--null-inject ETA): cand + ETA (A - B), with A and B two
        independent resamples of the injection, each of n particles drawn with probability
        |w_i| / W and weight sign(w_i) W / n (W = sum |w|), so E[A | cand] = E[B | cand] = cand
        and the addition has zero mean. Every field of a drawn particle (records, tags,
        ages) is copied, so the cancellation treats the copies as the particles they copy."""
        eta = float(getattr(self, 'null_eta', 0.0) or 0.0)
        w = np.asarray(cand['w'], float)
        n = len(w)
        W = float(np.abs(w).sum())
        if eta <= 0.0 or n == 0 or W <= 0.0:
            return cand, None
        rng = np.random.default_rng(seed)
        p = np.abs(w) / W
        parts = [cand]
        for sgn in (1.0, -1.0):
            idx = rng.choice(n, n, p=p)
            part = {key: np.asarray(v)[idx] for key, v in cand.items()}
            part['w'] = sgn * eta * np.sign(w[idx]) * W / n
            parts.append(part)
        out = parts[0]
        for part in parts[1:]:
            out = self.concat(out, part)
        return out, dict(eta=eta, W_inj=W, W_added=float(2.0 * eta * W), n_added=int(2 * n))

    def row_assign(self, cand, seed):
        """The row (row.py): the injection's particles to uniformly drawn pins;
        diagnostics: the injection's signed weight per (pin, tag)."""
        if getattr(self, 'row_info', None) is None:
            return cand, None
        import row as rowmod
        cand, _ = rowmod.assign(cand, seed)
        S, A = rowmod.pin_sums(cand)
        return cand, dict(inj_w=S.tolist(), inj_abs=A.sum(1).tolist())

    def row_rebalance(self, cand):
        if getattr(self, 'row_info', None) is None:
            return cand, None
        import row as rowmod
        return rowmod.rebalance(cand)

    def _row_check(self, bank, k, seed):
        """Exactness check of the row's geometry (RMC_ROW_CHECK=1; 'strict'
        raises): the same bank sites flown in the pin cell and, translated to
        random pins, in the row, on the same random numbers. The pin is mirror
        symmetric, so a crossing into the next pin is the pin cell's
        reflection mirrored: every flight must collide in the same material
        with the same weight, the children's local x must agree up to the
        mirror, and the per-pin expected-value tallies must sum to the total."""
        import row as rowmod
        rmc = self.rmc
        m = min(len(bank['w']), 20000)
        core = {key: np.ascontiguousarray(bank[key][:m]) for key in ('r', 'u', 'E', 'w', 'tag')}
        rl = np.array(core['r'], float, copy=True)
        rl[:, 0] -= rowmod.pins(rl) * rowmod.P
        q = np.random.default_rng(seed + 5).integers(0, rowmod.N, m)
        res = {}
        for name, n_, r_ in (('pin', 1, rl), ('row', rowmod.N, rl + np.c_[q * rowmod.P, np.zeros((m, 2))])):
            rmc.set_row(n_, rowmod.P, rowmod.X0)
            b_ = rmc.Bank(**dict(core, r=np.ascontiguousarray(r_)))
            o_, st_, aux_ = rmc.propagate_aux(b_, m, k, seed=seed + 99, children=True)
            arr_ = o_.arrays()
            o_.free(); b_.free()
            res[name] = (st_, aux_, arr_)
            if n_ > 1:
                res['pins'] = rmc.pin_tallies(rmc.field_n_regions())[0]
        rmc.set_row(rowmod.N, rowmod.P, rowmod.X0)
        (s1, a1, c1), (s2, a2, c2) = res['pin'], res['row']
        x0, x1 = rowmod.X0, rowmod.X0 + rowmod.P
        out = dict(children=(len(c1['w']), len(c2['w'])))
        if len(c1['w']) == len(c2['w']):
            xa = c1['r'][:, 0]
            xb = c2['r'][:, 0] - rowmod.pins(c2['r']) * rowmod.P
            same = np.minimum(np.abs(xa - xb), np.abs(xa - (x0 + x1 - xb))) < 1e-6
            out.update(x_mismatch=int((~same).sum()),
                       w_diff=float(np.abs(c1['w'] - c2['w']).max()) if len(c1['w']) else 0.0,
                       E_diff=float(np.abs(c1['E'] - c2['E']).max()) if len(c1['E']) else 0.0)
        ev1, ev2 = float(np.sum(a1.get('region_nf_ev', 0.0))), float(np.sum(a2.get('region_nf_ev', 0.0)))
        out.update(ev=(ev1, ev2), ev_rel=abs(ev1 - ev2) / max(abs(ev1), 1e-300),
                   pin_sum_rel=float(abs(res['pins'].sum() - ev2) / max(abs(ev2), 1e-300)),
                   pins_hit=int((np.abs(res['pins']).sum(1) > 0).sum()),
                   stats=[(key, s1[key], s2[key]) for key in s1 if isinstance(s1[key], (int, float)) and
                          abs(s1[key] - s2[key]) > 1e-9 * (1 + abs(s1[key]))])
        ok = (out['children'][0] == out['children'][1] and out.get('x_mismatch', 1) <= max(2, m // 5000)
              and out['ev_rel'] < 1e-6 and out['pin_sum_rel'] < 1e-9)
        print(f'row check ({m} sites, {rowmod.N} pins): {"PASS" if ok else "FAIL"} {out}', flush=True)
        if not ok and os.environ.get('RMC_ROW_CHECK') == 'strict':
            raise AssertionError('row check failed')

    def propagate(self, bank, n, k, seed):
        rmc = self.rmc
        if (os.environ.get('RMC_ROW_CHECK') and getattr(self, 'row_info', None) is not None
                and not getattr(self, '_row_checked', False) and len(bank['w']) > 1000):
            self._row_checked = True
            self._row_check(bank, k, seed)
        self._flight_stats = None
        tw_ = getattr(self, 'twin', None)
        if len(bank['w']) == 0:
            self._bank_tally = np.zeros(rmc.field_n_regions())
            if tw_ is not None:
                tw_.P_B = tw_.A_B = 0.0
                tw_.B = np.zeros(rmc.field_n_regions())
            return self.empty()
        kz_ = crn.keyed() and 'key' in bank
        if kz_:
            n = len(bank['w'])        # every particle of the keyed comb flies once
        comp0_ = getattr(self, 'completion', None)
        if comp0_ is not None and int(getattr(self, 'comp_entries', 0) or 0) > 0:
            # separately resampled completion entries: the importance makes
            # every entry's |w| g equal (fixed before the flights, exact), and
            # the flights outside the region keep their expected number
            aw_ = np.abs(np.asarray(bank['w'], float))
            inA0_ = np.asarray(bank['E']) < comp0_[0]
            WA_, WR_ = float(aw_[inA0_].sum()), float(aw_[~inA0_].sum())
            nA_, nR_ = int(inA0_.sum()), int((~inA0_).sum())
            if WA_ > 0 and WR_ > 0 and nA_ > 0 and nR_ > 0:
                g_ = (WR_ / nR_) / (WA_ / nA_)
                rmc.set_completion(comp0_[0], g_)
                self.completion = comp0_ = (comp0_[0], g_)
                n = int(round(n * (WR_ + g_ * WA_) / WR_))
            self.info['comp_W'] = WA_
            self.info['comp_n'] = nA_
            self.info['comp_g'] = float(comp0_[1])
            self.info['comp_flights'] = n
        elif comp0_ is not None:
            # with the completion region's importance, keep the expected
            # number of flights outside it: n sum |w| g / sum |w|
            aw_ = np.abs(np.asarray(bank['w'], float))
            inA0_ = np.asarray(bank['E']) < comp0_[0]
            Wt_ = float(aw_.sum())
            if Wt_ > 0:
                n = int(round(n * float((aw_ * np.where(inA0_, comp0_[1], 1.0)).sum()) / Wt_))
            self.info['comp_W'] = float(aw_[inA0_].sum())
            self.info['comp_n'] = int(inA0_.sum())
            self.info['comp_flights'] = n
        bdiag = os.environ.get('RMC_BANK_DIAG')
        if bdiag:
            # bank composition: signed and absolute weight per (tag, field
            # region, energy bin), one row per generation (diagnostic only)
            nE_ = 60
            eb_ = np.clip(((np.log10(np.maximum(bank['E'], 1e-5)) + 5.0) / (np.log10(2e7) + 5.0) * nE_).astype(int), 0, nE_ - 1)
            rg_ = rmc.field_locate(bank['r'])
            R_ = rmc.field_n_regions()
            key_ = (np.asarray(bank['tag'], int) * R_ + rg_) * nE_ + eb_
            nb_ = 2 * R_ * nE_
            net_ = np.bincount(key_, weights=bank['w'], minlength=nb_)
            ab_ = np.bincount(key_, weights=np.abs(bank['w']), minlength=nb_)
            st_ = getattr(self, '_bdiag', None)
            if st_ is None:
                st_ = self._bdiag = dict(net=[], abs=[])
            st_['net'].append(net_.astype(np.float32))
            st_['abs'].append(ab_.astype(np.float32))
            ext_ = {}
            if 'age' in bank and 'org' in bank:
                # absolute weight by lineage age (generations since injection,
                # clipped at 199), origin code (0-7) and energy band
                bnd_ = np.searchsorted([1.0, 1e3, 1e5], bank['E'])
                ka_ = (np.clip(np.asarray(bank['org'], int), 0, 7) * 200 +
                       np.clip(np.asarray(bank['age'], int), 0, 199)) * 4 + bnd_
                st_.setdefault('age', []).append(np.bincount(ka_, weights=np.abs(bank['w']),
                                                             minlength=8 * 200 * 4).astype(np.float32))
                st_.setdefault('agenet', []).append(np.bincount(ka_, weights=bank['w'],
                                                                minlength=8 * 200 * 4).astype(np.float32))
                ext_ = dict(age=np.array(st_['age']), agenet=np.array(st_['agenet']))
            np.savez(bdiag, net=np.array(st_['net']), abs=np.array(st_['abs']), R=R_, nE=nE_, **ext_)
        if getattr(self, 'bank_sort', 'none') == 'region':
            # deterministic reordering before the systematic selection: every
            # array aligned with the bank is permuted together, and the
            # records the children keep refer to this order
            reg = rmc.field_locate(bank['r'])
            perm = np.lexsort((bank['E'], np.sign(bank['w']), reg))
            nb_ = len(bank['w'])
            bank = {key: (v[perm] if isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == nb_ else v)
                    for key, v in bank.items()}
        core = {key: bank[key] for key in ('r', 'u', 'E', 'w', 'tag')}
        twr_ = None
        if tw_ is not None and 'wt' in bank:
            # twin: the flights are drawn by the mixture magnitude, each
            # particle's two weights carried as ratios to it
            mm_ = np.abs(bank['w']) + np.abs(bank['wt'])
            mm_ = np.where(mm_ > 0, mm_, 1e-300)
            twr_ = (bank['w'] / mm_, bank['wt'] / mm_)
            core = dict(core)
            core['w'] = mm_
            rmc.set_twin(True, tw_.mat_idx, tw_.nuc_idx, tw_.dN, twr_[0], twr_[1])
            rmc.set_twin_nucs(tw_.nucs_idx, tw_.dNs)
        b = rmc.Bank(**core)
        if bdiag and 'age' in bank and os.environ.get('RMC_BANK_DIAG_P'):
            # expected one-flight production of every bank particle, summed by
            # (lineage age, energy band): which particles carry the per-
            # generation production noise (diagnostic only)
            ex_ = rmc.flight_expect(b, k, np.zeros((rmc.field_n_regions(), 1)), np.array([1e-5, 2e7]),
                                    seed=seed + 4242)
            bnd_ = np.searchsorted([1.0, 1e3, 1e5], bank['E'])
            ka_ = np.clip(np.asarray(bank['age'], int), 0, 63) * 4 + bnd_
            st_ = self._bdiag
            st_.setdefault('prod', []).append(np.bincount(ka_, weights=bank['w'] * ex_[:, 0], minlength=256))
            np.savez(bdiag, net=np.array(st_['net']), abs=np.array(st_['abs']), R=rmc.field_n_regions(), nE=60,
                     age=np.array(st_['age']), agenet=np.array(st_['agenet']), prod=np.array(st_['prod']))
        # bank control (patch 0095): the conditional expectation, given the incoming bank, of the
        # importance of the children its flights are about to produce, per table and pin, on
        # its own random stream; M(children) - this is an exactly zero-mean control variate
        smc_ = getattr(self, '_sm', None)
        self._sm_exp = None
        if smc_ is not None and smc_.get('control'):
            t_c = time.perf_counter()
            w_c = np.asarray(bank['w'], float)
            self._sm_exp = []
            if 'qmap' not in smc_:
                qm_ = -np.ones(rmc.field_n_regions(), np.int32)
                qm_[smc_['fuel']] = np.arange(len(smc_['fuel']))
                smc_['qmap'] = qm_
            for t_, tab_ in enumerate(smc_['tabs']):
                # table a also returns the flight's expected nu-fission tally per fuel region,
                # E[B_n | bank], so that the control can act on B + M(children) together
                r_c = rmc.flight_expect_multi(b, k, tab_, smc_['e'], J=smc_['J'], rr_tau=smc_['rr'][0],
                                              rr_p=smc_['rr'][1], seed=seed + 5151 + 7919 * t_,
                                              qmap=smc_['qmap'] if t_ == 0 else None)
                if t_ == 0:
                    ex_c, et_c = r_c
                    self._sm_exp_tally = (w_c[:, None] * et_c).sum(0).tolist()
                else:
                    ex_c = r_c
                self._sm_exp.append((w_c[:, None] * ex_c).sum(0).tolist())
            self._sm_exp_time = time.perf_counter() - t_c
            if os.environ.get('RMC_SM_ANTI'):
                self._sm_anti(b, bank, k, seed)
        self._vr_last = None
        if getattr(self, '_vr', None) is not None:
            self._vr_pass(b, bank, k, seed)
        ip = getattr(self, '_imp', None)
        self._imp_exp = None
        if ip is not None and ip.get('expect'):
            # expected-value pass of the importance control: sums over the
            # bank of w times (P, A, K_s h, K_f h, h) per unit-weight flight
            t_e = time.perf_counter()
            ex = rmc.flight_expect(b, k, ip['h'], ip['edges'], J=ip['J'], rr_tau=ip['rr_tau'],
                                   rr_p=ip['rr_p'], seed=seed + 977)
            ip['gen'] += 1
            self._k_imp = k
            if ip['learn'] and ip['gen'] <= ip['learn'] and 'fe' in ip:
                self._imp_learn(bank, ex)
            w_ = np.asarray(bank['w'], float)
            self._imp_exp = [float(v) for v in (w_[:, None] * ex).sum(0)] + \
                [float(v) for v in (np.abs(w_)[:, None] * np.abs(ex)).sum(0)] + \
                [time.perf_counter() - t_e]
        bsplit = os.environ.get('RMC_B_SPLIT')
        t_bs0 = time.perf_counter()
        if bsplit and 'age' in bank and 'org' in bank:
            # diagnostic: the bank's regional fission tally by lineage class
            # (origin of the fresh injection, then age), each class flown
            # alone on its own stream; the classes partition the bank
            org_ = np.asarray(bank['org'], int)
            age_ = np.asarray(bank['age'], int)
            cls_ = np.full(len(org_), 7)
            cls_[(age_ == 0) & (org_ == 5)] = 0
            cls_[(age_ == 0) & np.isin(org_, (1, 6))] = 1
            cls_[(age_ == 0) & np.isin(org_, (2, 3, 7, 8))] = 2
            cls_[age_ == 1] = 3
            cls_[(age_ >= 2) & (age_ <= 3)] = 4
            cls_[(age_ >= 4) & (age_ <= 7)] = 5
            cls_[age_ >= 8] = 6
            rows_c, rows_e = [], []
            R_ = rmc.field_n_regions()
            for c_ in range(8):
                m_ = cls_ == c_
                if not m_.any():
                    rows_c.append(np.zeros(R_)); rows_e.append(np.zeros(R_)); continue
                bc_ = rmc.Bank(**{key: np.ascontiguousarray(bank[key][m_]) for key in ('r', 'u', 'E', 'w', 'tag')})
                o_, s_, a_ = rmc.propagate_aux(bc_, int(m_.sum()), k, seed=seed + 31337 + c_, children=False)
                o_.free(); bc_.free()
                rows_c.append(np.asarray(a_['region_nu_fission'], float))
                rows_e.append(np.asarray(a_.get('region_nf_ev', a_['region_nu_fission']), float))
            st_ = getattr(self, '_bsplit', None)
            if st_ is None:
                st_ = self._bsplit = dict(coll=[], ev=[], W=[])
            st_['coll'].append(np.array(rows_c)); st_['ev'].append(np.array(rows_e))
            st_.setdefault('ff', []).append(np.asarray(getattr(self, '_ff_pending', None)
                                                       if getattr(self, '_ff_pending', None) is not None
                                                       else np.zeros(R_), float))
            st_['W'].append([float(np.abs(np.asarray(bank['w'])[cls_ == c_]).sum()) for c_ in range(8)])
            np.savez(bsplit, coll=np.array(st_['coll']), ev=np.array(st_['ev']), W=np.array(st_['W']),
                     ff=np.array(st_['ff']))
            self.info['bsplit_time'] = time.perf_counter() - t_bs0
        comp_ = getattr(self, 'completion', None)
        if self.grouped is not None:
            gid, goff, gmem = self.grouped.groups(bank, np.random.default_rng(seed + 2))
            if comp_ is not None:
                # entries of the analog completion region are no records: the
                # grouped kernel's flight counts assume |w|-proportional draws
                inA_ = np.asarray(bank['E']) < comp_[0]
                if inA_.any():
                    gid = gid.copy()
                    keep_ = ~inA_[gmem]
                    gid[inA_] = -1
                    gmem_ = gmem[keep_]
                    # regroup the remaining members in their order
                    n_g_ = (len(gmem_) + self.grouped.g - 1) // self.grouped.g
                    gid[gmem_] = np.arange(len(gmem_)) // self.grouped.g
                    goff = np.minimum(np.arange(n_g_ + 1) * self.grouped.g, len(gmem_)).astype(np.int64)
                    gmem = gmem_
            if comp_ is not None:
                # expected flights per record: n |w| g / sum |w| g
                gw_ = np.where(np.asarray(bank['E']) < comp_[0], comp_[1], 1.0)
                self.grouped.W_eff = float((np.abs(bank['w']) * gw_).sum())
        if getattr(self, 'ev_rb', 1) > 1:
            nb_ = len(bank['w'])
            mode_ = np.zeros(nb_, np.int8)
            if all(c_ in bank for c_ in ('xrw', 'rk', 'ru')):
                ana_ = np.asarray(bank['xrw']) == 0
                ru_ = np.ascontiguousarray(bank['ru'], dtype=float).reshape(nb_, 3)
                mode_[ana_ & (np.asarray(bank['rk']) == 0)] = 2
                mode_[ana_ & (np.asarray(bank['rk']) != 0) & (np.einsum('ij,ij->i', ru_, ru_) > 0.25)] = 1
            else:
                ru_ = np.zeros((nb_, 3))
            rmc.set_ev_rb(self.ev_rb, ru_, mode_)
            self.info['ev_rb'] = [int((mode_ == q_).sum()) for q_ in range(3)] + \
                [float(np.abs(bank['w'])[mode_ > 0].sum() / max(np.abs(bank['w']).sum(), 1e-300))]
        ffp_ = None
        if getattr(self, 'ff_cond', 0) and 'age' in bank and getattr(self, '_ff_pending', None) is not None:
            rmc.set_ff_skip((np.asarray(bank['age']) == 0).astype(np.int8))
            ffp_ = self._ff_pending
            self._ff_pending = None
        t_fl = time.perf_counter()
        if hasattr(rmc, 'set_flight_keys'):
            rmc.set_flight_keys(bank['key'] if kz_ else np.zeros(0, np.uint64))
        out, st, aux = rmc.propagate_aux(b, n, k, seed=seed,
                                         children=(self.regional is not None or
                                                   self.grouped is not None or
                                                   self.diag is not None or
                                                   self.exact2 is not None or
                                                   getattr(self, 'ock', None) is not None),
                                         history=bool(self.v.get('history')))
        arr = out.arrays()
        out.free()
        if ffp_ is not None:
            rmc.set_ff_skip(None)
            aux['region_nf_ev'] = np.asarray(aux['region_nf_ev'], float) + ffp_
            self.info['ff_cond'] = [float(np.sum(ffp_)), float(getattr(self, '_ff_time', 0.0))]
            self._ff_last = ffp_
        if twr_ is not None:
            fr_ = rmc.flight_records()
            trc_ = rmc.twin_records(rmc.field_n_regions())
            rmc.set_twin(False)
            m_ = len(bank['w'])
            dt_ = np.zeros(m_)
            dt_[fr_['parent']] = trc_['dt']
            par_ = aux['parent']
            lr_c = np.exp(-dt_[par_]) * tw_.rho_of(aux['nuclide'])
            wm_ = np.array(arr['w'], copy=True)
            arr['wm'] = np.abs(wm_)
            arr['w'] = wm_ * twr_[0][par_]
            arr['wt'] = wm_ * twr_[1][par_] * lr_c
            # collision estimates of both iterations from the flights' records
            # (each particle flies once with its mixture magnitude)
            wr_f = bank['w'][fr_['parent']]
            wt_f = bank['wt'][fr_['parent']] * np.exp(-trc_['dt'])
            # the collision outcome's loss beyond Sigma_a / Sigma_t (cutoff
            # kills, less the gain of multiplying scatterings), as the
            # unpaired flights book it in absorption - multiplied
            ex_ = rmc.twin_extra()
            assert len(ex_['x']) == len(fr_['parent']) == len(trc_['dt']), 'twin: record lengths'
            xt_ = ex_['x'] * tw_.rho_of(ex_['nuc'])
            self._twin_PA = (float((wr_f * fr_['p']).sum()), float((wr_f * (fr_['a'] + ex_['x'])).sum()))
            tw_.P_B, tw_.A_B = (float((wt_f * trc_['pt']).sum()),
                                float((wt_f * (trc_['at'] + xt_)).sum()))
            tw_.B = np.asarray(trc_['ev_t'], float)
            if rmc.responses_n() > 0:
                _, tw_.Bx = rmc.response_tallies(rmc.field_n_regions())
        w_an_ = np.array(arr['w'], copy=True)
        self._xrw_idx = []
        b.free()
        if kz_:
            arr['key'] = crn.child_keys(bank['key'], aux['parent'])
        if 'org' in bank and 'parent' in aux and len(aux['parent']) == len(arr['w']):
            par0 = aux['parent']
            arr['org'] = bank['org'][par0].astype(np.int8)
            arr['age'] = np.minimum(bank['age'][par0].astype(np.int32) + 1, 32000).astype(np.int16)
        fd = getattr(self, 'fd', None)
        if fd is not None:
            fd.gen += 1
            self.info['fd'] = fd.flights(bank, k)
            fd.region_rows.append(np.asarray(aux['region_nu_fission'], float).copy())
            lr_ = getattr(self, 'lr', None)
            fd.snapshot(bank, getattr(self, '_lr_out', None),
                        getattr(lr_, '_last_pts', None) if lr_ is not None else None)
        # Reweightings whose records' children are themselves reweighted are
        # not exact (the kernels assume the analog law of the intermediate
        # particle): with x2_alternate every reweighting runs on every other
        # generation only, so that each one's intermediates are analog
        self._canc_gen = getattr(self, '_canc_gen', 0) + 1
        _per = int(getattr(self, 'x2_period', 2) or 2)
        self._canc_active = (not getattr(self, 'x2_alternate', False)) or (self._canc_gen % _per == 1 % _per)
        if getattr(self, 'x2_bit', False):
            # per-lineage phase: every generation reweights the candidates
            # whose intermediates carry their analog weight (xin)
            self._canc_active = True
        if self.grouped is not None:
            if self._canc_active:
                arr, ginfo = self.grouped(bank, arr, aux, gid, goff, gmem, n, k)
                self.info['grouped'] = ginfo
            # The children's own records: elastic scattering keeps its
            # incident state, a fission birth is isotropic at its energy
            arr = canc.child_records(arr, aux)
        if os.environ.get('RMC_DIAG_KILL_ADDBACK_CHILDREN') and 'org' in arr:
            # diagnostic only (biased): the add-back's particles fly their
            # first flight and leave no children
            arr = dict(arr)
            arr['w'] = np.where((arr['org'] == 5) & (arr['age'] == 1), 0.0, arr['w'])
            self.info['diag_kill'] = int(((arr['org'] == 5) & (arr['age'] == 1)).sum())
        if os.environ.get('RMC_DIAG_ZERO_FISSION'):
            # diagnostic only (biased): drop the bank's fission children
            arr = dict(arr)
            arr['w'] = np.where(arr['tag'] == 1, 0.0, arr['w'])
        if self.exact2 is not None:
            arr = (self._two_collision_g(bank, arr, aux, seed) if self.exact2.get('general')
                   else self._two_collision(bank, arr, aux, seed))
        if getattr(self, 'ock', None) is not None and getattr(self, '_bank_placed', False):
            arr = self._one_collision(bank, arr, aux, seed)
        if self.exact2 is not None and getattr(self, 'lr', None) is not None:
            if 'lc' not in arr:
                arr = canc.with_records(arr)
            if self.lr.chunk_len > 0 and 'lc' in bank and self._canc_active:
                arr = self._lane_children(bank, arr, aux)
            if getattr(self, 'x1_placed', 0) and 'pk' in bank and getattr(self, '_canc_active', True):
                arr = self._placed_children(bank, arr, aux, seed)
        if self.exact2 is not None and getattr(self, 'lr', None) is not None and self.lr.chunk_len > 0:
            # this generation's lane groups become the next flight's records
            self._lane_groups_prev = self.lr.lane_groups
            self._lane_union_prev = getattr(self, '_lane_union_next', None)
        self._bank_tally = aux['region_nu_fission'] if self.nu else aux['region_fission']
        self._bank_tally_all = dict(coll=np.asarray(aux['region_nu_fission'], float))
        if 'region_nf_ev' in aux:
            # the completion region's flights are tallied by collisions over
            # their whole history (zero when the region is off)
            cpt_ = np.asarray(aux.get('region_nf_comp', 0.0), float)
            self._bank_tally_all.update(tl=np.asarray(aux['region_nf_tl'], float) + cpt_,
                                        ev=np.asarray(aux['region_nf_ev'], float) + cpt_)
            self.info['comp_nf'] = float(np.sum(cpt_))
            if rmc.responses_n() > 0:
                self._bank_tally_all['rx'] = rmc.response_tallies(rmc.field_n_regions())[0]
            if getattr(self, 'ev_rb', 1) > 1 and 'region_nf_ev0' in aux:
                self._bank_tally_all['ev0'] = np.asarray(aux['region_nf_ev0'], float)
            kind = getattr(self, 'bank_tally_kind', 'coll')
            if kind != 'coll' and self.nu:
                self._bank_tally = self._bank_tally_all[kind]
            if getattr(self, 'row_info', None) is not None:
                # per pin: n B_p plus the parts that are not tallied per pin
                # (conditioned first flight, completion: shared, unbiased per pin)
                R_ = rmc.field_n_regions()
                ev_p, x_p = rmc.pin_tallies(R_, rmc.responses_n())
                np_ = ev_p.shape[0]
                tot_ = np.asarray(self._bank_tally_all['ev'], float)
                self._bank_pin = np_ * ev_p + (tot_ - ev_p.sum(0))[None, :]
                self.info['row_B_sum_check'] = float(np.abs(self._bank_pin.mean(0) - tot_).sum() /
                                                     max(np.abs(tot_).sum(), 1e-300))
                self._bank_pin_x = np_ * x_p if x_p is not None else None
        if self.diag is not None:
            self.diag.children(arr, aux, time.perf_counter() - t_fl)
        if self.v.get('band') and self.v.get('history') and self.netting is not None:
            # Net the fission births (tag f bins; no low term, no bracket)
            arr, ninfo = self.netting(arr, (0.0, 0.0), seed + 5)
            self.info['births'] = ninfo
        self.info['flights'] = st
        self._flight_stats = st
        if twr_ is not None:
            self._flight_stats = dict(st, nu_fission=self._twin_PA[0], absorption=self._twin_PA[1], multiplied=0.0)
        if self.regional is not None:
            arr, info = self.regional(bank, arr, aux, np.random.default_rng(seed + 1))
            self.info['regional'] = info
        if getattr(self, 'x1_births', False) and len(arr['w']) == len(w_an_):
            # children that keep their analog weight (a fission birth's weight
            # then does not depend on its sampled energy, as the one-collision
            # kernel's emission law for births requires)
            arr = dict(arr)
            f_ = arr['w'] != w_an_
            for c_ in self._xrw_idx:
                f_[c_] = True
            arr['xan'] = (~f_).astype(np.int8)
        if getattr(self, 'ev_rb', 1) > 1:
            # analog flight children (weight independent of their direction)
            arr = dict(arr)
            if len(arr['w']) == len(w_an_):
                f_ = arr['w'] != w_an_
                for c_ in self._xrw_idx:
                    f_[c_] = True
            else:
                f_ = np.ones(len(arr['w']), bool)
            arr['xrw'] = f_.astype(np.int8)
        self._w_an_last = w_an_ if len(arr['w']) == len(w_an_) else None
        # response atlas (patch 0102): the children with their analog and final weights
        rwd_ = os.environ.get('RMC_RW_DUMP')
        if rwd_ and str(getattr(self, '_gen_n', -1)) in os.environ.get('RMC_RW_DUMP_GENS', '').split(','):
            same_ = len(arr['w']) == len(w_an_)
            np.savez(f'{rwd_}_{self._gen_n:03d}.npz', r=np.asarray(arr['r']), u=np.asarray(arr['u']),
                     E=np.asarray(arr['E']), w=np.asarray(arr['w']), tag=np.asarray(arr['tag']),
                     w_an=w_an_ if same_ else np.zeros(0), same=same_, active=bool(self._canc_active),
                     bank_r=np.asarray(bank['r']), bank_u=np.asarray(bank['u']), bank_E=np.asarray(bank['E']),
                     bank_w=np.asarray(bank['w']), parent=np.asarray(aux['parent']) if 'parent' in aux else np.zeros(0))
        return arr

    def _lane_children(self, bank, arr, aux):
        """Exact grouped cancellation of the elastic children of long-ray
        points against the lane chunks that drew them (rmc.lane_sums; the
        previous generation's lanes are in lane store slot 1), with image
        labels."""
        rmc = self.rmc
        union = int(getattr(self, 'lane_union', 0) or 0)
        G = getattr(self, '_lane_union_prev' if union else '_lane_groups_prev', None)
        info = dict()
        par = aux['parent']
        d_max, E_min = self.x2_d_max, 1e-5
        cand = np.flatnonzero((bank['lc'][par] >= 0) & (aux['mt'] == 2) & (aux['E_in'] > E_min) &
                              (aux['path'] < d_max) & (arr['tag'] == 0))
        info.update(candidates=int(cand.size), W_cand_before=float(np.abs(arr['w'][cand]).sum()),
                    W_points_children=float(np.abs(arr['w'][bank['lc'][par] >= 0]).sum()))
        if G is None or cand.size == 0:
            self.info['lane'] = info
            return arr
        t0 = time.perf_counter()
        g = G['gid'][bank['lc'][par[cand]]]
        off_g, mem_g = G['offset'], G['members']
        sizes = off_g[g + 1] - off_g[g]
        coff = np.r_[0, np.cumsum(sizes)].astype(np.int64)
        cmem = np.concatenate([mem_g[off_g[x]:off_g[x + 1]] for x in g]).astype(np.int64)
        regc = rmc.field_locate(arr['r'][cand])
        yl = bank['r'][par[cand]] + aux['path'][cand][:, None] * bank['u'][par[cand]]
        getattr(self, '_xrw_idx', []).append(np.array(cand, copy=True))
        num, den = rmc.lane_sums(arr['r'][cand], arr['E'][cand], arr['u'][cand], bank['ln'][par[cand]],
                                 aux['nuclide'][cand], regc, coff, cmem, 1, d_max, E_min, y_image=yl)
        P = getattr(self, '_x2prev_used', None) if union else None
        if P is not None and 'offset' in P:
            # union groups: the previous bank's flights in the same group are
            # records of these candidates too (two-collision kernel)
            s2 = P['offset'][g + 1] - P['offset'][g]
            coff2 = np.r_[0, np.cumsum(s2)].astype(np.int64)
            if coff2[-1] > 0:
                cmem2 = np.concatenate([P['members'][P['offset'][x]:P['offset'][x + 1]] for x in g]).astype(np.int64)
                rmc.two_collision_set_labels(yl)
                n2, d2 = rmc.two_collision_sums_g(arr['r'][cand], arr['E'][cand], arr['u'][cand],
                                                  bank['ln'][par[cand]], aux['nuclide'][cand], regc, coff2,
                                                  cmem2, P['rec'], self.x2_s_max, d_max, E_min)
                rmc.two_collision_set_labels(None)
                info.update(union_bank_den=float(d2.sum()), union_lane_den=float(den.sum()),
                            union_bank_pairs=int(coff2[-1]))
                num = num + n2
                den = den + d2
        ok = den > 0
        w = arr['w'].copy()
        w[cand[ok]] = np.abs(w[cand[ok]]) * num[ok] / den[ok]
        if True:
            # in-situ gate: the net change of the candidates' signed weight
            dE = np.floor(np.log10(np.maximum(arr['E'][cand], 1e-6))).astype(int) + 6
            info['u_diff'] = float((w[cand] - arr['w'][cand]).sum())
            info['u_diff_E'] = np.bincount(np.clip(dE, 0, 14), weights=w[cand] - arr['w'][cand],
                                           minlength=15).tolist()
        info.update(reweighted=int(ok.sum()), missed=int((~ok).sum()),
                    W_cand_after=float(np.abs(w[cand]).sum()), time=time.perf_counter() - t0)
        self.info['lane'] = info
        out = dict(arr)
        out['w'] = w
        return out

    def _placed_children(self, bank, arr, aux, seed):
        """Exact grouped one-collision cancellation of the elastic children of
        placed (T3, T4) particles: each parent's law is known given its site
        (flat in [pElo, pEhi), isotropic), so its children have a density
        (rmc.ock_sums), with image labels."""
        rmc = self.rmc
        info = dict()
        par = aux['parent']
        n = len(bank['w'])
        # with an analog completion region below E_c, flights there are drawn
        # with importance: members and candidates stay above E_c
        E_c = float((getattr(self, 'completion', None) or (0.0, 1.0))[0])
        d_max, E_min = self.x2_d_max, max(1e-5, E_c)
        memb = (bank['pk'] == 1) & (bank['pElo'] >= E_c)
        law_ = getattr(getattr(self, 'lr', None), 'iid_law', None)
        iid = np.zeros(n, bool)
        if law_ is not None and getattr(self, 'x1_births', False):
            # placed fission particles with their region's table law (pk 2):
            # the table of the generation that placed them (this bank's)
            iid = bank['pk'] == 2
            memb |= iid
        born = np.zeros(n, bool)
        if getattr(self, 'x1_births', False) and 'rn' in bank:
            # fission births with their analog weight are smooth parents: a
            # fixed site, isotropic, energy law chi(E | E_in) of the fissioning
            # nuclide (rk 0 with the nuclide and incident energy recorded)
            born = (bank['rk'] == 0) & (bank['rn'] >= 0) & (bank['pk'] == 0) & (bank['E'] >= E_min)
            if 'xan' in bank:
                born &= bank['xan'] == 1
            memb |= born
        pl = np.flatnonzero(memb)
        cand = np.flatnonzero(memb[par] & (aux['mt'] == 2) & (aux['E_in'] > E_min) &
                              (aux['path'] < d_max) & (arr['tag'] == 0))
        info.update(candidates=int(cand.size), W_cand_before=float(np.abs(arr['w'][cand]).sum()),
                    W_placed_children=float(np.abs(arr['w'][bank['pk'][par] == 1]).sum()),
                    births=int(born.sum()), W_births=float(np.abs(bank['w'][born]).sum()),
                    cand_births=int(born[par[cand]].sum()),
                    W_cand_births_before=float(np.abs(arr['w'][cand[born[par[cand]]]]).sum()))
        if cand.size == 0:
            self.info['placed'] = info
            return arr
        t0 = time.perf_counter()
        reg = np.maximum(rmc.field_locate(bank['r']), 0)
        rg = np.random.default_rng(seed + 77)
        # sort keys must not depend on a smooth parent's own sampled energy:
        # placed particles by their bin, births by an independent draw
        # (lognormal about 1.5 MeV on the same decade scale)
        key = np.floor(np.log10(np.maximum(bank['pElo'], 1e-6)) * 10)
        nbn = int(born.sum())
        if nbn:
            key = key.copy()
            key[born] = np.floor((np.log10(1.5e6) + 0.35 * rg.standard_normal(nbn)) * 10)
        if iid.any():
            key = key.copy()
            key[iid] = np.floor((np.log10(1.5e6) + 0.35 * rg.standard_normal(int(iid.sum()))) * 10)
        order = pl[np.lexsort((rg.random(pl.size), reg[pl], key[pl]))]
        G = self.x1_placed
        gid = np.full(n, -1, np.int64)
        gid[order] = np.arange(order.size) // G
        n_g = (order.size + G - 1) // G
        offs = np.minimum(np.arange(n_g + 1) * G, order.size).astype(np.int64)
        g = gid[par[cand]]
        sizes = offs[g + 1] - offs[g]
        coff = np.r_[0, np.cumsum(sizes)].astype(np.int64)
        cmem = np.concatenate([order[offs[x]:offs[x + 1]] for x in g]).astype(np.int64)
        lw = dict(r=bank['r'], w=np.where(iid, np.abs(bank['w']), bank['w']),
                  E_lo=np.where(born, 0.0, bank['pElo']), E_hi=np.where(born, 3e7, bank['pEhi']),
                  table=np.where(born, -2, np.where(iid, 1, -1)).astype(np.int32), region=reg,
                  imu=np.full(n, -1, np.int32), iph=np.zeros(n, np.int32),
                  E_f=np.where(born, bank['rE'], 0.0), nuc_f=np.where(born, bank['rn'], -1).astype(np.int32))
        dens_, grid_ = np.zeros(1), None
        if iid.any():
            # the signed table law, on the placement grid (table index 1)
            D_ = law_['dens']
            if D_.shape[0] != rmc.field_n_regions():
                raise RuntimeError('pk 2 law: rows are not field regions')
            dens_ = np.stack([np.zeros_like(D_), D_]).astype(float)
            grid_ = law_['edges']
        regc = rmc.field_locate(arr['r'][cand])
        yl = bank['r'][par[cand]] + aux['path'][cand][:, None] * bank['u'][par[cand]]
        rmc.two_collision_set_labels(yl)
        try:
            num, den = rmc.ock_sums(arr['r'][cand], arr['E'][cand], arr['u'][cand], aux['nuclide'][cand],
                                    regc, coff, cmem, lw, 1, 1, dens_, d_max, E_min, grid=grid_)
        finally:
            rmc.two_collision_set_labels(None)
        ok = den > 0
        w = arr['w'].copy()
        w[cand[ok]] = np.abs(w[cand[ok]]) * num[ok] / den[ok]
        info.update(reweighted=int(ok.sum()), missed=int((~ok).sum()),
                    W_cand_after=float(np.abs(w[cand]).sum()), time=time.perf_counter() - t0,
                    W_cand_births_after=float(np.abs(w[cand[born[par[cand]]]]).sum()))
        self.info['placed'] = info
        if os.environ.get('RMC_X1_LOG'):
            print('    x1: births %d W_births %.3f W_placed_ch %.3f cand %d W_cand %.3f -> %.3f (births %.3f -> %.3f)' %
                  (info['births'], info['W_births'], info['W_placed_children'], info['candidates'],
                   info['W_cand_before'], info['W_cand_after'], info['W_cand_births_before'],
                   info['W_cand_births_after']), flush=True)
        out = dict(arr)
        out['w'] = w
        return out

    def _one_collision(self, bank, arr, aux, seed):
        """Exact grouped cancellation of the elastic children of a bank that
        the netting has just placed (exact_ock.py): every parent has a known
        smooth law given its site."""
        import exact_ock as xo
        rmc = self.rmc
        if self._ock_dens is None:
            self._ock_dens = xo.density_table(self.rep)
        par = xo.laws(self.rep, rmc, bank)
        gid, off, mem = xo.make_groups(self.rep, rmc, par, self.ock, np.random.default_rng(seed + 3))
        t0 = time.perf_counter()
        w, elig, info = xo.grouped_weights(rmc, self.rep, par, self._ock_dens, arr, aux, gid, off, mem,
                                           self.ock_dmax)
        info['time'] = time.perf_counter() - t0
        self.info['ock'] = info
        out = dict(arr)
        out['w'] = w
        return out

    def _two_collision_g(self, bank, arr, aux, seed):
        """General two-collision grouping (any nuclides and materials, all
        energies): every elastic grandchild whose two flights are shorter
        than s_max and d_max is reweighted over its grandparent's group."""
        rmc = self.rmc
        s_max, d_max, E_min = self.x2_s_max, self.x2_d_max, 1e-5
        par = aux['parent']
        el = (aux['mt'] == 2) & (aux['E_in'] > E_min) & (arr['tag'] == 0)
        info = dict(children=int(len(arr['w'])), W_children=float(np.abs(arr['w']).sum()))
        prev = self._x2prev
        self._x2prev_used = prev
        union = int(getattr(self, 'lane_union', 0) or 0)
        w = arr['w'].copy()
        xel = bank['xel'] if 'xel' in bank else np.zeros(len(bank['w']), np.int8)
        xg = bank['xg'] if 'xg' in bank else np.full(len(bank['w']), -1)
        xn = bank['xn'] if 'xn' in bank else np.full(len(bank['w']), -1)
        bit = bool(getattr(self, 'x2_bit', False))
        xin = bank['xin'] if 'xin' in bank else np.ones(len(bank['w']), np.int8)
        # bank entries whose children are reweighted this generation: born
        # elastically within s_max of a record that was not itself a parent
        # of reweighted children (so that they carry their analog weight)
        ep = (xel == 1) & (xg >= 0) & ((xin == 1) if bit else True)
        cand = np.flatnonzero(el & (aux['path'] < d_max) & ep[par])
        if getattr(self, 'x2_skip_same', False) and prev is not None and 'same' in prev and len(cand):
            keep = ~prev['same'][xg[par[cand]]]
            info['skipped_same_sign'] = int((~keep).sum())
            info['W_skipped_same_sign'] = float(np.abs(w[cand[~keep]]).sum())
            cand = cand[keep]
        info.update(candidates=int(len(cand)), W_cand_before=float(np.abs(w[cand]).sum()))
        # where the ineligible weight is: children of parents without a
        # grandparent record, and of parents with one (own flight or reaction)
        pe = (xel[par] == 1) & (xg[par] >= 0)
        aw = np.abs(w)
        info.update(W_parent_no_record=float(aw[~pe].sum()), W_parent_record=float(aw[pe].sum()),
                    W_parent_record_el=float(aw[pe & el].sum()),
                    W_bank_no_record=float(np.abs(bank['w'][~((xel == 1) & (xg >= 0))]).sum()),
                    W_bank=float(np.abs(bank['w']).sum()))
        t0 = time.perf_counter()
        pool = getattr(self, 'xpool', None)
        if pool is not None:
            if prev is not None and len(cand):
                pool.set_bank(cand, arr['r'][cand], arr['E'][cand], arr['u'][cand], xn[par[cand]],
                              aux['nuclide'][cand], xg[par[cand]], prev['rec'])
            self._x2prev = dict(rec=dict(r=bank['r'], u=bank['u'], E=bank['E'], w=bank['w']))
            self._n_children = len(arr['w'])
            out = dict(arr)
            if 'xg' not in out:
                out = canc.with_records(out)
            out['xg'] = par.astype(out['xg'].dtype)        # grandparent index, next generation
            out['xel'] = (el & (aux['path'] < s_max)).astype(np.int8)
            out['xn'] = aux['nuclide'].astype(np.int32)
            self.info['exact2'] = info
            return out
        if not getattr(self, '_canc_active', True):
            # every other generation only: the intermediates of the next
            # generation's candidates are then never reweighted themselves
            cand = cand[:0]
            ep = np.zeros_like(ep)
            info['alternate_skip'] = 1
        if bit:
            info['ep_share'] = float(np.abs(bank['w'][ep]).sum() / max(np.abs(bank['w']).sum(), 1e-300))
        if prev is not None and len(cand):
            q = xg[par[cand]]
            sizes = prev['offset'][q + 1] - prev['offset'][q]
            coff = np.r_[0, np.cumsum(sizes)].astype(np.int64)
            cmem = prev['members'][np.repeat(prev['offset'][q] - coff[:-1], sizes) + np.arange(coff[-1])]
            regc = rmc.field_locate(arr['r'][cand])
            yl = None
            if getattr(self, 'x2_label', False) or union:
                # each candidate carries the image of its own second flight
                # (the parent's start plus its flight, unfolded): densities
                # are evaluated jointly in (state, image), one image per pair
                yl = bank['r'][par[cand]] + aux['path'][cand][:, None] * bank['u'][par[cand]]
                rmc.two_collision_set_labels(yl)
            dump = os.environ.get('RMC_X2_DUMP')
            self._x2_gen = getattr(self, '_x2_gen', 0) + 1
            if dump and self._x2_gen == int(os.environ.get('RMC_X2_DUMP_GEN', '45')):
                np.savez(dump, y=arr['r'][cand], E2=arr['E'][cand], u2=arr['u'][cand], nuc1=xn[par[cand]],
                         nuc2=aux['nuclide'][cand], regc=regc, coff=coff, cmem=cmem,
                         rr=prev['rec']['r'], ru=prev['rec']['u'], rE=prev['rec']['E'], rw=prev['rec']['w'],
                         s_max=s_max, d_max=d_max, E_min=E_min,
                         yl=(yl if getattr(self, 'x2_label', False) else np.zeros((0, 3))),
                         w=arr['w'][cand], q=q, rreg=rmc.field_locate(prev['rec']['r']),
                         gp=(bank['xr'][par[cand]] if 'xr' in bank else np.full(len(cand), -1)),
                         offset=prev['offset'], members=prev['members'])
            getattr(self, '_xrw_idx', []).append(np.array(cand, copy=True))
            tw_ = getattr(self, 'twin', None)
            if tw_ is not None and 'wt' in arr and 'm' in prev['rec']:
                # twin: reference and twin signed densities over the records'
                # mixture-magnitude density (the law the candidates were drawn
                # from); the twin's with its composition and twin weights
                args_ = (arr['r'][cand], arr['E'][cand], arr['u'][cand], xn[par[cand]], aux['nuclide'][cand],
                         regc, coff, cmem)
                num, _ = rmc.two_collision_sums_g(*args_, prev['rec'], s_max, d_max, E_min)
                _, den = rmc.two_collision_sums_g(*args_, dict(prev['rec'], w=prev['rec']['m']), s_max, d_max,
                                                  E_min)
                tw_.to_t()
                try:
                    num_t, _ = rmc.two_collision_sums_g(*args_, dict(prev['rec'], w=prev['rec']['wt']), s_max,
                                                        d_max, E_min)
                finally:
                    tw_.to_r()
                okt_ = den > 0
                wt_new = arr['wt'].copy()
                wt_new[cand[okt_]] = arr['wm'][cand[okt_]] * num_t[okt_] / den[okt_]
                arr = dict(arr)
                arr['wt'] = wt_new
                w[cand] = np.sign(num) * arr['wm'][cand]      # so that |w| num / den below is wm num / den
            else:
                num, den = rmc.two_collision_sums_g(arr['r'][cand], arr['E'][cand], arr['u'][cand],
                                                    xn[par[cand]], aux['nuclide'][cand], regc, coff, cmem,
                                                    prev['rec'], s_max, d_max, E_min)
            rmc.two_collision_set_labels(None)
            U = getattr(self, '_lane_union_prev', None) if union else None
            if U is not None:
                # union groups: the lane chunks of the same group are records of
                # these candidates too (lane store slot 1, the previous lanes)
                s2 = U['offset'][q + 1] - U['offset'][q]
                coff2 = np.r_[0, np.cumsum(s2)].astype(np.int64)
                cmem2 = (np.concatenate([U['members'][U['offset'][x]:U['offset'][x + 1]] for x in q])
                         if coff2[-1] > 0 else np.zeros(0, np.int64)).astype(np.int64)
                n2, d2 = rmc.lane_sums(arr['r'][cand], arr['E'][cand], arr['u'][cand], xn[par[cand]],
                                       aux['nuclide'][cand], regc, coff2, cmem2, 1, d_max, E_min, y_image=yl)
                info.update(union_lane_den=float(d2.sum()), union_bank_den=float(den.sum()),
                            union_lane_pairs=int(coff2[-1]))
                num = num + n2
                den = den + d2
            if 'g' in bank:
                den = den / bank['g'][par[cand]]          # the candidate's own selection (importance of its parent); den holds the group's
            ok = den > 0
            w[cand[ok]] = np.abs(w[cand[ok]]) * num[ok] / den[ok]
            if True:
                # in-situ gate: the net change of the candidates' signed weight
                dE = np.floor(np.log10(np.maximum(arr['E'][cand], 1e-6))).astype(int) + 6
                info['u_diff'] = float((w[cand] - arr['w'][cand]).sum())
                info['u_diff_E'] = np.bincount(np.clip(dE, 0, 14), weights=w[cand] - arr['w'][cand],
                                               minlength=15).tolist()
            info.update(reweighted=int(ok.sum()), missed=int((~ok).sum()))
            if getattr(self, 'fd', None) is not None:
                info['grp_stats'] = self.fd.groups(prev, q, arr['w'][cand], w[cand], arr['r'][cand],
                                                arr['E'][cand])
        info['time'] = time.perf_counter() - t0
        info['W_cand_after'] = float(np.abs(w[cand]).sum())
        out = dict(arr)
        out['w'] = w
        # groups of this bank (grandparents of the next generation's candidates)
        rng = np.random.default_rng(seed + 31)
        import row as rowmod
        reg = rowmod.region_key(rmc, bank['r'])       # per pin in the row
        n = len(bank['w'])
        ekey = np.floor(np.log10(np.maximum(bank['E'], 1e-6)) * getattr(self, 'x2_per_decade', 2))
        if getattr(self, 'x2_sign_balance', False):
            # sign-aware groups: within each (energy key, FSR) stratum the
            # records of each sign are put in random order and keyed by their
            # cumulative |w| fraction within that sign, so that the merged
            # order interleaves the signs by mass and every group of G holds
            # positive and negative weight in the stratum's proportion
            sid = np.unique(np.column_stack([ekey, reg]), axis=0, return_inverse=True)[1].ravel()
            neg = (bank['w'] < 0).astype(np.int64)
            o2 = np.lexsort((rng.random(n), neg, sid))
            seg = sid[o2] * 2 + neg[o2]
            aw2 = np.abs(bank['w'][o2])
            cs = np.cumsum(aw2)
            start = np.r_[0, np.flatnonzero(np.diff(seg)) + 1]
            seg_id = np.repeat(np.arange(len(start)), np.diff(np.r_[start, n]))
            base = np.r_[0.0, cs][start][seg_id]
            tot = np.add.reduceat(aw2, start)[seg_id]
            frac = np.empty(n)
            frac[o2] = (cs - base - 0.5 * aw2) / np.maximum(tot, 1e-300)
            order = np.lexsort((frac, sid))
            info['sign_balance'] = True
        elif getattr(self, 'x2_order', 'zone') == 'fsr':
            order = np.lexsort((rng.random(n), reg, ekey))     # energy, then FSR
        elif self.x2_order == 'curve':
            # energy, then the position along a space-filling curve: groups are compact blocks, not strips of mesh cells
            order = np.lexsort((curve(bank['r'][:, :2], getattr(self, 'x2_box', None)), ekey))
        elif self.x2_order == 'fsrdir':
            # energy, then FSR, then direction: azimuthal sector and polar
            # cosine, so that a group's records fly in similar directions and
            # their grandchildren's densities overlap more
            nb = int(getattr(self, 'x2_dir_bins', 8))
            az = np.floor((np.arctan2(bank['u'][:, 1], bank['u'][:, 0]) + np.pi) / (2 * np.pi) * nb)
            order = np.lexsort((bank['u'][:, 2], np.minimum(az, nb - 1), reg, ekey))
        else:
            order = np.lexsort((rng.random(n), np.round(bank['r'][:, 1], 2), np.round(bank['r'][:, 0], 2),
                                self.rep.zone[reg], ekey))
        G = self.x2_group
        if crn.keyed() and 'key' in bank:
            # keyed buckets within (energy key, FSR) strata: a record's group
            # does not move when other records appear or vanish
            gid, off, order = crn.groups(ekey.astype(np.int64) * 1000003 + reg, bank['key'], G)
            n_g = len(off) - 1
        else:
            gid = np.empty(n, dtype=np.int64)
            gid[order] = np.arange(n) // G
            n_g = (n + G - 1) // G
            off = np.minimum(np.arange(n_g + 1) * G, n).astype(np.int64)
        LG = getattr(getattr(self, 'lr', None), 'lane_groups', None) if union else None
        self._lane_union_next = None
        if LG is not None and 'E' in LG:
            # union groups of this bank's flights and this generation's lane
            # chunks (both are the line records of the next flight's
            # candidates), by energy key and FSR
            nc = len(LG['E'])
            ek_c = np.floor(np.log10(np.maximum(LG['E'], 1e-6)) * getattr(self, 'x2_per_decade', 2))
            kE = np.r_[ekey, ek_c]
            kR = np.r_[reg, np.maximum(LG['region'], 0)]
            o = np.lexsort((rng.random(n + nc), kR, kE))
            ug = np.empty(n + nc, dtype=np.int64)
            ug[o] = np.arange(n + nc) // union
            n_g = int(ug.max()) + 1
            mb = o[o < n]
            mc = o[o >= n] - n
            off = np.searchsorted(ug[mb], np.arange(n_g + 1)).astype(np.int64)
            offc = np.searchsorted(ug[mc + n], np.arange(n_g + 1)).astype(np.int64)
            order = mb
            gid = ug[:n]
            self._lane_union_next = dict(gid=ug[n:], offset=offc, members=mc.astype(np.int64))
            info['union_groups'] = n_g
            info['union_bank_share'] = float(n / (n + nc))
        # sign structure of the groups: a group whose records all have one
        # sign removes no absolute weight in expectation (the mixture
        # reweighting preserves E sum |w| there), so its candidates can be
        # skipped exactly (the decision uses the records only)
        ws = bank['w'][order]
        if self._lane_union_next is not None:
            ws = np.r_[ws, 0.0]
        gpos = np.maximum.reduceat(ws, np.minimum(off[:-1], len(ws) - 1)) > 0
        gneg = np.minimum.reduceat(ws, off[:-1]) < 0
        same = ~(gpos & gneg)
        aw_g = np.add.reduceat(np.abs(ws), off[:-1])
        wp_g = np.add.reduceat(np.maximum(ws, 0.0), off[:-1])
        info['minority_share'] = float(np.minimum(wp_g, aw_g - wp_g).sum() / max(aw_g.sum(), 1e-300))
        info.update(groups=int(n_g), groups_same_sign=int(same.sum()),
                    W_same_sign_share=float(aw_g[same].sum() / max(aw_g.sum(), 1e-300)))
        # records whose children were reweighted this generation carry no
        # analog intermediates: they leave the next generation's sums
        w_rec = np.where(ep, 0.0, bank['w']) if bit else bank['w']
        self._x2prev = dict(rec=dict(r=bank['r'], u=bank['u'], E=bank['E'], w=w_rec),
                            offset=off, members=order.astype(np.int64), same=same)
        if 'wt' in bank and getattr(self, 'twin', None) is not None:
            self._x2prev['rec']['wt'] = bank['wt']
            self._x2prev['rec']['m'] = np.abs(bank['w']) + np.abs(bank['wt'])
        if 'xg' not in out:
            out = canc.with_records(out)
        if bit:
            xin_c = (~ep[par]).astype(np.int8)
            g_ = getattr(self, 'grouped', None)
            if g_ is not None and getattr(g_, 'last_rw', None) is not None:
                xin_c[g_.last_rw] = 0          # births reweighted this generation
            out['xin'] = xin_c
        out['xg'] = gid[par]
        if os.environ.get('RMC_X2_DUMP'):
            out['xr'] = par.astype(np.int64)    # the record index (dumps only)
        out['xel'] = (el & (aux['path'] < s_max)).astype(np.int8)
        out['xn'] = aux['nuclide'].astype(np.int32)
        self.info['exact2'] = info
        return out

    def _two_collision(self, bank, arr, aux, seed):
        """Grouped two-collision weights of the elastic grandchildren
        (children of entries born by an eligible first collision), then the
        grouping of this bank for the next generation."""
        import exact_scatter as ex
        rmc, gi = self.rmc, self.exact2
        s_max, d_max = self.x2_s_max, self.x2_d_max
        par = aux['parent']
        reg = rmc.field_locate(arr['r'])
        in_mod = (reg >= 0) & gi['region_is_mod'][np.maximum(reg, 0)]
        el = ((aux['mt'] == 2) & (aux['nuclide'] == gi['nuc']) & in_mod &
              (aux['E_in'] > ex.E_STATIONARY) & (arr['E'] > ex.E_STATIONARY))
        info = dict(children=int(len(arr['w'])), W_children=float(np.abs(arr['w']).sum()))
        prev = self._x2prev
        w = arr['w'].copy()
        cand = np.flatnonzero(el & (aux['path'] < d_max) & (bank['xel'][par] == 1) &
                              (bank['xg'][par] >= 0))
        info.update(candidates=int(len(cand)), W_cand_before=float(np.abs(w[cand]).sum()))
        if prev is not None and len(cand):
            q = bank['xg'][par[cand]]
            sizes = prev['offset'][q + 1] - prev['offset'][q]
            coff = np.r_[0, np.cumsum(sizes)].astype(np.int64)
            cmem = np.concatenate([prev['members'][prev['offset'][x]:prev['offset'][x + 1]] for x in q])
            num, den = rmc.two_collision_sums(arr['r'][cand], arr['E'][cand], arr['u'][cand], coff, cmem,
                                              prev['rec'], gi['nuc'], gi['mat'], s_max, d_max,
                                              ex.E_STATIONARY)
            ok = den > 0
            w[cand[ok]] = np.abs(w[cand[ok]]) * num[ok] / den[ok]
            info.update(reweighted=int(ok.sum()), missed=int((~ok).sum()))
        info['W_cand_after'] = float(np.abs(w[cand]).sum())
        out = dict(arr)
        out['w'] = w
        # grouping of this bank: graphite entries above twice the threshold
        breg = rmc.field_locate(bank['r'])
        memb = (breg >= 0) & gi['region_is_mod'][np.maximum(breg, 0)] & (bank['E'] > 2 * ex.E_STATIONARY)
        gid, off, mem = ex.make_groups(rmc, self.rep, bank, memb, size=self.x2_group,
                                       rng=np.random.default_rng(seed + 31))
        self._x2prev = dict(rec=dict(r=bank['r'], u=bank['u'], E=bank['E'], w=bank['w']),
                            offset=off, members=mem)
        if 'xg' not in out:
            out = canc.with_records(out)
        out['xg'] = gid[par]
        out['xel'] = (el & (aux['path'] < s_max) & (gid[par] >= 0)).astype(np.int8)
        info.update(members=int(memb.sum()), W_members=float(np.abs(bank['w'][memb]).sum()),
                    first_eligible=int(out['xel'].sum()))
        self.info['exact2'] = info
        return out

    def cancel(self, cand, b, seed):
        info = dict(self.info)
        self.info = {}
        pool = getattr(self, 'xpool', None)
        if pool is not None and pool.points is not None:
            n8 = len(pool.points['w'])
            nc = getattr(self, '_n_children', 0) if pool.bank is not None else 0
            w = cand['w'].copy()
            wp = w[:n8].copy()
            wc = w[len(w) - nc:].copy() if nc else np.zeros(0)
            pinfo = pool.apply(wp, wc, seed + 41)
            w[:n8] = wp
            if nc:
                w[len(w) - nc:] = wc
            cand = dict(cand)
            cand['w'] = w
            info['pool'] = pinfo
        self._n_cancel = getattr(self, '_n_cancel', -1) + 1
        if self.v.get('frozen'):
            out, ninfo = self.netting(cand, (0.0, 0.0), seed)
            info['netting'] = ninfo
            return out, info
        if self.v.get('tandem'):
            # the sweep's u becomes the field: the candidate's retained part
            import tandem as tdm
            self.tandem.swap()
            tdm.refresh_representation(self.rmc, self.rep)
            out, ninfo = self.netting(cand, (0.0, 0.0), seed)
            info['netting'] = ninfo
            info['tandem_cost'] = dict(self.tandem.cost)
            return out, info
        if self.netting is None or self._n_cancel % self.net_every != 0:
            self._bank_placed = False
            return cand, info or None
        self._bank_placed = True
        if self.v.get('band') and self.v.get('history'):
            if not self.v.get('net_injection'):
                return cand, info or None
            out, ninfo = self.netting(cand, (0.0, 0.0), seed)
            info['netting'] = ninfo
            return out, info
        # Low term per bin only for tags whose records carry none
        bl = tuple(b[i] if t in self.low_exact else 0.0 for i, t in enumerate('sf'))
        extra = self._forward_residual()
        if self.diag is not None:
            self.diag.pre_cancel(cand, extra)
        out, ninfo = self.netting(cand, bl, seed, extra=extra)
        info['netting'] = ninfo
        if self.diag is not None:
            info['diag'] = self.diag.post_cancel(out)
            st = self._flight_stats or {}
            info['diag']['flight_stats'] = {k: float(v) for k, v in st.items()}
            info['diag']['time']['loss_prev'] = self._t_loss
        if self.grouped is not None and 'rk' not in out:
            out = canc.with_records(out)       # field placement: no records
        return out, info

    def _forward_residual(self):
        """The biased form (variant 'forward'): the forward bin totals are
        added at netting and placed with the field's shape."""
        if self.v.get('band'):
            if self.v.get('history') or self.v.get('bracket_particles'):
                return None
            return self._band_bracket()
        if not self.v.get('forward') or self.v.get('records') or self._fwd_n == 0:
            return None
        return self._forward_control()

    def field_production(self, a, seed):
        """a_s X_s + a_f X_f, with the cone correction's first-flight
        production (tag s) when it is on."""
        return self._field_production(a, seed) + a[0] * self.cone_XL()[0]

    def _field_production(self, a, seed):
        """a_s X_s + a_f X_f: the CE nu-fission production of the field's
        first-flight flux per source tag."""
        rmc = self.rmc
        lr = getattr(self, 'lr', None)
        cb = getattr(self, 'cbal', None)
        if cb is not None:
            # load-balanced running means (balance_ctl): sample this
            # generation only if the constants' share of the variance exceeds
            # their share of the time
            P_B, A_B = self.bank_balance()
            k = getattr(self, '_k_cur', 1.0)
            Lm = cb.mean('L')
            L_now = float(Lm.sum()) + A_B if Lm is not None else 1.0 / k
            cb.start_generation(k, P_B, A_B, L_now, time.perf_counter())
            crn.share('cb', cb, ('on',))
            if cb.gen > cb.reset:
                cb.act.append((np.asarray(a, float), P_B, A_B))
            if cb.on:
                t0 = time.perf_counter()
                X, _ = rmc.field_production(self.fp_points, self.fp_energies, seed=seed, cutoff=math.exp(-3))
                cb.add('X', X, time.perf_counter() - t0)
                if getattr(self, 'fd', None) is not None:
                    self.fd.const.append(dict(kind='X', last=np.asarray(X).tolist(),
                                              run=cb.mean('X').tolist(), n=len(cb.X)))
            X = cb.mean('X')
            return float(a[0] * X[0] + a[1] * X[1])
        if lr is not None and getattr(lr, 'mg', None) is not None and lr.XLt['n'] > 0:
            X = lr.XLt['X'] / lr.XLt['n']            # running per-tag means
            return float(a[0] * X[0] + a[1] * X[1])
        if getattr(self, 'lr_running_constants', False) and self.lr.XL is not None:
            return float(self.lr.XL[0])
        # X_s and X_f are constants of the frozen field, so every
        # generation's estimate is averaged with the earlier ones: the
        # estimate's noise falls with the number of generations instead of
        # entering each k_n afresh. Points are drawn from the field's own
        # lifted fission rate (rmc.field_production).
        if self.constants is not None:
            X = self.constants['X']
            return float(a[0] * X[0] + a[1] * X[1])
        X, _ = rmc.field_production(self.fp_points, self.fp_energies, seed=seed,
                                    cutoff=math.exp(-3))
        self._fp_sum = self._fp_sum + X
        self._fp_n += 1
        if getattr(self, 'fd', None) is not None:
            self.fd.const.append(dict(kind='X', last=np.asarray(X).tolist(),
                                      run=(self._fp_sum / self._fp_n).tolist(), n=self._fp_n))
        X = self._fp_sum / self._fp_n
        return float(a[0] * X[0] + a[1] * X[1])

    def tag_transfer(self):
        """tag_transfer with the cone correction's constants on tag s."""
        v = self._tag_transfer()
        if v is None or (getattr(self, 'cone', None) is None and getattr(self, 'p1', None) is None):
            return v
        Xc, Lc = self.cone_XL()
        X, L = np.array(v[0], float), np.array(v[1], float)
        X[0] += Xc
        L[0] += Lc
        return X, L

    def _tag_transfer(self):
        """Running means (X, L) per source tag of the field's first-flight
        flux, from earlier generations only, or None before they exist."""
        lr = getattr(self, 'lr', None)
        cb = getattr(self, 'cbal', None)
        if cb is not None:
            return None if (not cb.X or not cb.L) else (cb.mean('X'), cb.mean('L'))
        if lr is not None and getattr(lr, 'mg', None) is not None and lr.XLt['n'] > 0:
            return lr.XLt['X'] / lr.XLt['n'], lr.XLt['L'] / lr.XLt['n']
        if self.constants is not None:
            return np.asarray(self.constants['X']), np.asarray(self.constants['L'])
        if self._fl_n == 0:
            return None
        # the production per tag is not otherwise estimated when the run's
        # eigenvalue uses the balance: add one estimate per generation (its
        # own seed stream), so that the running mean is over earlier and
        # independent draws
        X_prev = self._fp_sum / self._fp_n if self._fp_n > 0 else None
        if getattr(self, 'fp_external', False):
            # field_production already adds one estimate per generation
            return None if X_prev is None else (X_prev, self._fl_sum / self._fl_n)
        self._tt_n = getattr(self, '_tt_n', 0) + 1
        n_fp, self.fp_points = self.fp_points, max(self.fp_points, 20000)
        try:
            self.field_production((1.0, 0.0), seed=987_654_321 + 7919 * self._tt_n)
        finally:
            self.fp_points = n_fp
        if X_prev is None:
            return None
        return X_prev, self._fl_sum / self._fl_n

    def field_loss(self, a, seed):
        """a_s L_s + a_f L_f: the net loss rate (absorption less the gain of
        multiplying scatterings) of the field's first-flight flux per source
        tag, a running mean like field_production."""
        if self.v.get('tandem') and not self.v.get('frozen'):
            return self._tandem_L
        t_l = time.perf_counter()
        try:
            return self._field_loss(a, seed) + a[0] * self.cone_XL()[1]
        finally:
            self._t_loss = time.perf_counter() - t_l

    def _field_loss(self, a, seed):
        lr = getattr(self, 'lr', None)
        cb = getattr(self, 'cbal', None)
        if cb is not None:
            if cb.fixed is None and (cb.on or not cb.L):
                t0 = time.perf_counter()
                _, L, _, _ = self.rmc.field_first_flight_rates(self.fl_points, 1, seed=seed)
                cb.add('L', L, time.perf_counter() - t0)
                if getattr(self, 'fd', None) is not None:
                    self.fd.const.append(dict(kind='L', last=np.asarray(L).tolist(),
                                              run=cb.mean('L').tolist(), n=len(cb.L)))
            L = cb.mean('L')
            return float(a[0] * L[0] + a[1] * L[1])
        if lr is not None and getattr(lr, 'mg', None) is not None and lr.XLt['n'] > 0:
            L = lr.XLt['L'] / lr.XLt['n']
            return float(a[0] * L[0] + a[1] * L[1])
        if getattr(self, 'lr_running_constants', False) and getattr(self, 'lr', None) is not None \
                and self.lr.XL is not None:
            return float(self.lr.XL[1])
        if self.constants is not None:
            L = self.constants['L']
            return float(a[0] * L[0] + a[1] * L[1])
        if self.loss_estimator == 'forward':
            # Forward rays integrated analytically (rmc.field_first_flight_rates)
            _, L, _, _ = self.rmc.field_first_flight_rates(self.fl_points, 1, seed=seed)
        else:
            L, _ = self.rmc.field_production(self.fl_points, self.fp_energies, seed=seed,
                                             cutoff=math.exp(-3), score='loss')
        self._fl_sum = self._fl_sum + L
        self._fl_n += 1
        if getattr(self, 'fd', None) is not None:
            self.fd.const.append(dict(kind='L', last=np.asarray(L).tolist(),
                                      run=(self._fl_sum / self._fl_n).tolist(), n=self._fl_n))
        L = self._fl_sum / self._fl_n
        return float(a[0] * L[0] + a[1] * L[1])

    def bank_balance(self):
        """(production, net loss) of the last flights' flux: collision
        estimates of nu-fission and absorption, less the analog gain of
        multiplying scatterings."""
        st = self._flight_stats
        if st is None:
            return 0.0, 0.0
        return st['nu_fission'], st['absorption'] - st['multiplied']

    def tally(self, a, f, seed):
        rq = getattr(self, 'ray_qoi', None)
        if rq is not None:
            a_, b_, k_ = self._abk
            rq.extra = getattr(self, '_bank_tally_all', None)
            rq.bank_pin = getattr(self, '_bank_pin', None)
            rq.step(a, f, self._bank_tally, self.k_mg_field, k_, int(self.lr.mg.get('stride', 1) or 1))
            # the tally-only records' wall time (thread-seconds over threads) and the
            # generation's wall time since the last tally
            t_now = time.perf_counter()
            t_q = self.rmc.long_ray_qoi_seconds(True) / max(int(os.environ.get('OMP_NUM_THREADS', '1')), 1)
            t_gen = t_now - getattr(self, '_t_last_tally', t_now)
            self._t_last_tally = t_now
            alloc = getattr(self, 'qoi_alloc', None)
            if alloc and rq.gen > rq.reset and t_gen > 0.0:
                K_new, ainf = rq.allocate(rq.K_cur, t_gen, t_q, k_min=alloc[0], k_max=alloc[1])
                if ainf is not None:
                    self.info['qoi_alloc'] = ainf
                    if K_new != rq.K_cur:
                        self.rmc.long_ray_set_qoi_k(K_new)
                        rq.K_cur = K_new
        if self.no_tally:
            return None
        qa = getattr(self, 'qoi', None)
        if qa is not None:
            tl = self.tallier

            def sample(j=0):
                fr, nf, sq = self.rmc.field_tally(tl.n_points, tl.n_E, seed=seed + 7919 * j)
                return nf if getattr(self, 'nu', False) else fr
            return qa.step(a, f, self._bank_tally, sample, time.perf_counter()).tolist()
        X = self.tallier.field_part(a, seed)
        return ((X + self._bank_tally) / f).tolist()


def const_fixed(backend, path, samples):
    """Frozen-field constants of the eigenvalue balance estimated once.

    X and L (production and net loss of the field's first-flight flux per
    source tag) and the cone correction's X, L and regional rates are
    properties of the frozen field alone, so they can be estimated before
    the iteration, by the same estimators the run would use per generation,
    from seeds no run uses, and reused by every run on that field. An
    iteration with fixed constants stays exact, its eigenvalue error is the
    bank's alone plus the constants' own, which is common to the runs that
    share the file. path is written (samples draws of each) if missing."""
    import pathlib
    p = pathlib.Path(path)
    rmc, cb = backend.rmc, backend.cbal
    if not p.exists():
        t0 = time.perf_counter()
        X, L, cX, cL, cR, cRx = [], [], [], [], [], []
        c = getattr(backend, 'cone', None)
        for i in range(samples):
            # RMC_CONST_SEED: another independent block of samples (round 25, gates/const_merge.py)
            sd = int(os.environ.get('RMC_CONST_SEED', 900_000_000)) + 7919 * i
            X.append(np.asarray(rmc.field_production(backend.fp_points, backend.fp_energies, seed=sd,
                                                     cutoff=math.exp(-3))[0], float))
            L.append(np.asarray(rmc.field_first_flight_rates(backend.fl_points, 1, seed=sd + 1)[1], float))
            if c is not None:
                x_, l_, r_ = rmc.cone_first_flight(c['nper'], seed=sd + 2)
                cX.append(x_); cL.append(l_); cR.append(np.asarray(r_, float))
                if rmc.responses_n() > 0:
                    cRx.append(np.array(rmc.cone_first_flight.last_rx, float))
            if (i + 1) % 50 == 0:
                print(f'  const-fixed: {i + 1}/{samples} samples, {time.perf_counter() - t0:.0f} s', flush=True)
        X, L = np.array(X), np.array(L)
        out = dict(samples=samples, time=time.perf_counter() - t0, fp_points=backend.fp_points,
                   fl_points=backend.fl_points, X=X.mean(0).tolist(), L=L.mean(0).tolist(),
                   X_se=(X.std(0, ddof=1) / np.sqrt(samples)).tolist(),
                   L_se=(L.std(0, ddof=1) / np.sqrt(samples)).tolist(),
                   X_s=X.tolist(), L_s=L.tolist())
        if c is not None:
            out.update(cone_X=float(np.mean(cX)), cone_L=float(np.mean(cL)), cone_n=samples * c['nper'],
                       cone_X_se=float(np.std(cX, ddof=1) / np.sqrt(samples)),
                       cone_L_se=float(np.std(cL, ddof=1) / np.sqrt(samples)),
                       cone_R=np.mean(cR, axis=0).tolist())
            if cRx:
                out.update(cone_Rx=np.mean(cRx, axis=0).tolist())
        p.write_text(json.dumps(out))
        print(f'  const-fixed: wrote {p} ({out["time"]:.0f} s)', flush=True)
    d = json.loads(p.read_text())
    cb.fixed = dict(X=d['X'], L=d['L'], X_se=d['X_se'], L_se=d['L_se'], samples=d['samples'],
                    X_s=d.get('X_s'), L_s=d.get('L_s'))
    c = getattr(backend, 'cone', None)
    if c is not None and 'cone_X' in d:
        c.update(X=d['cone_X'], L=d['cone_L'], n=1, R=np.asarray(d['cone_R'], float), fixed=True,
                 X2=d['cone_X'] ** 2, L2=d['cone_L'] ** 2)
        if rmc.responses_n() > 0:
            assert 'cone_Rx' in d, f'{path}: fixed constants without the cone response rates'
            c['Rx'] = np.asarray(d['cone_Rx'], float)
    print(f'  const-fixed: X {d["X"]} L {d["L"]} from {d["samples"]} samples', flush=True)


# ---------------------------------------------------------------------------
# Reference
# ---------------------------------------------------------------------------

def fuel_regions(files):
    with h5py.File(files['field']) as f:
        mat = f['regions/material_id'][()]
        cell = f['regions/cell_id'][()]
        mb = f['regions/mesh_bin'][()]
    idx = np.flatnonzero(mat == problems.MAT_FUEL)
    return idx, cell[idx], mb[idx]


def reference(model, mesh, files, workdir, particles, batches, inactive, replicas,
              seed_base=101):
    """CE eigenvalue replicas: k and fission by fuel region, with run times."""
    idx, cells, mbins = fuel_regions(files)
    out = []
    for rep in range(replicas):
        m = openmc.Model(geometry=model.geometry, materials=model.materials,
                         settings=model.settings)
        m.settings.particles, m.settings.batches = particles, batches
        m.settings.inactive = inactive
        m.settings.seed = seed_base + rep
        t = openmc.Tally(name='fuel_fission')
        t.filters = [openmc.CellFilter([problems.CELL_FUEL]), openmc.MeshFilter(mesh)]
        t.scores = ['fission', 'nu-fission']
        m.tallies = openmc.Tallies([t])
        t0 = time.perf_counter()
        sp_path = m.run(cwd=Path(workdir) / f'rep{rep}', output=False, threads=1)
        dt = time.perf_counter() - t0
        with openmc.StatePoint(sp_path) as sp:
            k = sp.keff
            tal = sp.get_tally(name='fuel_fission')
            mean = tal.mean.reshape(-1, 2)
            # active time only, from the statepoint's timers
            t_active = float(sp.runtime['active batches'])
        rates = mean[mbins, 0]
        nu_rates = mean[mbins, 1]
        out.append(dict(k=k.n, k_sd=k.s, rates=(rates / rates.sum()).tolist(),
                        nu_rates=(nu_rates / nu_rates.sum()).tolist(),
                        time=dt, time_active=t_active))
        print(f'  reference replica {rep}: k = {k.n:.5f} +/- {k.s:.5f}, '
              f'{dt:.0f} s ({t_active:.0f} s active)', flush=True)
    return dict(regions=idx.tolist(), replicas=out, particles=particles,
                batches=batches, inactive=inactive)


def ql_frozen(backend, path, gens, k, n_check=8, rays=None, block0=0):
    """The QOI-lane flux of the frozen field estimated once (program S1).

    The rays' lane integrals at unit amplitude [2, R, NL] and their realized
    track lengths are properties of the frozen field alone, like the
    constants of const_fixed. Accumulated over the whole run they make a
    run-level offset of the lane low part (about a third of the U-238 capture
    variance, patches 0106-0107). Here they are estimated once from gens
    long-ray generations whose seeds no run uses, written to path, and every
    run on the field takes its lane low part from the file, so the run's
    estimate stays exact and the lane flux's error becomes common to the runs
    that share the file. Building leaves the long-ray state advanced, so the
    process exits after writing; the run is then started again. block0 offsets the
    block (and check) seeds, so several processes build independent parts of one
    file (gates/ql_merge.py sums them)."""
    import pathlib
    p = pathlib.Path(path)
    lr = backend.lr
    assert getattr(lr, 'ql_on', False), '--ql-frozen needs --qoi-lanes'
    if not p.exists():
        t0 = time.perf_counter()
        S = np.asarray(backend.ray_qoi.ql['S'], float)          # [R, NL]
        rays_gen = int(rays or lr.n_rays)

        def lane_L(I_, L_):
            L_ = np.where(L_ > 0, L_, np.inf)
            return float((4.0 * np.pi * lr.V[None, :] * (S[None] * I_).sum(-1) / L_[None, :])[:, backend.ray_qoi.regions].sum())

        # check: a few full residual generations (the production path) against
        # the lane-only rays below; same estimator of the same field property
        part = pathlib.Path(str(p) + '.part.npz')
        z = np.load(part) if part.exists() else None
        chk = list(z['check_full']) if z is not None else []
        for i in range(len(chk), n_check):
            lr._ql_last = None
            lr.generation((1.0, 1.0), (1.0, 1.0), k, 810_000_000 + 7919 * (block0 + i))
            assert lr._ql_last is not None, 'ql-frozen: the generation returned no lane integrals'
            chk.append(lane_L(*lr._ql_last))
            if z is None:
                np.savez(part, check_full=np.array(chk))
        # the lane flux proper: long rays with one energy and no residual sites
        # (the lanes are swept along every ray at unit amplitude whatever its
        # energies; seeds no run uses), in blocks of one run generation's rays
        I_sum, L_sum, SI_gen, L_gen = None, None, [], []
        if z is not None and 'I' in z.files:
            # restart: the blocks done before (their seeds are the block index)
            I_sum, L_sum, SI_gen, L_gen = z['I'], z['len'], list(z['SI_gen']), list(z['len_gen'])
            print(f'  ql-frozen: resuming after {len(SI_gen)} blocks', flush=True)
        for i in range(len(SI_gen), gens):
            rmc_ = backend.rmc
            rmc_.long_ray_residual(rays_gen, 1, 0, lr.e_edges, lr.e_cdf, phi_cv=None, a=(1.0, 1.0), k=1.0,
                                   tau_dead=lr.tau_dead, active=lr.active, seed=800_000_000 + 7919 * (block0 + i))
            m_ = rmc_.long_ray_get_mg()
            I_, _, _ = rmc_.long_ray_get_qoi_lanes()
            I_ = np.asarray(I_, float).reshape(2, len(lr.V), -1)
            L_ = np.asarray(m_['len'], float).reshape(-1)
            I_sum = I_.copy() if I_sum is None else I_sum + I_
            L_sum = L_.copy() if L_sum is None else L_sum + L_
            SI_gen.append((S[None] * I_).sum(-1))                 # [2, R]: per-block lane response
            L_gen.append(L_)
            if (i + 1) % 20 == 0:
                np.savez(part, I=I_sum, len=L_sum, SI_gen=np.array(SI_gen), len_gen=np.array(L_gen),
                         check_full=np.array(chk))
            if (i + 1) % 100 == 0:
                print(f'  ql-frozen: {i + 1}/{gens} blocks of {rays_gen} rays, {time.perf_counter() - t0:.0f} s', flush=True)

        direct = [lane_L(I_sum, L_sum)]
        print(f'  ql-frozen: check, lane low part per unit amplitude: full generations {np.mean(chk):.6g} '
              f'+- {np.std(chk, ddof=1) / np.sqrt(len(chk)):.2g} ({len(chk)}), lane-only rays {direct[0]:.6g}', flush=True)
        np.savez_compressed(p, I=I_sum, len=L_sum, gens=gens, block0=block0, rays_gen=rays_gen, k=k, time=time.perf_counter() - t0,
                            SI_gen=np.array(SI_gen), len_gen=np.array(L_gen), V=np.asarray(lr.V, float),
                            regions=np.asarray(backend.ray_qoi.regions), check_full=np.array(chk))
        part.unlink(missing_ok=True)
        print(f'  ql-frozen: wrote {p} ({time.perf_counter() - t0:.0f} s); start the run again', flush=True)
        sys.exit(0)
    d = np.load(p)
    lr.ql_frozen = (np.asarray(d['I'], float), np.asarray(d['len'], float))
    print(f'  ql-frozen: lane flux from {int(d["gens"])} generations ({p})', flush=True)


GCL_SIGMA = ((0.25, 0.35), (0.40, 0.80), (0.38, 8.0), (0.38, 50.0))   # (moderator, fuel) Sigma_t, 1/cm
GCL_RINGS = (('fuel', 0.0, 0.25), ('fuel', 0.25, 1e9), ('mod', 0.0, 0.8), ('mod', 0.8, 1.3), ('mod', 1.3, 1e9))


def gcl_setup(rmc, backend, files):
    """Geometric control lanes (round 15, RMC_Amortization_Theory.md section 4): one-group proxy
    channels swept on the long rays' segments, len(GCL_SIGMA) cross-section levels times
    len(GCL_RINGS) unit sources on radial rings of fuel and moderator (by the mesh cell's centre).
    Their region fluxes are a property of the geometry and of these fixed proxies alone; the run
    logs their per-generation integrals (gcl_I_gen) for an offline control of the lane flux."""
    with h5py.File(files['field']) as f:
        mat = f['regions/material_id'][()]
        mb = f['regions/mesh_bin'][()]
    n = int(os.environ.get('RMC_MESH_N', '28'))
    h = problems.PITCH / n
    ix, iy = mb % n, (mb // n) % n
    rho = np.hypot(-problems.PITCH / 2 + (ix + 0.5) * h, -problems.PITCH / 2 + (iy + 0.5) * h)
    fuel = mat == problems.MAT_FUEL
    R = len(backend.lr.V)
    assert len(mat) == R, f'gcl: {len(mat)} field regions in the file, {R} on the rays'
    sig, q = [], []
    for sm, sf in GCL_SIGMA:
        for m_, lo, hi in GCL_RINGS:
            sig.append(np.where(fuel, sf, sm))
            q.append((((m_ == 'fuel') == fuel) & (rho >= lo) & (rho < hi)).astype(float))
    sig, q = np.array(sig), np.array(q)
    rmc.long_ray_set_gcl(sig, q)
    backend.lr.gcl_on, backend.lr.gcl_NC, backend.lr.gcl_log_I = True, len(sig), []
    if os.environ.get('RMC_RESPONSES'):
        backend.lr.gcl_mg_log = []      # the responses' multigroup lane integrals per generation (round 19)
    print(f'  gcl: {len(sig)} geometric control lanes on {R} field regions '
          f'(rings with sources: {[int(x.sum()) for x in q[:len(GCL_RINGS)]]})', flush=True)


def gcl_file_build(rmc, backend, path, blocks, rays, block0=0):
    """The geometry file of the geometric control lanes: the proxies' track integrals and scored
    lengths from proxy-only long rays (no field lanes, no residual sites; seeds 3e9 + 7919 b, which no
    run uses), so their region means K = sum J / sum len are known to the file's precision. The proxies
    are fixed one-group channels on the field's region map, so the file serves every field, composition
    and depletion step on this lattice's mesh. Restart-safe (PATH.part.npz); parts with distinct
    block0 merge with gates/gcl_file.py merge. The process exits after writing."""
    import pathlib
    lr = backend.lr
    p = pathlib.Path(path)
    part = pathlib.Path(str(p) + '.part.npz')
    t0 = time.perf_counter()
    rg = np.asarray(lr.ql_reg)
    z = np.load(part) if part.exists() else None
    if z is not None:
        J_sum, L_sum, J_b, L_b, t_prev = z['J'], z['len'], list(z['J_b']), list(z['len_b']), float(z['time'])
        print(f'  gcl-file: resuming after {len(J_b)} blocks', flush=True)
    else:
        J_sum, L_sum, J_b, L_b, t_prev = None, None, [], [], 0.0
    rmc.long_ray_gcl_only(True)
    NC = lr.gcl_NC
    for i in range(len(J_b), blocks):
        rmc.long_ray_residual(int(rays), 1, 0, lr.e_edges, lr.e_cdf, phi_cv=None, a=(1.0, 1.0), k=1.0,
                              tau_dead=lr.tau_dead, active=lr.active, seed=3_000_000_000 + 7919 * (block0 + i))
        J_ = rmc.long_ray_get_gcl().reshape(NC, -1)
        L_ = rmc.long_ray_get_gcl_len()
        assert L_.size == J_.shape[1] and L_.sum() > 0, 'gcl-file: the proxy-only rays returned nothing'
        J_sum = J_.copy() if J_sum is None else J_sum + J_
        L_sum = L_.copy() if L_sum is None else L_sum + L_
        J_b.append(J_[:, rg].astype(np.float32)); L_b.append(L_[rg].astype(np.float32))
        if (i + 1) % 50 == 0:
            np.savez(part, J=J_sum, len=L_sum, J_b=np.array(J_b), len_b=np.array(L_b),
                     time=t_prev + time.perf_counter() - t0)
            print(f'  gcl-file: {i + 1}/{blocks} blocks of {rays} rays, {t_prev + time.perf_counter() - t0:.0f} s', flush=True)
    rmc.long_ray_gcl_only(False)
    np.savez_compressed(p, J=J_sum, len=L_sum, J_b=np.array(J_b), len_b=np.array(L_b), ql_reg=rg, blocks=blocks,
                        block0=block0, rays_gen=int(rays), time=t_prev + time.perf_counter() - t0,
                        sigma=np.array(GCL_SIGMA), rings=np.array([[0 if m == 'fuel' else 1, lo, hi] for m, lo, hi in GCL_RINGS]))
    part.unlink(missing_ok=True)
    print(f'  gcl-file: wrote {p} ({t_prev + time.perf_counter() - t0:.0f} s)', flush=True)
    sys.exit(0)


def qoi_lanes_setup(rmc, backend, resolve_dir, lanes_npz, primary=False, snap=None):
    """The ray QOI's low part on the RESOLVE lanes (patch 0099): load the lanes with
    their basis U into slot 2, project the frozen field's emission onto them per tag,
    and give RayQoi the response per lane S [R, NL] = int Sigma(E) U_l(E) / E dE."""
    import pickle
    import balance_ctl as bctl_
    t0 = time.perf_counter()
    lo = pickle.load(open(Path(resolve_dir) / 'lo.pkl', 'rb'))
    ln = np.load(lanes_npz)
    off = np.asarray(ln['off'], int)
    G = off.size - 1
    if snap:
        # snapshot lanes (snapshot_lanes.py): built once per field on the RESOLVE lanes' energy grids, then read
        import snapshot_lanes as sl
        if not Path(snap).exists():
            sl.build(rmc, snap, {g: ln[f'grid_{g}'] for g in range(G)}, dict(lo.mats), lo.region_mat,
                     backend.ray_qoi.regions if getattr(backend, 'fuel_index', None) is None else backend.fuel_index,
                     0.5 * float(os.environ.get('RMC_PITCH', 3.0)), tol=float(os.environ.get('RMC_SNAP_TOL', 1e-3)))
        sl.setup(rmc, backend, snap, lo, primary, bctl_.RayQoi.capture)
        return
    blocks = {(mi, g): (ln[f'grid_{g}'], ln[f'U_{mi}_{g}'], lo.D[(mi, g)]) for (mi, g) in lo.D}
    rmc.resolve_load(len(lo.mats), lo.G, blocks, lo.cross, {}, slot=2)
    rm = np.asarray(lo.region_mat, int)
    R, NL, nF = rm.size, int(off[-1]), lo.nF
    fine = np.asarray(lo.fine, float)
    # the frozen field's emission per unit volume per fine bin (3-point log Gauss)
    xg = np.array([-np.sqrt(0.6), 0.0, np.sqrt(0.6)])
    wg = np.array([5.0, 8.0, 5.0]) / 18.0
    lo_e = np.log(np.maximum(fine[:-1], 1e-5))
    hi_e = np.log(fine[1:])
    q = np.zeros((2, R, NL))
    for y, tag in enumerate('sf'):
        e = np.zeros((R, nF))
        for xx, ww in zip(xg, wg):
            Ep = np.exp(0.5 * (lo_e + hi_e) + 0.5 * (hi_e - lo_e) * xx)
            jac = Ep * (hi_e - lo_e)              # weights wg sum to one
            for r0 in range(0, R, 64):
                rs = np.arange(r0, min(R, r0 + 64))
                v = rmc.field_evaluate(np.repeat(rs, nF), np.tile(Ep, rs.size), tag).reshape(rs.size, nF)
                e[rs] += 4.0 * np.pi * ww * v * jac[None, :]
        for mi in lo.mats:
            rs = np.flatnonzero(rm == mi)
            for g in range(G):
                if (mi, g) in lo.P:
                    q[y, rs, off[g]:off[g + 1]] = e[rs] @ lo.P[(mi, g)]
    rmc.long_ray_set_qoi_lanes(2, q / (4.0 * np.pi), off)
    backend.lr.ql_on = True
    # response per lane: int Sigma(E) U_l(E) / E dE on each grid bin (3-point log Gauss)
    S = np.zeros((R, NL))
    for mi, mid in lo.mats.items():
        rs = np.flatnonzero(rm == mi)
        if rs.size == 0:
            continue
        row = np.zeros(NL)
        for g in range(G):
            if (mi, g) not in lo.D:
                continue
            e_ = np.asarray(ln[f'grid_{g}'], float)
            U = ln[f'U_{mi}_{g}']
            a_, b_ = np.log(np.maximum(e_[:-1], 1e-5)), np.log(e_[1:])
            acc = np.zeros(e_.size - 1)
            for xx, ww in zip(xg, wg):
                Ep = np.exp(0.5 * (a_ + b_) + 0.5 * (b_ - a_) * xx)
                xs = rmc.xs_capture(mid, Ep) if bctl_.RayQoi.capture else rmc.xs(mid, Ep)[2]
                acc += ww * xs * (b_ - a_)
            row[off[g]:off[g] + U.shape[1]] = U.T @ acc
        S[rs] = row[None, :]
    # the lanes' bases and grids, for the depletion responses' own lane tables (responses.py)
    backend.ray_qoi.ql = dict(S=S, off=off, region_mat=rm, mats=dict(lo.mats),
                              grids={g: np.asarray(ln[f'grid_{g}'], float) for g in range(G) if f'grid_{g}' in ln},
                              U={(mi, g): np.asarray(ln[f'U_{mi}_{g}'], float) for (mi, g) in lo.D},
                              q=q / (4.0 * np.pi), D=lo.D, cross=lo.cross)
    backend.ray_qoi.ql_primary = bool(primary)
    print(f'  QOI lanes: {NL} lanes, field emission projected per tag (sum q_s {q[0].sum():.4e}, '
          f'q_f {q[1].sum():.4e}), {time.perf_counter() - t0:.1f} s', flush=True)


def main():
    if os.environ.get('RMC_TRACEMALLOC'):
        import tracemalloc
        tracemalloc.start()
    if os.environ.get('RMC_PROF'):
        import atexit
        import openmc.lib.rmc as _r

        def _pp():
            t, n = _r.prof_get()
            names = ['addback', 'ab_trace', 'ab_images', 'ab_sweep', 'flights', 'fl_path', 'long_rays', 'x2_sums',
                     'b8', 'b9', 'b10', 'b11', 'cone_line', 'lattice_cv', 'cone_ff']
            print('PROF ' + ' '.join('%s %.1fs/%d' % (nm, t[i], n[i]) for i, nm in enumerate(names)), flush=True)
            import ctypes as _ct
            import numpy as _np
            _o = _np.zeros(6)
            _r._dll.openmc_rmc_two_collision_times_n(_o.ctypes.data_as(_ct.POINTER(_ct.c_double)), _ct.c_int(6), _ct.c_int(0))
            print('X2T first_trace %.1f on_path %.1f roots %.1f od2 %.1f lane_far %.1f gather %.1f' % tuple(_o), flush=True)
        atexit.register(_pp)
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--work', default='rmc_visual_work')
    ap.add_argument('--variant', choices=list(VARIANTS), default='combined')
    ap.add_argument('--replicas', type=int, default=3)
    ap.add_argument('--inactive', type=int, default=5)
    ap.add_argument('--active', type=int, default=30)
    ap.add_argument('--N', type=int, default=2000)
    ap.add_argument('--N-f', type=int, default=None,
                    help='residual samples of tag f (default: --N)')
    ap.add_argument('--N-delta', type=int, default=20_000)
    ap.add_argument('--N-B', type=int, default=20_000)
    ap.add_argument('--tally-points', type=int, default=20_000)
    ap.add_argument('--n-sub', type=int, default=1,
                    help='energy bins per group of the netting representation')
    ap.add_argument('--fine-sub', type=int, default=1 << 30,
                    help='energy bins of each --fine-groups group (default: one per fine lift bin)')
    ap.add_argument('--fine-groups', type=int, nargs='*', default=[],
                    help='groups (ascending index) whose every fine lift bin is '
                         'its own netting energy bin (resonance-resolved netting)')
    ap.add_argument('--res-beta', type=float, default=None,
                    help='log-uniform weight of the outgoing-energy proposal (both tags)')
    ap.add_argument('--res-cut', type=float, default=None,
                    help='roulette cutoff of the backward tails, in optical depth')
    ap.add_argument('--res-ko', type=int, default=None,
                    help='outgoing states per destination of the scattering residual')
    ap.add_argument('--res-ein', type=float, default=None,
                    help='tabulated incident-energy proposal of the scattering sampler '
                         'route, with this log-uniform weight')
    ap.add_argument('--res-ir', type=float, default=None,
                    help='image roulette floor of the scattering residual')
    ap.add_argument('--res-nd', type=int, nargs=2, default=None,
                    help='directions per destination for tags s and f')
    ap.add_argument('--group-size', type=int, default=8,
                    help='records per group of the grouped fission cancellation')
    ap.add_argument('--group-dmax', type=float, default=3.0,
                    help='longest path (cm) of the grouped fission cancellation')
    ap.add_argument('--exact-points', type=int, default=0,
                    help='group size of the exact cancellation of the elastic points at injection')
    ap.add_argument('--pck-dmax', type=float, default=3.0)
    ap.add_argument('--lr-rays', type=int, default=500, help='long rays per generation (band_lr)')
    ap.add_argument('--ev-rb', type=int, default=1,
                    help='directions per analog bank child of the expected-value bank tally '
                         '(azimuths about the incident direction; isotropic for fission births)')
    ap.add_argument('--cone', type=float, default=0.0,
                    help='scale lam of the analytic in-fuel correction of the control (cone.cpp); 0 = off')
    ap.add_argument('--lattice-cv', type=int, default=0,
                    help='directions Mg of the lattice-model control variate of the add-back lines; 0 = off')
    ap.add_argument('--lattice-cv-tau', type=float, default=2.0,
                    help='optical depth of the lattice model\'s walk before its moderator closure')
    ap.add_argument('--cone-ne', type=int, default=4000, help='table energies of the cone correction')
    ap.add_argument('--cone-ff', type=int, default=20000,
                    help='samples per generation of the cone correction\'s first-flight constants')
    ap.add_argument('--qoi-capture', default=None,
                    help='ray QOI response: the capture (absorption less fission) of this nuclide, e.g. U238, '
                         'in place of nu-fission; the rays\' tally-only records, the low part\'s tables, the '
                         'bank\'s expected-value tally and the cone correction\'s regional rates all switch '
                         '(needs --bank-tally ev; use a const-fixed file of its own)')
    ap.add_argument('--qoi-alloc', type=int, nargs=2, default=None, metavar=('KMIN', 'KMAX'),
                    help='variance-optimal tally-only energies per ray, re-chosen every active generation '
                         '(RayQoi.allocate: K* = sqrt(v1 C_B / (V_B c1))) within [KMIN, KMAX]')
    ap.add_argument('--qoi-lanes', nargs=2, default=None, metavar=('RESOLVE_DIR', 'LANES_NPZ'),
                    help='the ray QOI\'s low part on the RESOLVE lanes carried by the long rays (patch 0099), '
                         'alongside the multigroup one')
    ap.add_argument('--qoi-snap', default=None, metavar='NPZ',
                    help='with --qoi-lanes: snapshot lanes in place of the RESOLVE lanes (snapshot_lanes.py), built '
                         'into NPZ if it does not exist')
    ap.add_argument('--gcl', action='store_true',
                    help='geometric control lanes: one-group proxy channels on the long rays, logged per generation '
                         '(gcl_I_gen; needs --qoi-lanes; round 15)')
    ap.add_argument('--gcl-file-build', default=None, metavar='NPZ',
                    help='with --gcl: build the geometry file of the proxies (proxy-only long rays) and exit')
    ap.add_argument('--gcl-file-blocks', type=int, default=500, help='--gcl-file-build: blocks of rays')
    ap.add_argument('--gcl-file-rays', type=int, default=0, help='--gcl-file-build: rays per block (default --lr-rays)')
    ap.add_argument('--gcl-file-block0', type=int, default=0, help='--gcl-file-build: first block index of the seeds')
    ap.add_argument('--ql-frozen', default=None, metavar='NPZ',
                    help='take the QOI-lane low part from a lane flux estimated once per field (program S1); '
                         'written from --ql-frozen-gens long-ray generations if missing, after which the process exits')
    ap.add_argument('--ql-frozen-gens', type=int, default=1200,
                    help='--ql-frozen: long-ray generations of the frozen lane flux when the file is written')
    ap.add_argument('--ql-frozen-rays', type=int, default=None,
                    help='--ql-frozen: lane-only rays per block (default: the production --lr-rays)')
    ap.add_argument('--ql-frozen-block0', type=int, default=0,
                    help='--ql-frozen: first block index of the seeds when the file is written (independent parts '
                         'of one file from several processes, merged with gates/ql_merge.py)')
    ap.add_argument('--ql-frozen-checks', type=int, default=8,
                    help='--ql-frozen: full production generations swept as a check before the lane-only blocks (at least 1)')
    ap.add_argument('--qoi-lanes-primary', action='store_true',
                    help='--qoi-alloc on the lanes\' difference term')
    ap.add_argument('--lr-qoi-k', type=int, default=0,
                    help='tally-only energies per long ray for the pins difference term (0: the rays own K)')
    ap.add_argument('--mg-field', action='store_true',
                    help='band_lr: keep the multigroup field (band-resolved lifts) instead of the '
                         'band field; multigroup lanes on the long rays give a lagged running '
                         'control and running per-tag field constants X, L')
    ap.add_argument('--backward-s', type=float, nargs=5, default=None,
                    metavar=('NZ', 'M', 'J', 'RR_TAU', 'RAYS_F'),
                    help='band_lr: the scattering residual by the backward common-state '
                         'estimator (NZ outgoing states, M traced directions each, J cosines for '
                         'the control add-back, roulette every RR_TAU band optical depths), '
                         'the fission residual on RAYS_F forward rays')
    ap.add_argument('--mg-prior-rays', type=int, default=500,
                    help='--mg-field: rays of the prior multigroup sweep (independent of the run)')
    ap.add_argument('--lr-K', type=int, default=4, help='incident energies per long ray')
    ap.add_argument('--lr-sites', type=int, default=8, help='collision sites per energy')
    ap.add_argument('--lr-tau', type=float, default=30.0, help='optical depth of the dead zone')
    ap.add_argument('--lr-active', type=float, default=200.0, help='scored length of a long ray [cm]')
    ap.add_argument('--lr-band-rays', type=int, default=0,
                    help='band sweep rays per generation for the running control flux')
    ap.add_argument('--lr-prior', type=int, default=25,
                    help="weight of the build's averaged flux in the running control flux (sweeps)")
    ap.add_argument('--lane-chunk', type=float, default=0.0,
                    help='exact cancellation of the children of long-ray points against '
                         'their lanes, in chunks of this length (0: off)')
    ap.add_argument('--lane-group', type=int, default=32, help='chunks per lane group')
    ap.add_argument('--mu-is', type=int, default=0,
                    help='backward and add-back incident cosines importance-sampled from the elastic '
                         'kernel on this many cosine bins (0: stratified uniform)')
    ap.add_argument('--lane-boost', type=float, nargs=3, default=None, metavar=('E_LO', 'E_HI', 'B'),
                    help='multiply the long rays\' lane-energy density by B in [E_LO, E_HI) eV')
    ap.add_argument('--lifted-proposal', type=float, default=0.0,
                    help='backward and hybrid add-back states: this fraction from the lifted '
                         '(resonance-resolved) scattering emission per lift fine bin')
    ap.add_argument('--fdiag', default=None,
                    help='directory for the flight diagnostics (fdiag.py): per-generation balance '
                         'decomposition, group statistics, snapshots')
    ap.add_argument('--fdiag-snaps', type=int, nargs='*', default=[45, 70, 99])
    ap.add_argument('--const-fixed', default=None,
                    help='with --const-balance: JSON of the frozen-field constants X, L (and the cone '
                         "correction's), estimated once and reused (written first if missing); exact")
    ap.add_argument('--const-fixed-samples', type=int, default=1000,
                    help='--const-fixed: draws of each constant when the file is written')
    ap.add_argument('--const-balance', action='store_true',
                    help='load-balanced on-the-fly field constants (balance_ctl), with the dedicated '
                         'estimators also in the MG-field mode')
    ap.add_argument('--vr-adjoint', default=None, metavar='FILE',
                    help='variational estimator (patch 0097): low-order generalized adjoint of the fuel '
                         'capture ratio with its P1 moment (vr_adjoint.py), built on fixed random rays if '
                         'FILE is missing; scored in diag[\'vr\'], changes no particle')
    ap.add_argument('--vr-rays', type=int, default=600)
    ap.add_argument('--vr-J', type=int, default=4)
    ap.add_argument('--vr-mode', default='p1', choices=['p1', 'p0'])
    ap.add_argument('--vr-field-points', type=int, default=4000)
    ap.add_argument('--vr-build-only', action='store_true')
    ap.add_argument('--vr-r0-batches', type=int, default=40)
    ap.add_argument('--vr-trace', type=int, nargs=2, default=None, metavar=('M', 'J'),
                    help='also score the traced trial importance (M collision points, J children)')
    ap.add_argument('--vr-trace-tau', type=float, default=12.0)
    ap.add_argument('--vr-lane', nargs=2, default=None, metavar=('RESOLVE_DIR', 'LANES_NPZ'),
                    help='directional trial importance: the lane adjoint along each line (patch 0099); '
                         'with a RESOLVE --vr-adjoint')
    ap.add_argument('--vr-lane-mj', type=int, nargs=2, default=(2, 2), metavar=('M', 'J'))
    ap.add_argument('--vr-lane-sub', type=int, default=20000, help='bank states traced per generation')
    ap.add_argument('--vr-lane-q', type=int, default=0, help='fresh field states per generation (diagnostic)')
    ap.add_argument('--vr-lane-inj', type=int, default=20000, help='injected particles traced per generation')
    ap.add_argument('--vr-r0', nargs=3, default=None, metavar=('OUT', 'BATCHES', 'POINTS'))
    ap.add_argument('--vr-addback-imp', action='store_true',
                    help='with a RESOLVE --vr-adjoint: the add-back proposal follows |r| |u| (the low-order '
                         'adjoint replaces --state-importance)')
    ap.add_argument('--vr-bank-prop', type=float, default=0.0,
                    help='share of the add-back proposal drawn from the incoming bank\'s absolute weight per '
                         'cell (times |u| with --vr-addback-imp): residual states along the bank')
    ap.add_argument('--sm-importance', default=None,
                    help='shape importance table for the second-moment accounting (sm_importance.py), built if missing')
    ap.add_argument('--sm-control', type=int, default=0, metavar='J',
                    help='bank control: expected children importance of every flight with J outcome samples '
                         '(FlightPropagator::expect_multi); recorded in diag[\'sm\'][\'children_exp\']')
    ap.add_argument('--sm-build', type=int, nargs=2, default=[192, 40000], metavar=('N_CELL', 'N_BIRTH'),
                    help='histories per (region, energy bin) cell and fission births for the --sm-importance build')
    ap.add_argument('--p1-table', default=None,
                    help='gate P1 (round 21): per-region importance tables (gates/p1_tables.py); logs '
                         'sum_s w_s u_j(s) over every generation\'s injection (rows p1_inj)')
    ap.add_argument('--importance', default=None,
                    help='MG importance file (mg_adjoint.py) for importance diagnostics')
    ap.add_argument('--imp-expect', action='store_true',
                    help='with --importance: expected-value pass of every flown bank')
    ap.add_argument('--imp-learn', type=int, default=0,
                    help='learn a (material, fine bin) importance correction over this many generations')
    ap.add_argument('--imp-alpha', type=float, default=0.3)
    ap.add_argument('--imp-J', type=int, default=4,
                    help='shadow collisions per cell instance in the expected-value pass')
    ap.add_argument('--ray-qoi', action='store_true',
                    help='fuel-region nu-fission rates with the field part on the residual rays (MG low part + first-flight difference)')
    ap.add_argument('--qoi-active', action='store_true',
                    help='regional tallies: running field part (load balanced) and on-the-fly active '
                         'averages with batch-means uncertainty')
    ap.add_argument('--mg-lifts', default=None, help='MG field: lift file to use instead of the CE-tallied one')
    ap.add_argument('--lr-pair', action='store_true',
                    help='paired long rays: dead + active + dead traced once, swept both ways')
    ap.add_argument('--mg-split', nargs=2, default=None, metavar=('NPZ', 'KEY'),
                    help='MG field: band split of the control [R, G, NL] from NPZ[KEY]')
    ap.add_argument('--mg-stride', type=int, default=1,
                    help='MG field: the multigroup lanes ride on every this-many-th residual ray')
    ap.add_argument('--mg-match', action='store_true',
                    help='MG field: collision-matched control (per material and group)')
    ap.add_argument('--split-f', type=float, default=0.0,
                    help='long rays: site points heavier than this multiple of the previous '
                         "generation's mean point weight emit several independent outgoing draws")
    ap.add_argument('--site-res', type=float, default=None, metavar='EPS',
                    help='long rays: site density proportional to a bound on the residual '
                         'integrand, plus EPS times the flux bound')
    ap.add_argument('--lane-adapt', type=float, default=0.0,
                    help='long rays: this share of the lane-energy proposal from a lagged running '
                         'estimate of sqrt(E[M^2|E]) per lift fine bin (M: lane site mass)')
    ap.add_argument('--site-expo', action='store_true',
                    help='long rays: site position within a segment from the exponential mixture '
                         'of the site-density integrand instead of uniform')
    ap.add_argument('--resolve-field', default=None,
                    help='directory of a RESOLVE low order (resolve_build.py): its field, lifts and '
                         'volumes replace the MG field\'s')
    ap.add_argument('--resolve-control', type=int, default=0, metavar='RAYS',
                    help='with --resolve-field: the rays\' control is the RESOLVE lane flux of the loaded '
                         'field (a lane sweep of RAYS rays), decoded onto the bands, fixed for the run')
    ap.add_argument('--completion', type=float, nargs=2, default=None, metavar=('E_C', 'IMP'),
                    help='analog completion region below E_C (eV): bank flights there continue their '
                         'histories while below E_C, are drawn IMP times more often (exact), and are '
                         'tallied by collisions; use with a field whose scattering emission is zero '
                         'below E_C (field_cut.py)')
    ap.add_argument('--fixed-control', default=None,
                    help='a fixed control for the rays (.npy, region-integrated band fluxes per unit '
                         'amplitude [R, lanes], e.g. resolve_cc.py control.npy)')
    ap.add_argument('--bank-path-tally', type=float, nargs=2, default=None, metavar=('RR_TAU', 'RR_P'),
                    help='also tally the flights\' regional nu-fission by track length and by expected '
                         'value along each straight path (roulette every RR_TAU optical depths, survival RR_P)')
    ap.add_argument('--bank-tally', choices=['coll', 'tl', 'ev'], default='coll',
                    help='estimator of the bank part of the regional rates (tl, ev need --bank-path-tally)')
    ap.add_argument('--bank-sort', choices=['none', 'region'], default='none',
                    help='order of the bank before the systematic flight selection: region sorts by '
                         '(field region, sign, energy), which stratifies the comb by region')
    ap.add_argument('--flight-systematic', action='store_true',
                    help='systematic parent selection of the bank flights (every equal-weight '
                         'parent flown once when N_delta = N_B) instead of multinomial')
    ap.add_argument('--state-importance', default=None,
                    help='npz of the pin-shape importance table of add-back states (built if missing)')
    ap.add_argument('--hyb-p1', default=None,
                    help='q1_sub.npz (resolve_cc.py --p1): first-moment control of the hybrid add-back, '
                         'subtracted at its states and booked back as antithetic dipoles (exact)')
    ap.add_argument('--hyb-p1-n', type=int, default=0, help='dipole count (default: half the states)')
    ap.add_argument('--field-p1', default=None,
                    help='q1_sub.npz (resolve_cc.py --p1): first-moment part of the field\'s scattering emission, '
                         '3 u.q1 / (4 pi V dE), carried as part of the control\'s correction C (cone.h) by the '
                         'add-back\'s lines and state term and by its own first-flight constants (exact)')
    ap.add_argument('--field-p1-scale', type=float, default=1.0, help='scale of the first-moment part')
    ap.add_argument('--field-p1-ff', type=int, default=5000,
                    help='samples per generation of the first-moment part\'s first-flight constants')
    ap.add_argument('--field-p1-emax', type=float, default=4.0e4,
                    help='first-moment part only below this energy (the add-back carries elastic scattering)')
    ap.add_argument('--field-p1-fuel', action='store_true', help='also in the fuel regions (default: moderator only)')
    ap.add_argument('--field-p1-births', type=int, default=5000,
                    help='first-flight samples per generation for the fission births of the first-moment part')
    ap.add_argument('--field-p2', action='store_true',
                    help='with --field-p1: also the second-moment part (q2 of resolve_cc.py --p1 --p2)')
    ap.add_argument('--lr-fcur', default=None,
                    help='control current [3, R, bands] (resolve_cc.py --p1, control_J.npy) at the '
                         'control\'s scale: first-moment control of the fission tag\'s T2 on the long '
                         'rays (exact, its image is zero)')
    ap.add_argument('--state-imp-build', type=int, nargs=2, default=(192, 16), metavar=('STATES', 'HISTORIES'),
                    help='states per cell and histories per half-batch when the importance table is built '
                         '(the built table is smoothed, shape_importance.smooth)')
    ap.add_argument('--state-imp-response', choices=['shape', 'capture'], default='shape',
                    help='response of the add-back importance table when it is built (--state-importance FILE '
                         'missing): shape = the pin fission shape (shape_importance.py, default); capture = the '
                         '--qoi-capture nuclide\'s regional capture per neutron produced (round 18)')
    ap.add_argument('--state-imp-pool-above', type=float, default=None,
                    help='energy (eV) above which the built table is pooled over radial classes '
                         '(default 1 eV for shape, 1e5 eV for capture, whose position dependence in the '
                         'resonance range is the point)')
    ap.add_argument('--state-imp-build-only', action='store_true',
                    help='build the --state-importance table if it is missing and exit (campaigns build it once, '
                         'before the replicas, so that parallel runs do not race to write it)')
    ap.add_argument('--state-imp-capture-total', type=float, default=0.3511,
                    help='--state-imp-response capture: the response per neutron produced, spread over the fuel '
                         'regions by volume for the relative sensitivities (any value keeps the run exact)')
    ap.add_argument('--state-imp-mix', type=float, default=1.0,
                    help='weight of the importance-weighted proposal in a mixture with the unweighted '
                         'one (1: importance only)')
    ap.add_argument('--state-imp-gamma', type=float, default=1.0,
                    help='exponent of the importance in the add-back proposal')
    ap.add_argument('--adapt-beta', type=float, default=0.5,
                    help='share of the lagged per-cell estimate in the adaptive proposal')
    ap.add_argument('--adapt-proposal', action='store_true',
                    help='backward and hybrid add-back states from a defensive mixture of the '
                         'base proposal and a lagged per-cell RMS of the estimate')
    ap.add_argument('--hybrid-skip', type=float, nargs=3, default=None, metavar=('MAT', 'E_LO', 'E_HI'),
                    help='no hybrid control at sites of material index MAT with lane energy in '
                         '[E_LO, E_HI) eV (those keep the flat control on the rays)')
    ap.add_argument('--hybrid-inc', type=int, nargs=2, default=None, metavar=('N', 'M'),
                    help='hybrid near part by incident-first sampling: N states, M rotations about Omega\'')
    ap.add_argument('--hybrid-t34', type=float, default=0.0,
                    help='absorb tag-s T3 + T4 into the hybrid add-back states (proposal share of |T3 + T4|)')
    ap.add_argument('--qoi-band-rays', type=int, default=0,
                    help='with --ray-qoi: band-lane decomposition L_b + D_b of the pin rates, L_b from '
                         'this many band-sweep rays per tag and generation (accumulated)')
    ap.add_argument('--qoi-nr', type=float, nargs='*', default=[],
                    help='with --ray-qoi: paired tally-only lifts with the narrow-resonance shape '
                         '1/(Sigma_t + Sigma_e) within each fine bin, one per escape cross section given')
    ap.add_argument('--qoi-lifts', default=None,
                    help='with --ray-qoi: a second lift set for the pin tally decomposition L + D (any '
                         'fixed lifts are exact), reported as L2_gen, D2_gen')
    ap.add_argument('--x2-bit', action='store_true',
                    help='per-lineage phase of the exact reweightings: every generation reweights the '
                         'candidates whose intermediates carry their analog weight; records whose '
                         'children were reweighted leave the next sums (exact, replaces --x2-alternate)')
    ap.add_argument('--x2-period', type=int, default=2,
                    help='with --x2-alternate, reweight on one generation in every x2_period (exact for any '
                         'period of at least two: the intermediates of every reweighted generation are analog)')
    ap.add_argument('--x2-alternate', action='store_true',
                    help='two-collision reweighting on every other generation only (diagnostic: no '
                         'reweighted intermediates)')
    ap.add_argument('--lane-union', type=int, default=0,
                    help='union groups of this size over the bank flights and the lane chunks '
                         '(both kernels evaluated for every candidate of a group); 0 off')
    ap.add_argument('--lane-ekey', type=float, default=10.0,
                    help='lane chunk groups: energy keys per decade')
    ap.add_argument('--ray-floor', type=float, default=0.0,
                    help='share of the long rays\' energy proposal from a static floor (half emission, '
                         'half uniform in lethargy; exact)')
    ap.add_argument('--hyb-floor', type=float, default=0.0,
                    help='share of the add-back states uniform in volume and lethargy over all cells '
                         '(defensive floor of the state proposal; exact)')
    ap.add_argument('--qoi-mix', type=float, default=0.0,
                    help='with --lr-qoi-k: share of the tally-only energies\' proposal from the static '
                         'emission proposal (defensive mixture with the rays\' adapted one; exact)')
    ap.add_argument('--d-beta', type=float, default=0.0,
                    help='with --ray-qoi: share of the long rays\' energies drawn from the lagged rms of the '
                         'pin difference term per fine bin (exact, the rays divide by the realized density)')
    ap.add_argument('--lr-lhs', type=int, default=0,
                    help='Latin hypercube over the long rays (bit 1 energies, bit 2 directions; bit 4 randomized Halton starts and directions; '
                         'bit 16 the tally-only energies of the difference term, stratified across rays); each '
                         'ray stays marginally iid, so the residual and the pin difference term are exact')
    ap.add_argument('--fast-pin', type=float, nargs=10, default=None,
                    metavar=('X0', 'X1', 'Y0', 'Y1', 'Z0', 'Z1', 'CX', 'CY', 'R', 'NXY'),
                    help='exact fast tracer for an axially invariant single-pin cell with reflective '
                         'faces and an NXY x NXY source-region mesh (tracer.h, FastPin)')
    ap.add_argument('--hybrid-sys', action='store_true',
                    help='systematic placement of the add-back states over the region-major cell order '
                         '(exact: expected counts unchanged)')
    ap.add_argument('--hybrid-anti', action='store_true',
                    help='antithetic add-back directions: each primary state paired with the opposite '
                         'direction at the same position and energy; exact')
    ap.add_argument('--hybrid-dirs', type=int, default=1,
                    help='direction clusters of the add-back: each primary position and energy carries K '
                         'directions of a randomly rotated K-point spherical set (Nz counts every state); exact')
    ap.add_argument('--null-inject', type=float, default=0.0, metavar='ETA',
                    help='variance-law probe (round 23): add ETA (A - B) to every generation\'s injection, A and B '
                         'independent unbiased resamples (|w|-proportional, as many particles as the injection) of '
                         'the injection itself; zero mean given the injection, so exact, and the injected absolute '
                         'weight grows to (1 + 2 ETA) W_I with the injection\'s own phase-space shape')
    ap.add_argument('--balance', default='', metavar='PARTS',
                    help='exact balancing of the bank\'s coarse nets (round 25, balance.py): comma-separated from '
                         'inj (the injection\'s nets per cell at their law, --balance-law), child (the flights\' '
                         'children at their expectation given the flown sites) and comb (the comb on the sorted bank)')
    ap.add_argument('--balance-law', default=None, metavar='NPZ',
                    help='the injection\'s coarse law (gates/balance_law.py)')
    ap.add_argument('--balance-bins', type=int, default=0, metavar='N',
                    help='lethargy bins of the children\'s cells, added to the six coarse bands (0: the bands alone)')
    ap.add_argument('--field-scale', type=float, default=1.0, metavar='RHO',
                    help='ORACLE, biased mean: the variance a field with an RHO times smaller residual would leave '
                         '(balance.py; needs --balance-law)')
    ap.add_argument('--x2-every', action='store_true',
                    help='two-collision reweighting on every generation (overrides --x2-alternate; round 23 sweep)')
    ap.add_argument('--row', type=int, default=1, metavar='N',
                    help='lattice scaling (row.py): a row of N copies of the fast pin cell along x, '
                         'reflective only at its ends; the injection is spread uniformly over the pins and '
                         'the bank flies in the row (exact); per-pin rates in ray_qoi B_pin_gen')
    ap.add_argument('--row-rebalance', choices=('off', 'mean'), default='off',
                    help="coarse rebalance of the bank's signed weight per (pin, tag) before the comb "
                         "(row.py; 'mean': to the pins' mean, the coarse solution of identical pins)")
    ap.add_argument('--ff-cond', type=int, default=0,
                    help='1: conditioned first flight of the fresh injection: before the comb, every fresh '
                         '(lineage age 0) particle books w times the expected-value first-flight pin tally '
                         'along its own direction, and its combed copies are flown without being tallied '
                         '(exact; the bank tally then scores from the second flight on)')
    ap.add_argument('--hybrid-fan', type=float, nargs=2, default=None, metavar=('K', 'DELTA'),
                    help='energy fan of the add-back: K - 1 siblings of each primary state at its '
                         'position and direction, lethargy offsets U(-DELTA, DELTA); exact (summed densities)')
    ap.add_argument('--hybrid-rqmc', choices=('gen', 'seq'), default=None,
                    help='randomized QMC add-back states: one Owen-scrambled Sobol point per primary state '
                         '(cell by inverse CDF over the region-major order, position, energy, direction, '
                         'and the rotation of its line set); gen: a fresh scrambling per generation, seq: one '
                         'scrambled sequence across generations; exact')
    ap.add_argument('--hybrid-lines', type=float, nargs=4, default=None, metavar=('RATIO', 'MMIN', 'MMAX', 'START'),
                    help='state-dependent line counts M ~ l^(RATIO/2) per (material, energy cell of 4 per decade), '
                         'l the lagged mean importance-weighted line variance of a state weight (RATIO = 1: '
                         'the fixed-budget optimum), normalized to the mean M of --hybrid, clipped to '
                         '[MMIN, MMAX], from generation START on; exact')
    ap.add_argument('--hybrid-rim', type=float, nargs=7, default=None,
                    metavar=('GAMMA', 'DELTA', 'R', 'CX', 'CY', 'Z0', 'Z1'),
                    help='share GAMMA of the add-back states uniform in the surface shell R-DELTA<r<R of a '
                         'z-cylinder (fuel), weighted by the summed density of both batches; exact')
    ap.add_argument('--hybrid-shadow', nargs=2, default=None, metavar=('BETA', 'NPZ'),
                    help='add-back state proposal mixed (weight BETA) with the fuel elastic resonance '
                         'shadow V_r int S(E) dE/E of NPZ (E, S); exact')
    ap.add_argument('--hybrid-allimg', action='store_true',
                    help='add-back sums every elastic image per backward direction')
    ap.add_argument('--hybrid-ce', action='store_true',
                    help='hybrid near sweep in continuous energy (exact CE propagation of the '
                         'depth-D control, needs T1=1)')
    ap.add_argument('--hybrid-reflect', action='store_true',
                    help='with --hybrid-inc: also the reflected incident direction at its image energy')
    ap.add_argument('--site-alloc', type=float, default=0.0,
                    help='mass-proportional site counts: reference site weight = this x mean lane bound')
    ap.add_argument('--site-nmax', type=int, default=16)
    ap.add_argument('--hybrid-table', type=int, nargs=3, default=None, metavar=('NX', 'NY', 'NPHI'),
                    help='hybrid control from tabulated ordered paths (path_table.h) on NX x NY '
                         'position and NPHI azimuth bins, for the rays and the add-back')
    ap.add_argument('--hybrid', type=float, nargs=4, default=None, metavar=('D', 'T1', 'NZ', 'M'),
                    help='hybrid forward control: depth-D band control on the rays (T1=1 adds '
                         'its tangent-linear CE correction), add-back at NZ states by M '
                         'backward lines of length D')
    ap.add_argument('--x2-sign-balance', action='store_true',
                    help='two-collision groups interleave the signs by mass within each '
                         '(energy, FSR) stratum')
    ap.add_argument('--x2-skip-same-sign', action='store_true',
                    help='two-collision kernel: skip the candidates of groups whose records all '
                         'have one sign (exact; they remove no absolute weight in expectation)')
    ap.add_argument('--lr-qoi-fissile', action='store_true',
                    help='tally-only ray records only in regions with nu-fission (memory)')
    ap.add_argument('--comp-entries', type=int, default=0,
                    help='with --completion: compress the bank entries below E_c separately to this '
                         'many sites, each flown once (importance set per generation)')
    ap.add_argument('--place-cap', type=int, default=0,
                    help='at most this many particles per placed term (T3, T4) and tag (0: no cap)')
    ap.add_argument('--f-iid', action='store_true',
                    help='place the fission bracket term (T4, f) with independent energy bins per '
                         'region (pk 2, a smooth table law for --x1-births)')
    ap.add_argument('--x1-births', action='store_true',
                    help='with --x1-placed: fission births with their analog weight join the groups '
                         'as smooth parents (emission law chi(E | E_in), exact)')
    ap.add_argument('--x1-placed', type=int, default=0,
                    help='exact one-collision cancellation of the children of placed (T3, '
                         'T4) particles, groups of this size (0: off)')
    ap.add_argument('--lr-t2-band', type=int, nargs=3, default=None, metavar=('RAYS', 'SITES', 'BANDS'),
                    help='T2 on band rays (rays, sites per ray, bands per group; 0 all) with their '
                         'band-flux tally as the running control; the long rays sample T1 only')
    ap.add_argument('--lr-lane-control', action='store_true',
                    help='running control flux from the residual rays\' own band lanes (no sweeps)')
    ap.add_argument('--lr-running-constants', action='store_true',
                    help='field production X and loss L from the residual rays\' CE lanes each '
                         'generation (active averaged by the balance sums) instead of constants')
    ap.add_argument('--lr-control-amp', choices=['abar', 'b'], default='abar',
                    help='amplitude of the control flux in T2, T3, T4 (any value is exact)')
    ap.add_argument('--lr-combine-t34', action='store_true',
                    help='net T3 and T4 cell by cell on the sub-bins before placement')
    ap.add_argument('--lr-refresh', type=int, default=1,
                    help='refresh the running control (and T3, T4) every this many sweeps')
    ap.add_argument('--lr-merge', type=int, default=1,
                    help='T1/T2 draws: 1 shared when the signs differ, 0 independent, 2 always shared')
    ap.add_argument('--lr-data-term', default='4_2_8', help='data term tables (data_term.py tag)')
    ap.add_argument('--exact-pool', type=int, default=0,
                    help='pooled exact cancellation (exact_pool.py): one deterministic mixture of '
                         'size G over the rays of the elastic points and the grandparents of the '
                         'elastic grandchildren (needs --exact-scatter --exact-general)')
    ap.add_argument('--x2-label', action='store_true',
                    help='two-collision kernel: candidates carry their second flight\'s image')
    ap.add_argument('--x2-order', choices=['zone', 'fsr', 'fsrdir'], default='zone',
                    help='record order within an energy bin: zone/position or FSR')
    ap.add_argument('--x2-per-decade', type=int, default=2,
                    help='energy bins per decade in the two-collision record order')
    ap.add_argument('--exact-general', action='store_true',
                    help='--exact-scatter for any nuclides and materials and all energies')
    ap.add_argument('--exact-ock', type=int, default=0,
                    help='group size of the exact one-collision cancellation of the elastic '
                         'children of a freshly netted bank (exact_ock.py; band_bp)')
    ap.add_argument('--ock-dmax', type=float, default=2.0)
    ap.add_argument('--net-every', type=int, default=1,
                    help='apply netting every this many generations')
    ap.add_argument('--placement', choices=['field', 'empirical'], default='field',
                    help='where netting places re-sampled particles within a bin')
    ap.add_argument('--b-fixed', type=float, nargs=2, default=[1.0, 1.0],
                    help='the fixed amplitudes b = (b_s, b_f) (diagnostics: the result must not depend on them)')
    ap.add_argument('--amp-gamma', type=float, default=None,
                    help='with --amplitudes blend: b = b_kratio + gamma (b_matched - b_kratio)')
    ap.add_argument('--amplitudes', choices=['fixed', 'follow', 'kratio', 'matched', 'blend', 'bankfb'], default='fixed',
                    help='field amplitudes b: fixed (1, 1), follow a (b = a; drifts: a random '
                         'walk with no anchor), or kratio (1, k_field / k_n)')
    ap.add_argument('--field-production', type=int, default=0,
                    help='backward points per generation of the direct estimate of the '
                         "field's fission production (0: through the fission residual)")
    ap.add_argument('--amp-gamma-f', type=float, default=None,
                    help='--amplitudes bankfb: share for the fission tag (default: --amp-gamma)')
    ap.add_argument('--k-fixed', type=float, default=0.0,
                    help="--k-update fixed: the eigenvalue held at this value from the first generation (patch 0104)")
    ap.add_argument('--k-update', choices=['production', 'balance', 'fixed'], default='production',
                    help='eigenvalue update (driver.Config.k_update)')
    ap.add_argument('--balance-window', type=int, default=0,
                    help='generations in the balance sums (0: all)')
    ap.add_argument('--balance-reset', type=int, default=-1,
                    help='generation at which the balance sums restart (-1: never)')
    ap.add_argument('--field-loss', type=int, default=5000,
                    help="backward points per generation of the field's net loss rate "
                         '(balance update)')
    ap.add_argument('--forward-rays', type=int, default=40_000,
                    help='rays per generation of the forward residual (variant forward)')
    ap.add_argument('--forward-energies', type=int, default=8,
                    help='energies per ray of the forward residual')
    ap.add_argument('--forward-n-out', type=int, nargs=2, default=[1, 0],
                    help='forced scatterings and fissions per material and source energy '
                         '(0 fissions: as many as scatterings)')
    ap.add_argument('--forward-mg-rays', type=int, default=10_000,
                    help='multigroup-only rays per generation (0: the multigroup '
                         'identities of the field, biased by its convergence)')
    ap.add_argument('--mg-flux', nargs='+', default=None,
                    help='files of multigroup_deposits.py (the uncollided multigroup '
                         'fluxes of the field from random ray sweeps); replica r uses '
                         'file r modulo their number, for M instead of multigroup-only '
                         'rays, and its time is added to the replica time')
    ap.add_argument('--n-control', type=int, default=4000,
                    help='particles per generation carrying the control term (bcv)')
    ap.add_argument('--loss-estimator', choices=['backward', 'forward'], default='backward',
                    help="estimator of the field's net loss: backward points "
                         '(rmc.field_production) or forward rays integrated analytically '
                         '(rmc.field_first_flight_rates; --field-loss is then the number '
                         'of rays)')
    ap.add_argument('--field-constants', default=None,
                    help="JSON file with the field's production X and net loss L per "
                         'source tag (field_constants.py); replaces the per-generation '
                         'estimates')
    ap.add_argument('--collision-production', action='store_true',
                    help="the bank's fission production from the flights' collision "
                         'estimator')
    ap.add_argument('--macrostep', type=int, default=1,
                    help='history macrostep m (driver.Config.macrostep): normalize, update k and the amplitudes '
                         'only every m generations')
    ap.add_argument('--damping', type=float, default=1.0,
                    help='normalization damping (driver.Config.damping)')
    ap.add_argument('--seed-base', type=int, default=2000,
                    help='replica r uses seed seed-base + r')
    ap.add_argument('--coarsen', type=int, nargs=2, default=[3, 3],
                    help='zones per axis of the netting representation')
    ap.add_argument('--tally-mg-points', type=int, default=0,
                    help='points of the one-off MG low tally (0: CE field tally only)')
    ap.add_argument('--reference', action='store_true')
    ap.add_argument('--ref-particles', type=int, default=20_000)
    ap.add_argument('--ref-batches', type=int, default=120)
    ap.add_argument('--ref-inactive', type=int, default=20)
    ap.add_argument('--ref-seed-base', type=int, default=101,
                    help='reference replica r uses seed ref-seed-base + r')
    ap.add_argument('--out', default=None)
    ap.add_argument('--field-groups', default=None,
                    help='field of field_variants.field_files with this group structure '
                         '(default: the 8-group field of the controlled study)')
    ap.add_argument('--mgxs-particles', type=int, default=20_000)
    ap.add_argument('--fine-lifts', type=int, nargs='+', default=None,
                    help='fine lift bins per group (fine_lifts.py)')
    ap.add_argument('--zone-lifts', type=int, nargs=2, default=None,
                    help='lifts per zone (fuel rings, graphite rings) from zone_lifts.py')
    ap.add_argument('--field-mesh', type=int, default=problems.MESH_N,
                    help='source-region mesh per side of the field variant')
    ap.add_argument('--band-field', default='32x16',
                    help='windows x levels of the band field (variant band; band_field.py '
                         'build and bracket first)')
    ap.add_argument('--on-band-field', action='store_true',
                    help='run any variant on the band field of --band-field')
    ap.add_argument('--band-n1', type=float, default=0.25,
                    help='CE non-elastic points (part 1) per tag-s point (variant band)')
    ap.add_argument('--band-rays', type=int, default=0,
                    help="band sweep rays per source tag and generation for the bracket's "
                         'running means (variant band; 0: the precomputed bracket.npz, '
                         'whose error is then shared by every replica)')
    ap.add_argument('--band-angular', action='store_true',
                    help="diagnostic: spread the bracket's partner emission over the direction "
                         "bins as the partner's points are, instead of evenly")
    ap.add_argument('--band-sample', type=int, default=0,
                    help='bands per group carried by each bracket ray (0: all)')
    ap.add_argument('--fission-group', type=float, nargs=2, default=[8, 3.0], metavar=('G', 'DMAX'),
                    help='grouped fission cancellation: group size and longest reweighted child flight (cm)')
    ap.add_argument('--exact-fission', action='store_true',
                    help='band_exact: grouped cancellation at fission births (G8.10)')
    ap.add_argument('--exact-scatter', action='store_true',
                    help='band_exact: two-collision grouped weights of elastic grandchildren in graphite')
    ap.add_argument('--x2', type=float, nargs=3, default=[2.0, 2.0, 8],
                    help='two-collision: s_max, d_max (cm), group size')
    ap.add_argument('--diag', default=None,
                    help='directory for per-generation accounting and particle snapshots '
                         '(diagnostics.py; band variant)')
    ap.add_argument('--diag-snaps', type=int, nargs='*', default=[0, 1, 2, 5, 10, 20, 40, 41, 60, 99],
                    help='generations of replica 0 saved as particle snapshots')
    ap.add_argument('--frozen-sweeps', type=int, default=1000,
                    help='frozen_mg: random ray sweeps of the field for the precomputed bracket')
    ap.add_argument('--tandem-rays', type=int, default=10,
                    help='tandem variants: rays of the low-order sweep per generation (band: tag-s '
                         'source rays, tag f a quarter; multigroup: rays per random ray batch)')
    ap.add_argument('--f-energy-importance', type=float, default=0.0,
                    help='forward points: probability of drawing a tag-f source energy from the '
                         'lift times the first-collision fission yield (0: off)')
    ap.add_argument('--run-name', default=None,
                    help='name of the working subdirectory (default: the variant), so '
                         'that runs of one variant can run at once')
    args = ap.parse_args()
    if args.x2_every:
        args.x2_alternate = False

    if args.field_groups:
        import field_variants as fv
        w, files, k_mg = fv.field_files(args.work, args.field_groups, args.mgxs_particles,
                                        n_per_side=args.field_mesh)
    else:
        w, files, k_mg = cs.exact_volume_files(args.work)
    if args.fine_lifts:
        import fine_lifts as fl
        base = (w, files, k_mg) if args.field_groups else None
        w, files, k_mg = fl.fine_lift_files(args.work, args.fine_lifts, base=base)
    if args.zone_lifts:
        import zone_lifts as zl
        w, files, k_mg = zl.zone_lift_files(args.work, tuple(args.zone_lifts))
    band = None
    is_band = bool(VARIANTS[args.variant].get('band'))
    tandem_kind = VARIANTS[args.variant].get('tandem')
    mg_files = dict(files)
    if tandem_kind == 'band':
        is_band = False
        args.on_band_field = True
    if is_band or args.on_band_field:
        import band_field as bfm
        bshape = tuple(map(int, args.band_field.split('x')))
        if not args.mg_field:
            files = bfm.band_files(files, *bshape)
        with h5py.File(files['field']) as f:
            k_mg = float(f.attrs['k_mg'])
        band = bshape if is_band else None
    if args.reference:
        res = reference(w.model, w.mesh, files, files['work'] / f"stage8_reference{'_' + args.run_name if args.run_name else ''}",
                        args.ref_particles, args.ref_batches, args.ref_inactive,
                        args.replicas, seed_base=args.ref_seed_base)
        Path(args.out or 'stage8_reference.json').write_text(json.dumps(res, indent=1))
        return

    if getattr(args, 'resolve_field', None):
        rd = Path(args.resolve_field)
        args.mg_lifts = str(rd / 'rmc_lifts.h5')
        files = dict(files, field=rd / 'rmc_field.h5', volumes=rd / 'rmc_volumes.h5')
        with h5py.File(files['field']) as f_:
            k_mg = float(f_.attrs['k_mg'])
    if getattr(args, 'mg_lifts', None):
        files = dict(files, lifts=Path(args.mg_lifts))
    import openmc.lib.rmc as rmc
    results = []
    out_path = Path(args.out or f'stage8_{args.variant}.json').resolve()
    workdir = files['work'] / f'stage8_{args.run_name or args.variant}'
    session = (pipeline.sweep_session(w.model, w.mesh, files['mgxs'], files['field'], workdir,
                                      rays=args.tandem_rays, batches=100_000)
               if tandem_kind == 'mg' else pipeline.ce_session(w.model, w.mesh, workdir))
    with session:
        rmc.field_load(files['field'], files['lifts'], files['volumes'])
        if getattr(args, 'vr_adjoint', None):
            import vr_adjoint as vra
            if not Path(args.vr_adjoint).exists():
                vra.build(rmc, files['field'], args.vr_adjoint, n_rays=args.vr_rays)
            if args.vr_build_only:
                return
        if args.fast_pin:
            fp_ = args.fast_pin
            rmc.fast_pin_setup(fp_[:6], fp_[6:9], (int(fp_[9]), int(fp_[9])))
        rmc.forward_energy_importance(args.f_energy_importance, 'f')
        rmc.long_ray_set_lhs(args.lr_lhs)
        rmc.long_ray_set_qoi_k(args.lr_qoi_k)
        rmc.long_ray_set_qoi_fissile(args.lr_qoi_fissile)
        if args.qoi_capture:
            import balance_ctl as bctl_
            if args.bank_tally != 'ev':
                raise SystemExit('--qoi-capture needs --bank-tally ev')
            rmc.long_ray_set_qoi_capture(args.qoi_capture)
            bctl_.RayQoi.capture = True
        cone_on = args.cone > 0.0
        if cone_on:
            import cone_setup
            cone_setup.build(rmc, str(args.resolve_field), lam=args.cone, NE=args.cone_ne)
        if args.lattice_cv > 0:
            import cone_setup
            cone_setup.build_lattice_model(rmc, str(args.resolve_field), Mg=args.lattice_cv,
                                          tau_cut=args.lattice_cv_tau)
        _d_beta = float(args.d_beta)
        n_sub = args.n_sub
        if args.fine_groups:
            n_sub = np.full(len(rmc.field_groups()) - 1, args.n_sub)
            n_sub[args.fine_groups] = args.fine_sub
        backend = Stage8Backend(files, w.mesh, {**VARIANTS[args.variant],
                                                'placement': args.placement}, args.N_B,
                                args.tally_points, args.tally_mg_points,
                                n_sub, tuple(args.coarsen))
        backend.k_mg = k_mg
        backend.net_every = args.net_every
        backend.null_eta = float(args.null_inject)
        backend.fuel_index = np.asarray(fuel_regions(files)[0])
        import balance as balmod
        backend.balance = balmod.from_args(backend.rmc, args)
        if args.row > 1:
            import row as rowmod
            if not args.fast_pin:
                raise SystemExit('--row needs --fast-pin')
            bad_ = [n_ for n_, v_ in (('--exact-pool', getattr(args, 'exact_pool', 0)),
                                       ('--lane-union', args.lane_union), ('--lane-chunk', args.lane_chunk),
                                       ('--ff-cond', args.ff_cond), ('--x1-placed', args.x1_placed),
                                       ('--vr-adjoint', getattr(args, 'vr_adjoint', None)),
                                       ('--exact-points', args.exact_points), ('--exact-ock', args.exact_ock))
                    if v_]
            if bad_ or VARIANTS[args.variant].get('netting') or VARIANTS[args.variant].get('history'):
                raise SystemExit(f'--row: not ported for {bad_ or args.variant} (their records or bins are pin-local)')
            backend.row_info = rowmod.setup(rmc, args.row, args.fast_pin, args.row_rebalance)
            print(f"row: {args.row} pins of pitch {backend.row_info['pitch']} cm from x = {backend.row_info['x0']}, "
                  f"rebalance {args.row_rebalance}", flush=True)
        if args.variant in ('band_exact', 'band_bp', 'band_lr', 'band_lr_net'):
            if args.exact_fission:
                backend.grouped = canc.GroupedFissionCancellation(rmc, backend.rep,
                                                                  d_max=float(args.fission_group[1]),
                                                                  group_size=int(args.fission_group[0]))
            if args.exact_points:
                backend.pck, backend.pck_dmax = args.exact_points, args.pck_dmax
            if args.exact_ock:
                backend.ock, backend.ock_dmax, backend._ock_dens = args.exact_ock, args.ock_dmax, None
            if args.exact_scatter:
                import exact_scatter as ex
                backend.exact2 = ex.graphite_info(rmc, files)
                if args.exact_general:
                    backend.exact2['general'] = True
                backend.x2_s_max, backend.x2_d_max, backend.x2_group = args.x2[0], args.x2[1], int(args.x2[2])
                backend.x2_per_decade = args.x2_per_decade
                backend.x2_label, backend.x2_order = args.x2_label, args.x2_order
                backend.lane_union = args.lane_union
                backend.x2_alternate = args.x2_alternate
                backend.ev_rb = args.ev_rb
                backend.x2_period = args.x2_period
                backend.x2_bit = args.x2_bit
                if args.x2_bit:
                    backend.x2_alternate = False
                    if getattr(backend, 'grouped', None) is not None:
                        backend.grouped.phase_bit = True
        if band is not None:
            if args.net_every != 1 and not VARIANTS[args.variant].get('bracket_particles'):
                raise ValueError('the band variant adds its bracket at every netting')
            ctx = bfm.setup(rmc, files, *band)
            if getattr(args, 'exact_pool', 0):
                import exact_pool as xp
                backend.xpool = xp.PooledCancellation(rmc, backend.rep, ctx['region_mat'], ctx['mats'],
                                                     args.exact_pool, args.x2[0], args.x2[1],
                                                     args.pck_dmax, args.x2_per_decade)
            if VARIANTS[args.variant].get('long_ray'):
                import long_ray as lrm
                base = fl.fine_lift_files(args.work, args.fine_lifts)[1]
                backend.lr = lrm.LongRayResidual(
                    rmc, backend.rep, files, base, ctx, *band, n_rays=args.lr_rays, K=args.lr_K,
                    n_sites=args.lr_sites, tau_dead=args.lr_tau, active=args.lr_active,
                    band_rays=args.lr_band_rays, n_prior=args.lr_prior, merge=args.lr_merge,
                    data_term=args.lr_data_term, chunk_len=args.lane_chunk,
                    lane_group=args.lane_group, refresh_every=args.lr_refresh,
                    lane_control=args.lr_lane_control,
                    t2_band=tuple(args.lr_t2_band) if args.lr_t2_band else None,
                    mg=(dict(mgxs=files['mgxs'], prior_rays=args.mg_prior_rays, match=args.mg_match, stride=args.mg_stride)
                        if args.mg_field else None),
                    backward=(dict(Nz=int(args.backward_s[0]), M=int(args.backward_s[1]),
                                   J=int(args.backward_s[2]), rr_tau=float(args.backward_s[3]),
                                   rays_f=int(args.backward_s[4]), rr_p=0.5, alpha=0.5,
                                   adapt=args.adapt_proposal, lifted=args.lifted_proposal, mu_is=args.mu_is,
                                   carve=(tuple(args.hybrid_skip) if args.hybrid_skip else None))
                              if args.backward_s else None),
                    hybrid=(dict(d=float(args.hybrid[0]), t1=bool(int(args.hybrid[1])),
                                 table=(tuple(args.hybrid_table) if args.hybrid_table else None),
                                 Nz=int(args.hybrid[2]), M=int(args.hybrid[3]), adapt=args.adapt_proposal,
                                 skip=(tuple(args.hybrid_skip) if args.hybrid_skip else None),
                                 lifted=args.lifted_proposal, mu_is=args.mu_is,
                                 **({'t34': args.hybrid_t34} if args.hybrid_t34 > 0 else {}),
                                 ce=args.hybrid_ce, allimg=args.hybrid_allimg,
                                 **({'rim': tuple(args.hybrid_rim)} if args.hybrid_rim else {}),
                                 **({'fan': (int(args.hybrid_fan[0]), float(args.hybrid_fan[1]))}
                                    if args.hybrid_fan else {}),
                                 **({'anti': True} if args.hybrid_anti else {}),
                                 **({'dirs': int(args.hybrid_dirs)} if args.hybrid_dirs > 1 else {}),
                                 **({'sys': True} if args.hybrid_sys else {}),
                                 **({'rqmc': args.hybrid_rqmc} if args.hybrid_rqmc else {}),
                                 **({'lines': tuple(args.hybrid_lines)} if args.hybrid_lines else {}),
                                 **({'shadow': (float(args.hybrid_shadow[0]), args.hybrid_shadow[1])}
                                    if args.hybrid_shadow else {}),
                                 **({'inc': dict(N=int(args.hybrid_inc[0]), M=int(args.hybrid_inc[1]),
                                                 reflect=args.hybrid_reflect, alpha=0.1)}
                                    if args.hybrid_inc else {}))
                            if args.hybrid else None),
                    lane_boost=(tuple(args.lane_boost) if args.lane_boost else None))
                backend.lr_running_constants = args.lr_running_constants
                backend.lr.lane_ekey = args.lane_ekey
                backend.lr.pair = args.lr_pair
                if args.mg_split:
                    # per-material band split of the MG control from band sweeps
                    # of the field's own emission (relift_region.py)
                    backend.lr.set_mg_split(np.load(args.mg_split[0])[args.mg_split[1]].astype(float), files,
                                            match=args.mg_match)
                backend.lr.control_amp = args.lr_control_amp
                backend.lr.adapt_beta = args.adapt_beta
                backend.lr.state_imp_gamma = args.state_imp_gamma
                backend.lr.state_imp_mix = args.state_imp_mix
                if args.hyb_p1:
                    backend.lr.hyb_p1 = np.load(args.hyb_p1)['q1']
                    backend.lr.hyb_p1_n = args.hyb_p1_n
                if args.lr_fcur:
                    backend.lr.f_cur_J = np.load(args.lr_fcur)
                if args.field_p1:
                    d_p1 = np.load(args.field_p1)
                    q1_ = np.array(d_p1['q1'], float)
                    sub_ = np.asarray(d_p1['sub'], float)
                    nb_ = int(np.sum(sub_[1:] <= args.field_p1_emax))
                    q1_, sub_ = q1_[:, :, :nb_], sub_[:nb_ + 1]
                    q2_ = np.array(d_p1['q2'], float)[:, :, :nb_] if args.field_p2 else None
                    if not args.field_p1_fuel:
                        q1_[:, fuel_regions(files)[0], :] = 0.0
                        if q2_ is not None:
                            q2_[:, fuel_regions(files)[0], :] = 0.0
                    rmc.cone_p1_set(q1_, sub_, backend.lr.V, lam=args.field_p1_scale, q2=q2_)
                    backend.p1 = dict(X=0.0, L=0.0, X2=0.0, L2=0.0, R=np.zeros(rmc.field_n_regions()), n=0,
                                      nper=args.field_p1_ff)
                    backend.lr.p1_births = args.field_p1_births
                    print(f'  field P1: |q1| kept {np.abs(q1_).sum() / max(np.abs(d_p1["q1"]).sum(), 1e-300):.3f} '
                          f'of the total, scale {args.field_p1_scale}', flush=True)
                if args.state_importance:
                    import shape_importance as shi
                    sip = Path(args.state_importance)
                    if sip.exists():
                        d_ = np.load(sip)
                        backend.lr.state_imp = dict(table=d_['table'], e_edges=d_['e_edges'], r_edges=d_['r_edges'])
                        if 'region_table' in d_:
                            backend.lr.state_imp['region_table'] = d_['region_table']
                    else:
                        with h5py.File(files['field']) as f_:
                            G_ = f_['group_edges'][()].size - 1
                            mat_ = f_['regions/material_id'][()]
                            vol_ = f_['regions/volume_rr'][()]
                            Qf_ = f_['regions/Q_f'][()].reshape(-1, G_).sum(1)
                        fu_ = np.flatnonzero(mat_ == 1)
                        ns_, nh_ = args.state_imp_build
                        resp_ = args.state_imp_response
                        if resp_ == 'capture' and not args.qoi_capture:
                            raise SystemExit('--state-imp-response capture needs --qoi-capture NUC')
                        pool_ = args.state_imp_pool_above
                        if pool_ is None:
                            pool_ = 1.0e5 if resp_ == 'capture' else 1.0
                        info_ = shi.smooth(shi.build(rmc, backend.lr.rep, Qf_[fu_] * vol_[fu_], fu_,
                                                     backend.lr.region_mat, n_states=ns_, n_hist=nh_,
                                                     response=resp_, capture_nuclide=args.qoi_capture or 'U238',
                                                     capture_total=args.state_imp_capture_total),
                                           pool_above=pool_)
                        np.savez(sip, **{k_: v_ for k_, v_ in info_.items() if k_ != 'time'})
                        backend.lr.state_imp = info_
                        print(f'  {args.state_imp_response} importance table built in {info_["time"]:.0f} s', flush=True)
                    if args.state_imp_build_only:
                        print(f'  --state-imp-build-only: table at {sip}, exiting', flush=True)
                        raise SystemExit(0)
                backend.lr.combine_t34 = args.lr_combine_t34
                backend.x1_placed = args.x1_placed
                backend.x1_births = args.x1_births
                backend.lr.f_iid = args.f_iid
                backend.lr.place_cap = args.place_cap
                backend.x2_skip_same = args.x2_skip_same_sign
                backend.x2_sign_balance = args.x2_sign_balance
                backend.lr.site_expo = args.site_expo
                backend.lr.lane_adapt = args.lane_adapt
                backend.lr.d_beta = float(args.d_beta)
                backend.lr.qoi_mix = float(args.qoi_mix)
                backend.lr.hyb_floor = float(args.hyb_floor)
                backend.lr.ray_floor = float(args.ray_floor)
                backend.lr.site_res = args.site_res
                backend.lr.split_f = args.split_f
                backend.lr.site_alloc = args.site_alloc
                backend.lr.site_nmax = args.site_nmax
                if args.fdiag:
                    import fdiag
                    fuel_idx = [i for i, mid in ctx['mats'].items() if int(mid) == problems.MAT_FUEL][0]
                    backend.fd = fdiag.FlightDiag(rmc, args.fdiag, ctx['region_mat'], fuel_idx,
                                                  snaps=args.fdiag_snaps)
                    backend.fd.const = []
                    backend.fd.region_rows = []
                rmc.set_flight_systematic(args.flight_systematic)
                if args.completion:
                    rmc.set_completion(args.completion[0], args.completion[1])
                    backend.completion = (float(args.completion[0]), float(args.completion[1]))
                    backend.comp_entries = args.comp_entries
                    if getattr(backend, 'lr', None) is not None:
                        backend.lr.comp_Ec, backend.lr.comp_n = float(args.completion[0]), args.comp_entries
                if args.bank_path_tally:
                    rmc.set_flight_path_tally(True, *args.bank_path_tally)
                backend.bank_tally_kind = args.bank_tally
                backend.ff_cond = int(args.ff_cond)
                if args.fixed_control:
                    backend.lr.fixed_control = np.load(args.fixed_control)
                if args.resolve_field and args.resolve_control > 0:
                    import pickle
                    import resolve_lo as rlo
                    with open(Path(args.resolve_field) / 'lo.pkl', 'rb') as fh_:
                        lo_ = pickle.load(fh_)
                    lo_.load(rmc, slot=2)
                    t_c = time.perf_counter()
                    ctl, _ = rlo.control(rmc, lo_, files, None, backend.lr.off, n_rays=args.resolve_control)
                    backend.lr.fixed_control = ctl
                    print(f'  RESOLVE control: {args.resolve_control} lane-sweep rays, '
                          f'{time.perf_counter() - t_c:.1f} s', flush=True)
                backend.bank_sort = args.bank_sort
            else:
                br = np.load(bfm.band_work(files, *band) / 'bracket.npz')
                backend.band_bracket = {key: br[key] for key in ('E', 'P', 'F_s', 'F_f')}
            backend.band_n1 = args.band_n1
            backend.band_rays, backend.band_sample = args.band_rays, args.band_sample
            backend.band_angular = args.band_angular
            if args.band_rays > 0:
                base = fl.fine_lift_files(args.work, args.fine_lifts)[1]
                backend.band_tables = bfm.load_tables(
                    rmc, base, ctx, *band, cache=bfm.band_work(files, *band) / 'tables.pkl')
                backend.band_region_mat = ctx['region_mat']
        if backend.grouped is not None:
            backend.grouped.g, backend.grouped.d_max = args.group_size, args.group_dmax
        backend.fp_points = max(args.field_production, 1)
        backend.fp_external = args.field_production > 0
        backend.fl_points = args.field_loss
        backend.loss_estimator = args.loss_estimator
        backend.fwd_rays, backend.fwd_energies = args.forward_rays, args.forward_energies
        backend.fwd_mg_rays, backend.n_control = args.forward_mg_rays, args.n_control
        backend.fwd_n_out, backend.fwd_n_out_f = args.forward_n_out
        if os.environ.get('RMC_XL_CHECK'):
            # the field's first-flight constants by the backward points and by
            # the forward rays, at large sample sizes (diagnostic, then exit)
            nck = int(os.environ['RMC_XL_CHECK'])
            if os.environ.get('RMC_XL_BACK'):
                # backward points only, hashed seeds, RMC_XL_BACK repetitions
                for rep_ in range(int(os.environ['RMC_XL_BACK'])):
                    sd_ = (2654435761 * (rep_ + 17)) % 2147483647
                    Xb, vXb = rmc.field_production(nck, backend.fp_energies, seed=sd_, cutoff=math.exp(-3))
                    Lb, vLb = rmc.field_production(nck, backend.fp_energies, seed=sd_ + 7, cutoff=math.exp(-3), score='loss')
                    print('XLBACK', json.dumps(dict(Xb=Xb.tolist(), sXb=np.sqrt(vXb).tolist(), Lb=Lb.tolist(),
                                                    sLb=np.sqrt(vLb).tolist())), flush=True)
                raise SystemExit(0)
            for rep_ in range(4):
                Xb, vXb = rmc.field_production(nck, backend.fp_energies, seed=11 + rep_, cutoff=math.exp(-3))
                Lb, vLb = rmc.field_production(nck, backend.fp_energies, seed=101 + rep_, cutoff=math.exp(-3), score='loss')
                Xf, Lf, vXf, vLf = rmc.field_first_flight_rates(nck, 1, seed=1001 + rep_)
                Xf2, Lf2, _, _ = rmc.field_first_flight_rates(nck, 1, seed=1001 + rep_, du=1.00001e-4)
                print('XLCHECK2', json.dumps(dict(Xf_fresh=np.asarray(Xf2).tolist(), Lf_fresh=np.asarray(Lf2).tolist())), flush=True)
                print('XLCHECK', json.dumps(dict(Xb=Xb.tolist(), sXb=np.sqrt(vXb).tolist(), Lb=Lb.tolist(), sLb=np.sqrt(vLb).tolist(),
                                                 Xf=np.asarray(Xf).tolist(), sXf=np.sqrt(vXf).tolist(),
                                                 Lf=np.asarray(Lf).tolist(), sLf=np.sqrt(vLf).tolist())), flush=True)
            raise SystemExit(0)
        if args.field_constants:
            c = json.loads(Path(args.field_constants).read_text())
            backend.constants = dict(X=np.array(c['X']), L=np.array(c['L']))
        ein_table = None
        if args.res_ein is not None:
            import residual_efficiency as reff
            ein_table = reff.incident_table(rmc, files)
        for i, t in enumerate('sf'):
            o = {}
            if t == 's' and ein_table is not None:
                o['Ein_table'] = ein_table
                o['beta_in'] = args.res_ein
            if args.res_beta is not None:
                o['beta'] = args.res_beta
            if args.res_cut is not None:
                o['cutoff'] = math.exp(-args.res_cut)
            if args.res_nd is not None:
                o['n_directions'] = args.res_nd[i]
            if t == 's' and args.res_ko is not None:
                o['n_outgoing'] = args.res_ko
            if t == 's' and args.res_ir is not None:
                o['image_roulette'] = args.res_ir
            backend.res_opts[t] = o
        if tandem_kind:
            import tandem as tdm
            backend.band_n1 = args.band_n1
            backend._booked = {}
            if tandem_kind == 'mg':
                rmc.sweep_init()
                rmc.sweep_iterate(3)
        if args.diag:
            import diagnostics
            from residual_efficiency import E_EDGES
            eta_t = np.load(Path(files['work']) / 'importance_table.npy')
            backend.diag = diagnostics.Diag(rmc, backend.rep, args.diag, args.diag_snaps,
                                            eta_t, E_EDGES)
        for rep in range(args.replicas):
            if backend.diag is not None:
                backend.diag.replica, backend.diag.gen = rep, -1
            if tandem_kind:
                # every replica starts from the initial field
                rmc.field_load(files['field'], files['lifts'], files['volumes'])
                if tandem_kind == 'band':
                    if getattr(backend, 'tandem', None) is None:
                        backend.tandem = tdm.BandTandem(rmc, files, mg_files,
                                                        *map(int, args.band_field.split('x')),
                                                        workdir / 'tandem', args.tandem_rays,
                                                        max(1, args.tandem_rays // 4))
                    else:
                        backend.tandem._set_sources(files)
                        backend.tandem.gen = 0
                        backend.tandem.cost = dict(sweep=0.0, swap=0.0)
                elif VARIANTS[args.variant].get('frozen'):
                    if getattr(backend, 'tandem', None) is None:
                        backend.tandem = tdm.MGFrozen(rmc, files, workdir / 'tandem',
                                                      args.frozen_sweeps, backend.rep)
                        print(f'  multigroup bracket: {args.frozen_sweeps} sweeps in '
                              f'{backend.tandem.precompute_time:.0f} s', flush=True)
                else:
                    batch = getattr(backend, 'tandem', None)
                    backend.tandem = tdm.MGTandem(rmc, files, workdir / 'tandem')
                    if batch is not None:
                        backend.tandem.batch = batch.batch
                tdm.refresh_representation(rmc, backend.rep)
            backend._x2prev = None
            backend._fp_sum, backend._fp_n = np.zeros(2), 0
            backend._fl_sum, backend._fl_n = np.zeros(2), 0
            backend._fwd_d = backend._fwd_m = 0.0
            backend._fwd_n = backend._fwd_mn = 0
            backend._M_fixed, time_mg = None, 0.0
            backend._bsum, backend._bn = (0.0, 0.0), 0
            backend._ang = 0.0
            if args.mg_flux:
                mf = np.load(args.mg_flux[rep % len(args.mg_flux)])
                backend._M_fixed = backend.rep.multigroup_bins(files['field'], mf['phi'])
                time_mg = float(mf['time'])
            cfg = driver.Config(N={'s': args.N, 'f': args.N_f or args.N}, N_delta=args.N_delta,
                                N_B=args.N_B, seed=args.seed_base + rep,
                                damping=args.damping, macrostep=args.macrostep, k_update=args.k_update, k_fixed=args.k_fixed,
                                balance_window=args.balance_window,
                                balance_reset=args.balance_reset,
                                collision_production=args.collision_production,
                                field_production=args.field_production > 0,
                                amplitudes=(driver.FollowAmplitudes()
                                            if args.amplitudes == 'follow'
                                            else driver.KRatioAmplitudes(k_mg)
                                            if args.amplitudes == 'kratio'
                                            else driver.MatchedAmplitudes(k_mg)
                                            if args.amplitudes == 'matched'
                                            else driver.BlendedAmplitudes(k_mg, args.amp_gamma)
                                            if args.amplitudes == 'blend'
                                            else driver.BankFeedbackAmplitudes(k_mg, args.amp_gamma, args.amp_gamma_f)
                                            if args.amplitudes == 'bankfb'
                                            else driver.FixedAmplitudes(tuple(args.b_fixed))))
            if cone_on:
                backend.cone = dict(X=0.0, L=0.0, X2=0.0, L2=0.0, R=np.zeros(rmc.field_n_regions()), n=0,
                                    nper=args.cone_ff)
            import responses as resp_mod
            backend.resp_info = resp_mod.setup(rmc, problems.MAT_FUEL)
            if backend.resp_info is not None and getattr(backend, "cone", None) is not None:
                backend.cone['Rx'] = np.zeros((rmc.field_n_regions(), len(backend.resp_info['labels'])))
            if backend.resp_info is not None and getattr(backend, "p1", None) is not None:
                # the field's first-moment part: its response rates per unit a_s, accumulated as its R
                backend.p1['Rx'] = np.zeros((rmc.field_n_regions(), len(backend.resp_info['labels'])))
            if args.const_balance:
                import balance_ctl as bctl
                backend.cbal = bctl.ConstantBalancer(args.balance_reset)
                backend.cbal.act = []
                if args.const_fixed:
                    const_fixed(backend, args.const_fixed, args.const_fixed_samples)
            if args.ray_qoi:
                backend.nu = True
                backend.no_tally = False if args.tally_points > 0 else backend.no_tally
                with h5py.File(files['field']) as f_:
                    backend.k_mg_field = float(f_.attrs['k_mg'])
                backend.ray_qoi = bctl.RayQoi(rmc, backend.lr, args.mg_lifts, args.balance_reset,
                                              fuel_regions(files)[0], alt_lifts=args.qoi_lifts,
                                              nr_shapes=args.qoi_nr, band_rays=args.qoi_band_rays)
                backend.ray_qoi.cone = getattr(backend, 'cone', None)
                if getattr(backend, 'row_info', None) is not None and args.out:
                    backend.ray_qoi.row_npz = str(Path(args.out).with_suffix('.row.npz'))
                backend.ray_qoi.p1 = getattr(backend, 'p1', None)
                if getattr(backend, 'resp_info', None) is not None:
                    t_ = time.perf_counter()
                    backend.ray_qoi.resp = resp_mod.RegionResponses(rmc, backend.lr, backend.ray_qoi,
                                                                    backend.resp_info)
                    print(f"  responses: {len(backend.resp_info['labels'])} "
                          f"({time.perf_counter() - t_:.1f} s for the lifted tables)", flush=True)
                backend.ray_qoi.K_cur = args.lr_qoi_k
                backend.qoi_alloc = args.qoi_alloc
                if args.qoi_lanes:
                    qoi_lanes_setup(rmc, backend, args.qoi_lanes[0], args.qoi_lanes[1], args.qoi_lanes_primary, args.qoi_snap)
                    backend.lr.ql_S = np.asarray(backend.ray_qoi.ql['S'], float)
                    backend.lr.ql_reg = np.asarray(backend.ray_qoi.regions).reshape(-1)
                    backend.lr.ql_log_I, backend.lr.ql_log_len = [], []
                    rs_ = getattr(backend.ray_qoi, 'resp', None)
                    if rs_ is not None and args.qoi_lanes_primary and os.environ.get('RMC_RESP_LANES', '1') != '0':
                        # the responses' low part on the QOI's RESOLVE lanes, as the capture QOI's (round 21)
                        t_ = time.perf_counter()
                        rs_.use_lanes()
                        backend.lr.resp_Sx = rs_.Sx
                        backend.lr.resp_rx_log = []
                        # the responses' share of the tally-only energies (round 22; RMC_RESP_MIX, 0 to switch off)
                        backend.lr.resp_sig_mg = np.asarray(rs_.sig, float)
                        backend.lr.resp_mix = float(os.environ.get('RMC_RESP_MIX', '0.25'))
                        print(f'  responses on the QOI lanes ({time.perf_counter() - t_:.1f} s for the lane tables)', flush=True)
                    if args.gcl:
                        gcl_setup(rmc, backend, files)
                        if args.gcl_file_build:
                            gcl_file_build(rmc, backend, args.gcl_file_build, args.gcl_file_blocks,
                                           args.gcl_file_rays or backend.lr.n_rays, args.gcl_file_block0)
                    if args.ql_frozen:
                        ql_frozen(backend, args.ql_frozen, args.ql_frozen_gens, backend.k_mg_field, args.ql_frozen_checks,
                                  args.ql_frozen_rays, args.ql_frozen_block0)
            if args.qoi_active and args.tally_points > 0:
                import balance_ctl as bctl
                backend.qoi = bctl.QoiAccumulator(args.balance_reset, fuel_regions(files)[0])
            if getattr(args, 'vr_adjoint', None):
                backend.vr_load(args.vr_adjoint, fuel_regions(files)[0], J=args.vr_J, mode=args.vr_mode,
                                trace=args.vr_trace, trace_tau=args.vr_trace_tau, field_path=files['field'])
                backend.vr_field_points = args.vr_field_points
                if args.vr_lane:
                    with h5py.File(files['volumes']) as f_:
                        backend._vr_V = f_['V_A'][()]
                    fp_ = args.fast_pin
                    backend._vr_box = (np.array([fp_[0], fp_[2], fp_[4]]), np.array([fp_[1], fp_[3], fp_[5]]))
                    backend.vr_lane_setup(args.vr_lane[0], args.vr_lane[1], args.vr_lane_mj[0], args.vr_lane_mj[1],
                                          args.vr_lane_sub, args.vr_lane_q, args.vr_lane_inj)
                if backend._vr['mode'] == 'resolve' and getattr(backend, 'lr', None) is not None:
                    if args.vr_addback_imp:
                        backend.lr.adj_imp = (backend._vr['U'][:, :, 0], backend._vr['e'])
                        backend.lr.state_imp = None
                    backend.lr.bank_prop = args.vr_bank_prop
                if args.fast_pin:
                    # the field tally's points in the fuel pin's bounding box (exact: capture and
                    # production in the fuel vanish outside it)
                    fp_ = args.fast_pin
                    cx_, cy_, rp_ = fp_[6], fp_[7], fp_[8] * 1.001
                    backend._vr['box'] = (np.array([cx_ - rp_, cy_ - rp_, fp_[4]]),
                                          np.array([cx_ + rp_, cy_ + rp_, fp_[5]]))
                if args.vr_r0:
                    # the frozen field's capture constants with the lifted control, alone
                    out_, nb_, np_ = args.vr_r0[0], int(args.vr_r0[1]), int(args.vr_r0[2])
                    t_ = time.perf_counter()
                    Lc_ = backend.vr_lifted_capture(files['lifts'], files['volumes'], files['field'])
                    t_L = time.perf_counter() - t_
                    bs_ = np.array([backend.vr_field(977_000_000 + 7919 * i_, np_) for i_ in range(nb_)])
                    cap_, ctl_ = bs_[:, :2], bs_[:, 5]
                    res_ = dict(L_c=Lc_, t_L=t_L, batches=nb_, points=np_, t=float(bs_[:, 4].sum()),
                                raw=bs_.tolist())
                    tot_ = cap_.sum(1)
                    lam_ = float(np.cov(tot_, ctl_)[0, 1] / ctl_.var(ddof=1))
                    sh_ = cap_ / np.maximum(tot_[:, None], 1e-300)
                    C_ = np.column_stack([cap_[:, 0] - lam_ * sh_[:, 0].mean() * (ctl_ - Lc_),
                                          cap_[:, 1] - lam_ * sh_[:, 1].mean() * (ctl_ - Lc_),
                                          bs_[:, 2], bs_[:, 3]])
                    res_.update(lam=lam_, ctl_mean=float(ctl_.mean()), ctl_se=float(ctl_.std(ddof=1) / np.sqrt(nb_)),
                                plain_mean=cap_.mean(0).tolist(),
                                plain_se=(cap_.std(0, ddof=1) / np.sqrt(nb_)).tolist(),
                                mean=C_.mean(0).tolist(), se=(C_.std(0, ddof=1) / np.sqrt(nb_)).tolist(),
                                corr=float(np.corrcoef(tot_, ctl_)[0, 1]))
                    Path(out_).write_text(json.dumps(res_))
                    print(f"  vr R0: L_c {Lc_:.6f} (control mean {res_['ctl_mean']:.6f} +- {res_['ctl_se']:.6f}), "
                          f"plain {res_['plain_mean']} +- {res_['plain_se']}, controlled {res_['mean']} +- "
                          f"{res_['se']}, corr {res_['corr']:.4f}", flush=True)
                    return
                if backend._vr['mode'] == 'resolve':
                    # R_0 is the rays' active-averaged L + D (--ray-qoi), no field tallies
                    backend.vr_field_points = 0
                    print(f"  vr: RESOLVE adjoint {backend._vr['info']}", flush=True)
                else:
                    # R_0's constants of the frozen field, once, before the generations (also
                    # accumulated during the run)
                    t_r0_ = time.perf_counter()
                    c0_ = np.array([backend.vr_field(955_000_000 + 7919 * i_, 100_000)[:4]
                                    for i_ in range(args.vr_r0_batches)])
                    backend._vr['C0'] = dict(mean=c0_.mean(0).tolist(),
                                             se=(c0_.std(0, ddof=1) / np.sqrt(len(c0_))).tolist(),
                                             batches=len(c0_), points=100_000, time=time.perf_counter() - t_r0_)
                    print(f"  vr: R_0 constants {backend._vr['C0']['mean']} +- {backend._vr['C0']['se']} "
                          f"in {backend._vr['C0']['time']:.0f} s; adjoint {backend._vr['info']}", flush=True)
            if os.environ.get('RMC_BANK_BOOK'):
                import atlas_book
                backend.bank_book = atlas_book.BankBook(
                    rmc, problems, k_mg, os.environ['RMC_BANK_BOOK'], int(os.environ.get('RMC_BANK_BOOK_FROM', '30')),
                    int(os.environ.get('RMC_BANK_BOOK_EVERY', '10')), R=int(os.environ.get('RMC_BANK_BOOK_R', '8')),
                    keep=os.environ.get('RMC_ATLAS_BOOK_KEEP', 'shape_,U238_c,U235_f,U235_c').split(','))
            if os.environ.get('RMC_ATLAS_BOOK'):
                import atlas_book
                backend.atlas_book = atlas_book.AtlasBook(
                    rmc, problems, k_mg, os.environ['RMC_ATLAS_BOOK'], int(os.environ.get('RMC_ATLAS_BOOK_FROM', '30')),
                    births=int(os.environ.get('RMC_ATLAS_BOOK_BIRTHS', '300')),
                    keep=os.environ.get('RMC_ATLAS_BOOK_KEEP', 'shape_,U238_c,U235_f,U235_c').split(','),
                    R=int(os.environ.get('RMC_ATLAS_BOOK_R', '2')), backend=backend)
            if args.sm_importance:
                import sm_importance as smi
                smp_ = Path(args.sm_importance)
                fu_sm_ = fuel_regions(files)[0]
                if smp_.exists():
                    sm_info_ = dict(np.load(smp_))
                else:
                    with h5py.File(files['field']) as f_:
                        G_ = f_['group_edges'][()].size - 1
                        vol_ = f_['regions/volume_rr'][()]
                        Qf_ = f_['regions/Q_f'][()].reshape(-1, G_).sum(1)
                    sm_info_ = smi.build(rmc, backend.lr.rep, Qf_[fu_sm_] * vol_[fu_sm_], fu_sm_, k_mg,
                                         n_cell=args.sm_build[0], n_birth=args.sm_build[1],
                                         region_mat=backend.lr.region_mat)
                    np.savez(smp_, **{k_: v_ for k_, v_ in sm_info_.items()})
                    print(f'  sm importance tables built in {sm_info_["time"]:.0f} s, k_F {sm_info_["k_F"]:.5f}, '
                          f'dominance {sm_info_["dominance"]:.3f}, symmetry pooling {sm_info_["sym"]}', flush=True)
                backend.sm_load(sm_info_, fu_sm_)
                if args.sm_control:
                    backend.sm_control(J=args.sm_control)
            if args.p1_table:
                backend.p1_load(args.p1_table)
                print(f'  gate P1: {backend._p1["u"].shape[0]} region tables from {args.p1_table}', flush=True)
            if args.importance:
                fe_ = None
                if args.imp_learn:
                    with h5py.File(files['lifts']) as f_:
                        fe_ = f_['fine_edges'][()]
                backend.imp_load(args.importance, expect=args.imp_expect, J=args.imp_J,
                                 learn=args.imp_learn, alpha=args.imp_alpha, fine_edges=fe_)
            t0 = time.perf_counter()
            rows, failure = [], None

            def cb(state, d, rep=rep, rows=rows):
                li = getattr(getattr(backend, 'lr', None), 'info', None) or {}
                d['inj'] = {k_: float(li[k_]) for k_ in ('s_hyb_abs', 's_hyb_w2', 's_hyb_max', 's_hyb_ess', 's_hyb_max_E', 's_hyb_max_rad', 's_hyb_max_b1')
                            if isinstance(li.get(k_), (int, float))}
                if 'inj_comp' in li:
                    d['inj']['comp'] = li['inj_comp']
                for k_ in ('inj_net', 'inj_abs'):
                    if k_ in li:
                        d['inj'][k_] = li[k_]
                rows.append(d)
                print(f"  {args.variant} rep {rep} gen {d['n']:3d}  k {d['k_next']:.5f}  "
                      + (f"k_bal {d['k_balance']:.5f}  " if d['k_balance'] else '') +
                      f"a-b {d['a_s'] - d['b_s']:+.4f} {d['a_f'] - d['b_f']:+.4f}  "
                      f"W_abs {d['W_abs']:.4g}  bank {d['size']} -> "
                      f"{d['size_resampled']}  {d['time']:.1f} s", flush=True)
                if os.environ.get('RMC_ROWS_JSONL'):
                    # every generation's row as it completes (runs that may not finish)
                    with open(os.environ['RMC_ROWS_JSONL'], 'a') as fj_:
                        fj_.write(json.dumps(d, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o)) + '\n')
                    rq_ = getattr(backend, 'ray_qoi', None)
                    if os.environ.get('RMC_QOI_SNAP') and rq_ is not None:
                        try:
                            sm_ = rq_.summary()
                        except Exception:
                            sm_ = None
                        if sm_ is not None:
                            with open(os.environ['RMC_QOI_SNAP'], 'w') as fq_:
                                json.dump(sm_, fq_)
                        tw_s = getattr(backend, 'twin', None)
                        if tw_s is not None and tw_s.rq is not None:
                            try:
                                smt_ = tw_s.rq.summary()
                            except Exception:
                                smt_ = None
                            if smt_ is not None:
                                with open(os.environ['RMC_QOI_SNAP'] + '.twin', 'w') as fq_:
                                    json.dump(smt_, fq_)
                if os.environ.get('RMC_TRACEMALLOC') and d['n'] == int(os.environ['RMC_TRACEMALLOC']):
                    # diagnostic: the largest live Python/numpy allocations
                    import tracemalloc
                    snap_ = tracemalloc.take_snapshot()
                    for st_ in snap_.statistics('lineno')[:25]:
                        print('  MEM', st_, flush=True)
            import twin as twin_mod
            if twin_mod.spec() is not None and getattr(backend, 'twin', None) is None:
                import problems as prob_
                backend.twin = twin_mod.Twin(backend, args, k_mg, prob_.MAT_FUEL)
            try:
                driver.run(backend, cfg, k_mg, args.inactive + args.active, callback=cb)
            except driver.EstimatorFailure as e:
                failure = str(e)
                print('  estimator failure:', failure, flush=True)
            if tandem_kind and VARIANTS[args.variant].get('frozen'):
                time_mg = backend.tandem.precompute_time
            results.append(dict(replica=rep, rows=rows, failure=failure, time_mg=time_mg,
                                time=time.perf_counter() - t0))
            if getattr(backend, '_vr', None) is not None:
                results[-1]['vr'] = dict(C0=backend._vr.get('C0'), info=backend._vr['info'], R=backend._vr['R'],
                                         mode=backend._vr['mode'], J=backend._vr['J'])
            cbal = getattr(backend, 'cbal', None)
            if cbal is not None and cbal.act:
                # the eigenvalue recomputed with the final constants applied to
                # every active generation (the iteration itself used the
                # running means available at each generation)
                # with the cone correction's first-flight constants on tag s,
                # as in every generation's balance (field_production and
                # field_loss add them; patch 0083, earlier runs omitted them
                # here only)
                Xf, Lf = cbal.mean('X'), cbal.mean('L')
                Xc, Lc = backend.cone_XL()
                num = sum(float(a @ Xf) + a[0] * Xc + P for a, P, _ in cbal.act)
                den = sum(float(a @ Lf) + a[0] * Lc + A for a, _, A in cbal.act)
                kf = num / den
                results[-1]['const_balance'] = dict(cbal.summary(kf), k_final=kf, k_final_cone=True,
                                                    fixed=cbal.fixed,
                                                    act=[[np.asarray(a, float).tolist(), float(P), float(A)]
                                                         for a, P, A in cbal.act],
                                                    X=[np.asarray(v, float).tolist() for v in cbal.X],
                                                    L=[np.asarray(v, float).tolist() for v in cbal.L])
                print(f"  constants: {results[-1]['const_balance']['samples']} samples, "
                      f"on {results[-1]['const_balance']['on_share']:.2f} of generations, "
                      f"sigma_c {1e5 * (results[-1]['const_balance']['sigma_c'] or 0):.1f} pcm, "
                      f"k_final {kf:.5f}", flush=True)
            tw_ = getattr(backend, 'twin', None)
            if tw_ is not None and tw_.cb.act:
                results[-1]['twin'] = dict(k_final=twin_mod.k_final(tw_),
                                           X=tw_.cb.fixed['X'], L=tw_.cb.fixed['L'],
                                           act=[[np.asarray(a, float).tolist(), float(P), float(A)]
                                                for a, P, A in tw_.cb.act],
                                           ray_qoi=tw_.rq.summary() if tw_.rq is not None else None)
                print(f"  twin: k_final {results[-1]['twin']['k_final']:.5f}", flush=True)
            if getattr(backend, 'ray_qoi', None) is not None:
                backend.ray_qoi.final = True
                results[-1]['ray_qoi'] = backend.ray_qoi.summary()
                if getattr(backend, 'cone', None) is not None and backend.cone['n'] > 0:
                    c_ = backend.cone
                    results[-1]['cone'] = dict(n=c_['n'], X=c_['X'] / c_['n'], L=c_['L'] / c_['n'],
                                               X_sd=float(np.sqrt(max(c_['X2'] / c_['n'] - (c_['X'] / c_['n']) ** 2, 0) / c_['n'])),
                                               L_sd=float(np.sqrt(max(c_['L2'] / c_['n'] - (c_['L'] / c_['n']) ** 2, 0) / c_['n'])))
                p_ = getattr(backend, 'p1', None)
                if p_ is not None and p_['n'] > 0:
                    results[-1]['p1'] = dict(n=p_['n'], X=p_['X'] / p_['n'], L=p_['L'] / p_['n'],
                                             X_se=float(np.sqrt(max(p_['X2'] / p_['n'] - (p_['X'] / p_['n']) ** 2, 0) / p_['n'])),
                                             L_se=float(np.sqrt(max(p_['L2'] / p_['n'] - (p_['L'] / p_['n']) ** 2, 0) / p_['n'])))
                if getattr(backend, 'balance', None) is not None:
                    backend.balance.flush()
                rq_ = results[-1]['ray_qoi']
                print('  ray QOI: rel %.4f%%  bank %.4f%%  diff %.4f%%' % (100 * rq_['rel_rms'], 100 * rq_['rel_bank_rms'],
                                                                        100 * rq_['rel_diff_rms']), flush=True)
            if getattr(backend, 'qoi', None) is not None:
                results[-1]['qoi'] = backend.qoi.summary()
                q = results[-1]['qoi']
                if q:
                    print(f"  pin rates: rel sd {100 * q['rel_rms']:.3f}% (bank {100 * q['rel_bank_rms']:.3f}%, "
                          f"field {100 * q['rel_field_rms']:.3f}%), field sampled in {q['on_share']:.2f} of "
                          f"generations", flush=True)
            if getattr(backend, 'fd', None) is not None:
                backend.fd.write(backend.fd.const, f'const_rep{rep}.json')
                np.save(backend.fd.out / f'region_nu_fission_rep{rep}.npy', np.array(backend.fd.region_rows))
            # written after every replica, so that an interrupted run keeps them
            out_path.write_text(json.dumps(
                dict(args=vars(args), k_mg=k_mg, replicas=results), default=float))
        rmc.field_free()
    idx, _, _ = fuel_regions(files)
    Path(args.out or f'stage8_{args.variant}.json').write_text(json.dumps(
        dict(args=vars(args), k_mg=k_mg, fuel_regions=idx.tolist(), replicas=results),
        default=float))


if __name__ == '__main__':
    main()
