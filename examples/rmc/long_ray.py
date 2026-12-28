"""Long-ray residual of a frozen band field, unbiased, with every projection
booked: the four-term split

    B (a Q^F) - b Q^F = K (psi_CE - psi_b)                 T1  (rays)
                      + K (psi_b - phi / 4 pi)             T2  (rays)
                      + (K - K_low) phi / 4 pi             T3  (data term, sub-bins)
                      + K_low phi / 4 pi - b Q^F           T4  (bracket, fine bins)

with phi any band flux per region (a control variate): here the running
average of the field's own band flux (the build's averaged flux counted as
n_prior sweeps, then band sweeps of the frozen field, band_rays per
generation), scaled by the source's mean amplitude. T1 and T2 come from
rmc.long_ray_residual (forward.cpp); T3 from the tabulated data term
(data_term.py); T4 from the band tables (BandTables.collide). Every term is
an exact expectation of its own; their sum is the field's residual for any
phi, so the sweeps' statistical error never enters as a bias.
"""
import os
import pickle
import time

import h5py
import numpy as np

import band_field as bfm
import data_term as dtm


def _sphere_set(K):
    """A fixed K-point set on the unit sphere: antipodes, tetrahedron,
    octahedron, or a spherical Fibonacci set."""
    if K == 2:
        return np.array([[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]])
    if K == 4:
        return np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], float) / np.sqrt(3.0)
    if K == 6:
        return np.vstack([np.eye(3), -np.eye(3)])
    i = np.arange(K) + 0.5
    mu = 1.0 - 2.0 * i / K
    ph = np.pi * (1.0 + 5.0 ** 0.5) * i
    st = np.sqrt(np.maximum(0.0, 1.0 - mu * mu))
    return np.column_stack([st * np.cos(ph), st * np.sin(ph), mu])


def _random_rotations(n, rng):
    """n uniformly (Haar) random rotation matrices [n, 3, 3] from unit quaternions."""
    q = rng.normal(size=(n, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q.T
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
                     np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
                     np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], 1)


def _direction_clusters(pz, K, rng):
    """Every state of pz repeated K times with the K directions of a randomly
    rotated fixed spherical set (members consecutive)."""
    n = len(pz['E'])
    F = _sphere_set(K)
    Rm = _random_rotations(n, rng)
    U = np.einsum('nij,kj->nki', Rm, F).reshape(n * K, 3)
    out = {k_: np.repeat(v_, K, axis=0) for k_, v_ in pz.items()}
    out['u'] = U / np.linalg.norm(U, axis=1, keepdims=True)
    return out


class LongRayResidual:
    def __init__(self, rmc, rep, band_files, base_files, ctx, b, m, n_rays=500, K=4, n_sites=8,
                 tau_dead=30.0, active=200.0, band_rays=0, n_prior=25, merge=1,
                 data_term=None, particles_per_weight=None, chunk_len=0.0, lane_group=32,
                 refresh_every=1, lane_control=False, t2_band=None, mg=None, backward=None,
                 hybrid=None, lane_boost=None):
        self.rmc, self.rep, self.ctx = rmc, rep, ctx
        self.lane_boost = lane_boost
        # backward mode (backward = dict(Nz, M, J, rr_tau, rr_p, alpha, rays_f)):
        # the scattering residual is evaluated at outgoing states drawn
        # cell-flat from a proposal (alpha |T3 + T4| + (1 - alpha) |F_s|, on
        # the sub-bins) by rmc.backward_residual_s, all four terms summed at
        # the state before the weight; the fission residual stays on forward
        # rays (rays_f of them) with its own T3, T4
        self.backward = backward
        # hybrid forward control (hybrid = dict(d, t1, Nz, M)): scattering
        # sites subtract the depth-d band control (and with t1 its
        # tangent-linear CE correction); the add-back is estimated at Nz
        # outgoing states drawn from the field's scattering emission, by M
        # backward lines of length d each (rmc.backward_residual_s, hybrid)
        self.hybrid = hybrid
        # multigroup-field mode (mg = dict(mgxs=..., prior_rays=...)): the field
        # is the multigroup field with band-resolved lifts, the control is the
        # running multigroup flux of the residual's own rays split into bands
        # by the flux lift, and the field constants X, L are running means of
        # the rays' per-tag CE tallies (no band field, no precomputed constants)
        self.mg = mg
        d = bfm.band_work(base_files, b, m)
        self.tables = bfm.load_tables(rmc, base_files, ctx, b, m, cache=d / 'tables.pkl', verbose=False)
        self.off = bfm.offsets(self.tables)
        self.region_mat = ctx['region_mat']
        with h5py.File(band_files['volumes']) as f:
            self.V = f['V_A'][()]
        with h5py.File(band_files['field']) as f:
            self.k_field = float(f.attrs['k_mg'])
        self.Phi_F = np.load(d / 'Phi.npy')
        self.F = bfm.field_cells(rmc, self.tables, self.V)      # the field's own s, f by fine bin
        if data_term is None:
            data_term = os.environ.get('RMC_DATA_TERM', '4_2_8')
        dpath = d / f'data_term_{data_term}.pkl'
        if dpath.exists():
            with open(dpath, 'rb') as fh:
                D = pickle.load(fh)
            self.dk, self.n_sub = D['dk'], D['res']['n_sub']
            self.sub = D['sub']
        else:
            # no data term for this band shape: the T1/T2 diagnostics still
            # work, generation() does not
            self.dk = self.n_sub = self.sub = None
        self.fine = self.tables.fine
        self.nF = self.fine.size - 1
        # a field whose lifts are on the data term's sub-bins (resolve_cc.py):
        # its emission by sub-bin, so that T4 is formed at that resolution
        self.F_sub = None
        if self.sub is not None:
            with h5py.File(band_files['lifts']) as lf:
                fe = lf['fine_edges'][()]
                if fe.size == len(self.sub) and np.allclose(fe, self.sub):
                    hs = {t: lf[f'h_{t}'][()].reshape(-1, fe.size - 1) for t in 'sf'}
                    rows = lf['region_rows'][()]
            if fe.size == len(self.sub) and np.allclose(fe, self.sub):
                edges = np.array(rmc.field_groups())
                gof = bfm.group_of_fine(fe, edges)
                dEs = np.diff(fe)
                R = len(self.V)
                self.F_sub = {}
                for t in 'sf':
                    X = np.zeros((R, fe.size - 1))
                    for r in range(R):
                        if self.region_mat[r] < 0:
                            continue
                        Q = np.asarray(rmc.field_emission(r, t), float)
                        X[r] = self.V[r] * Q[gof] * hs[t][rows[r]] * dEs
                    self.F_sub[t] = X
                    self.F[t] = X.reshape(R, -1, self.n_sub).sum(axis=2)
        self.n_rays, self.K, self.n_sites = n_rays, K, n_sites
        self.tau_dead, self.active, self.merge = tau_dead, active, merge
        self.band_rays, self.n_prior = band_rays, n_prior
        self.S, self.n = np.zeros_like(self.Phi_F), 0
        self.ppw = particles_per_weight
        # lanes as exact-cancellation records (rmc.lane_sums) and their groups
        self.chunk_len, self.lane_group = chunk_len, lane_group
        self.lane_groups = None
        # the running control is refreshed (and T3, T4 recomputed) every
        # refresh_every sweeps: phi stays fixed between refreshes
        self.refresh_every = refresh_every
        self._phi_n = 0
        # the running control from the residual rays' own band lanes (no
        # separate sweeps): each generation's lane tallies are added after
        # its residual is drawn, so the control of a generation never
        # depends on its own rays (exact)
        self.lane_control = lane_control
        lo, hi = np.min(rep.lo, axis=0), np.max(rep.hi, axis=0)
        self.vbox = float(np.prod(hi - lo))
        self.XL = None
        # T2 on band rays (n_rays, n_sites, n_sample): the long rays sample T1
        # only; the band rays' own band-flux tally is the running control
        self.t2_band = t2_band
        self._proposal(band_files['lifts'], band_files['field'])
        self.cost = dict(sweeps=0.0, rays=0.0, data=0.0, bracket=0.0, place=0.0)
        self.info = {}
        if self.mg is not None:
            self._mg_setup(band_files)

    # -- multigroup-field mode ----------------------------------------------
    def _mg_setup(self, files):
        """Multigroup cross sections by material index and group (field order,
        ascending energy), the flux lift's split of each group into the bands
        (per region), and a prior multigroup sweep of the frozen field on
        independent rays."""
        import openmc
        import openmc.lib
        rmc = self.rmc
        lib = openmc.MGXSLibrary.from_hdf5(str(self.mg['mgxs']))
        by_name = {x.name: x for x in lib.xsdatas}
        mats = self.ctx['mats']                       # index -> material id
        G = len(rmc.field_groups()) - 1
        n_mat = len(mats)
        st, nsf, ab = np.zeros((n_mat, G)), np.zeros((n_mat, G)), np.zeros((n_mat, G))
        for i, mid in mats.items():
            xs = None
            for name, x in by_name.items():
                if name.endswith(f'_{mid}') or name == f'mat_{mid}':
                    xs = x
            if xs is None:
                continue
            st[i] = np.asarray(xs.total[0], float)[::-1]
            ab[i] = np.asarray(xs.absorption[0], float)[::-1]
            if xs.nu_fission and xs.nu_fission[0] is not None:
                v = np.asarray(xs.nu_fission[0], float)
                nsf[i] = (v.sum(axis=-1) if v.ndim == 2 else v)[::-1]
        self.mg_st, self.mg_nsf, self.mg_abs = st, nsf, ab
        # band split of each group's flux, per region: lane fraction of the
        # flux lift (fine bins -> bands by eV overlap, tables.A)
        with h5py.File(files['lifts']) as lf:
            fine = lf['fine_edges'][()]
            hphi = lf['h_phi'][()].reshape(-1, fine.size - 1)
            mids = lf['material_ids'][()] if 'material_ids' in lf else None
            rows = lf['region_rows'][()] if 'region_rows' in lf else None
        if rows is None:
            id2row = {int(m): j for j, m in enumerate(mids)}
            rows = np.array([id2row.get(int(mats.get(int(mi), -1)), 0) if mi >= 0 else 0
                             for mi in self.region_mat])
        dE = np.diff(fine)
        hmass = hphi * dE[None, :]
        if fine.size - 1 != self.tables.nF:
            # lifts on the data term's sub-bins: masses summed to the fine bins
            fsub = (fine.size - 1) // self.tables.nF
            hmass = hmass.reshape(hmass.shape[0], self.tables.nF, fsub).sum(axis=2)
            fine = self.tables.fine
        edges = np.array(rmc.field_groups())
        gof = bfm.group_of_fine(fine, edges)
        R = len(self.V)
        NL = int(self.off[-1])
        # compact storage [R, NL]: lane l belongs to group lane_g[l] only, so
        # the [R, G, NL] split is block-diagonal and only its lane blocks are kept
        self.lane_g = np.repeat(np.arange(G), np.diff(np.asarray(self.off, int)))
        split = np.zeros((R, NL))
        for r in range(R):
            if self.region_mat[r] < 0:
                continue
            hb = hmass[rows[r]]                       # group-normalized bin masses
            for g in range(G):
                A = self.tables.A[g]
                lane = (A.T @ np.where(gof == g, hb, 0.0))
                split[r, self.off[g]:self.off[g] + lane.size] = lane[:self.off[g + 1] - self.off[g]]
        if self.mg.get('match', False):
            split = self._match_split(split, files)
        self.mg_split = split
        self.mg_I = np.zeros((2, R, G))
        self.mg_len = np.zeros(R)
        self.XLt = dict(X=np.zeros(2), L=np.zeros(2), n=0)
        rmc.long_ray_set_mg(st)
        rmc.long_ray_set_mg_stride(int(self.mg.get('stride', 1) or 1))
        # prior: a multigroup sweep of the frozen field on independent rays
        n0 = int(self.mg.get('prior_rays', 500))
        pc = os.environ.get('RMC_MG_PRIOR')
        if pc and os.path.exists(pc):
            # a precomputed multigroup sweep of the frozen field (a property of
            # the field, estimated once on rays no run uses): any estimate of
            # Phi keeps L + D exact, and a long one removes the run-level noise
            # that the run's own accumulated Phi leaves in every generation's L
            z_ = np.load(pc)
            assert z_['I'].shape == self.mg_I.shape
            self.mg_I += z_['I']
            self.mg_len += z_['len']
            self.mg_prior_rays = int(z_['n'])
        elif n0 > 0:
            t_ = time.time()
            I_, L_ = np.zeros_like(self.mg_I), np.zeros_like(self.mg_len)
            for c_ in range(0, n0, 2000):
                rmc.long_ray_residual(min(2000, n0 - c_), 1, 0, self.e_edges, self.e_cdf, phi_cv=None,
                                      a=(1.0, 1.0), k=1.0, tau_dead=self.tau_dead, active=self.active,
                                      seed=987654321 + 7 * c_ + int(os.environ.get("RMC_MG_PRIOR_SEED", "0")))
                m = rmc.long_ray_get_mg()
                I_ += m['I']
                L_ += m['len']
            self.mg_I += I_
            self.mg_len += L_
            self.mg_prior_rays = n0
            if pc:
                np.savez(pc, I=I_, len=L_, n=n0, time=time.time() - t_)
                print(f'  multigroup prior: {n0} rays in {time.time() - t_:.0f} s, saved to {pc}', flush=True)
        self._mg_ver = 1

    def _match_split(self, split, files):
        """Collision-matched control: rescale each (material, group) band
        split so that the band collision of the field's MG flux has the MGXS
        scattering rate (see _mg_setup)."""
        import openmc
        rmc = self.rmc
        lib = openmc.MGXSLibrary.from_hdf5(str(self.mg['mgxs']))
        by_name = {x.name: x for x in lib.xsdatas}
        mats = self.ctx['mats']
        n_mat = len(mats)
        G = len(rmc.field_groups()) - 1
        R = len(self.V)
        NL = int(self.off[-1])
        # collision-matched control: scale each (material, group) band
        # split so that the band collision of the field's own MG flux has
        # the MGXS scattering rate out of that group (the band tables'
        # flat-in-band collision overestimates the fuel's resonance
        # scattering); a fixed rescaling of the control keeps the
        # iteration exact
        ss = np.zeros((n_mat, G))
        for i, mid in mats.items():
            for name, x in by_name.items():
                if name.endswith(f'_{mid}') or name == f'mat_{mid}':
                    sm = np.asarray(x.scatter_matrix[0], float)
                    sm = sm[..., 0] if sm.ndim == 3 else sm
                    mult = np.asarray(x.multiplicity_matrix[0], float) if getattr(x, 'multiplicity_matrix', None) else None
                    ss[i] = (sm * (mult if mult is not None else 1.0)).sum(axis=1)[::-1]
        phi_f = np.array([rmc.field_flux(r) for r in range(R)]) if hasattr(rmc, 'field_flux') else None
        if phi_f is None:
            with h5py.File(files['field']) as ff:
                phi_f = ff['regions/phi'][()].reshape(R, G)
        Phi_f = phi_f * self.V[:, None]
        self.mg_match = np.ones((n_mat, G))
        for g in range(G):
            Pb = np.zeros((R, NL))
            Pb[:, self.off[g]:self.off[g + 1]] = Phi_f[:, g:g + 1] * split[:, self.off[g]:self.off[g + 1]]
            c = self.tables.collide(Pb, self.off, self.region_mat)
            sc = (c['el'] + c['ne']).sum(axis=1)
            for i in mats:
                rs = self.region_mat == i
                want = (ss[i, g] * Phi_f[rs, g]).sum()
                have = sc[rs].sum()
                if have > 0 and want > 0:
                    self.mg_match[i, g] = want / have
                    split[np.ix_(rs, np.arange(self.off[g], self.off[g + 1]))] *= want / have
        print('  collision-matched control factors (material x group):', np.round(self.mg_match, 4), flush=True)
        return split

    def set_mg_split(self, split, files, match=True):
        """Replace the band split of the MG control [R, G, NL] (e.g. per
        region); with match, collision-matched as in _mg_setup."""
        split = np.asarray(split)
        if split.ndim == 3:
            # dense [R, G, NL] input: keep the lane blocks only
            split = split[:, self.lane_g, np.arange(split.shape[2])]
        split = np.array(split, float)
        if match:
            split = self._match_split(split, files)
        self.mg_split = split
        self._phi_n = -10**9

    def ql_flux(self):
        """Region-integrated QOI lane flux per tag at unit amplitude [2, R, NL] (patch 0099);
        from the frozen lane flux of --ql-frozen when it is loaded (program S1)."""
        fz = getattr(self, 'ql_frozen', None)
        I_, len_ = fz if fz is not None else (self.ql_I, self.ql_len)
        L = np.where(len_ > 0, len_, np.inf)
        return 4.0 * np.pi * self.V[None, :, None] * I_ / L[None, :, None]

    def mg_flux(self):
        """Region-integrated multigroup flux per tag at unit amplitude [2, R, G]
        (ratio estimate: 4 pi V_R int psi ds / realized track length)."""
        L = np.where(self.mg_len > 0, self.mg_len, np.inf)
        return 4.0 * np.pi * self.V[None, :, None] * self.mg_I / L[None, :, None]

    def mg_low(self, a=(1.0, 1.0)):
        """The frozen field's multigroup sweep balance at amplitudes a:
        production P, absorption L and k_sweep = P / L."""
        phi = a[0] * self.mg_flux()[0] + a[1] * self.mg_flux()[1]
        m = self.region_mat
        ok = m >= 0
        P = float((self.mg_nsf[m[ok]] * phi[ok]).sum())
        L = float((self.mg_abs[m[ok]] * phi[ok]).sum())
        return dict(P=P, L=L, k_sweep=P / L if L > 0 else float('nan'))

    def mg_control(self):
        """The control per unit amplitude [R, lanes]: running multigroup flux
        of the field (both tags at unit amplitude) times the flux lift's band
        split."""
        phi = self.mg_flux().sum(0)                   # [R, G]
        return phi[:, self.lane_g] * self.mg_split

    def _proposal(self, lifts, field):
        """Incident-energy proposal over the fine bins: half the field's
        emission (all regions, both tags), half uniform in lethargy within
        each group in proportion to the group's emission."""
        with h5py.File(lifts) as lf:
            fine = lf['fine_edges'][()]
            if 'region_rows' in lf:
                rows = lf['region_rows'][()]
            else:
                # per-material lifts (multigroup field): row of each region's material
                mids = lf['material_ids'][()]
                id2row = {int(m): j for j, m in enumerate(mids)}
                mats = self.ctx['mats']
                rows = np.array([id2row.get(int(mats.get(int(mi), -1)), 0) if mi >= 0 else 0
                                 for mi in self.region_mat])
            hs = lf['h_s'][()].reshape(-1, fine.size - 1)
            hf = lf['h_f'][()].reshape(-1, fine.size - 1)
        with h5py.File(field) as ff:
            Qs = ff['regions']['Q_s'][()].reshape(len(self.V), -1)
            Qf = ff['regions']['Q_f'][()].reshape(len(self.V), -1)
        edges = np.array(self.rmc.field_groups())
        gof = bfm.group_of_fine(fine, edges)
        dE = np.diff(fine)
        m_s = (self.V[:, None] * Qs[:, gof] * hs[rows] * dE).sum(0)
        m_f = (self.V[:, None] * Qf[:, gof] * hf[rows] * dE).sum(0)
        mm = m_s + m_f
        G = len(edges) - 1
        gm = np.bincount(gof, weights=mm, minlength=G)
        du = np.diff(np.log(fine))
        ul = gm[gof] * du / np.bincount(gof, weights=du, minlength=G)[gof]
        p = 0.5 * mm / mm.sum() + 0.5 * ul / ul.sum()
        lb = getattr(self, 'lane_boost', None)
        if lb:
            # importance for the loss: more lanes (with proportionally
            # smaller weights) in an energy range, e.g. the fuel resonances
            mid = 0.5 * (fine[:-1] + fine[1:])
            p = p * np.where((mid >= lb[0]) & (mid < lb[1]), lb[2], 1.0)
            p = p / p.sum()
        self.e_edges, self.e_cdf = fine, np.cumsum(p)
        self.p_E0 = p.copy()
        self.M_s, self.M_f = float(m_s.sum()), float(m_f.sum())
        # the lifted scattering emission per (region, fine bin) at unit
        # amplitude: the resonance-resolved birth density for common-state
        # estimators
        self.lfine = fine
        self.lift_s = np.abs(self.V[:, None] * Qs[:, gof] * hs[rows] * dE)

    # -- the control flux ---------------------------------------------------
    def _sweep(self, seed):
        t0 = time.time()
        if self.band_rays > 0:
            Phi, _ = self.rmc.band_sweep(self.band_rays, dead=40.0, active=200.0, seed=seed, tags=3)
            self.S += Phi
            self.n += 1
        self.cost['sweeps'] += time.time() - t0

    def phi_bar(self):
        if getattr(self, 'fixed_control', None) is not None:
            # a fixed control (e.g. the RESOLVE lane flux of the field,
            # decoded onto the bands), region-integrated per unit amplitude
            return self.fixed_control
        if self.mg is not None:
            return self.mg_control()
        return (self.n_prior * self.Phi_F + self.S) / (self.n_prior + self.n)

    def phi_ctl(self):
        """The control used this generation: the running average as of the
        last refresh (fixed before the generation's samples)."""
        if self.n == 0 or self.n - self._phi_n >= self.refresh_every or not hasattr(self, '_phi_c'):
            self._phi_c = self.phi_bar()
            self._phi_n = self.n
        return self._phi_c

    # -- particles of known signed cell amplitudes ---------------------------
    # -- randomized QMC states and adaptive line counts -----------------------
    def _rqmc_points(self, mode, n, seed):
        """[n, 10] scrambled Sobol' points: 7 for the state, 3 for the
        rotation of its line set. gen: a fresh scrambling per generation;
        seq: consecutive blocks of one scrambled sequence (fixed at the first
        call from the run's seed)."""
        from scipy.stats import qmc
        if mode == 'seq':
            if getattr(self, '_sob_seq', None) is None:
                self._sob_seq = qmc.Sobol(10, scramble=True, seed=np.random.default_rng([int(seed) % (2**32), 4242]))
            return self._sob_seq.random(n)
        return qmc.Sobol(10, scramble=True, seed=np.random.default_rng([int(seed) % (2**32), 4243])).random(n)

    def _line_key(self, reg, E):
        """Line-allocation cell of a state: material of its region and energy
        cell (8 per decade from 1e-5 eV)."""
        mat = np.clip(np.asarray(self.region_mat)[reg], 0, 1)
        eb = np.clip(np.floor(4.0 * (np.log10(np.maximum(E, 1e-5)) + 5.0)).astype(np.int64), 0, 99)
        return mat * 100 + eb

    def _line_counts(self, hy, reg, E, n, gen):
        """Per-state line counts M_c ~ sqrt(l_c) of the state's cell, with l_c
        the lagged mean importance-weighted line variance of a state's weight
        in the cell at one line (the allocation that minimizes the summed
        line variance at a fixed number of lines), normalized to the mean M
        of --hybrid and clipped. Fixed before the states' line draws, so every
        line estimate keeps its expectation."""
        ratio, mmin, mmax, start = hy['lines']
        M0 = int(hy.get('M', 64))
        st = getattr(self, '_line_st', None)
        if st is None or gen < start:
            return None
        key = self._line_key(reg, E)
        lm = np.where(st['n'] > 20, st['l'], np.nan)
        if not np.isfinite(lm).any():
            return None
        lm = np.where(np.isfinite(lm), lm, np.nanmedian(lm))
        raw = np.sqrt(np.maximum(lm[key], 0.0)) ** float(ratio)
        m = M0 * raw / max(float(np.mean(raw)), 1e-300)
        return np.clip(np.round(m), mmin, mmax).astype(np.int32)

    def _line_stats_update(self, hy, reg, E, lvw, cnt):
        """Lagged per-cell mean (exponential average over generations) of a
        state's line variance at one line, sigma_w^2 = M var(weight), weighted
        by the squared importance."""
        K = 200
        if getattr(self, '_line_st', None) is None:
            self._line_st = dict(l=np.zeros(K), n=np.zeros(K))
        st = self._line_st
        key = self._line_key(reg, E)
        x = lvw * cnt
        ok = np.isfinite(x)
        tot = np.bincount(key[ok], weights=x[ok], minlength=K)
        c = np.bincount(key[ok], minlength=K).astype(float)
        has = c > 0
        mean = np.where(has, tot / np.maximum(c, 1), 0.0)
        lam = 0.7
        st['l'] = np.where(has, np.where(st['n'] > 0, lam * st['l'] + (1 - lam) * mean, mean), st['l'])
        st['n'] = st['n'] + c

    def _place(self, c, n, edges, tag, rng, systematic=False, U=None):
        """About n particles for amplitudes c [R, n_bins]: cells by |c| with
        stochastic rounding (or, with systematic, exactly n cells by one
        systematic comb over the region-major cell order, so that every
        region and energy range receives its expected count to within one),
        uniform in the region and in the energy bin (edges), isotropic,
        weight c / E[n_cell]. Both give E[n_cell] = n |c| / sum |c|."""
        rep = self.rep
        a = np.abs(c).ravel()
        W = a.sum()
        if not W > 0.0 or n <= 0:
            return None
        expect = n * a / W
        if U is not None:
            # randomized QMC: exactly n states, cell by the inverse CDF of
            # the first coordinate over the region-major cell order, the
            # rest from the remaining coordinates; every state is marginally
            # a draw of the cell proposal, so E[n_cell] = n |c| / sum |c|
            cell = np.minimum(np.searchsorted(np.cumsum(a), U[:, 0] * W, side='right'), a.size - 1)
            w = c.ravel()[cell] / expect[cell]
            nbin = c.shape[1]
            reg, j = cell // nbin, cell % nbin
            mm = len(cell)
            lo, hi = rep.lo[reg], rep.hi[reg]
            r = lo + (hi - lo) * U[:, 1:4]
            ok = self.rmc.field_locate(r) == reg
            todo = np.flatnonzero(~ok)
            while todo.size:
                # rejected box points: independent redraws, uniform in the region
                cand = rep.lo[reg[todo]] + (rep.hi[reg[todo]] - rep.lo[reg[todo]]) * rng.random((todo.size, 3))
                ok2 = self.rmc.field_locate(cand) == reg[todo]
                r[todo[ok2]] = cand[ok2]
                todo = todo[~ok2]
            E = edges[j] + U[:, 4] * (edges[j + 1] - edges[j])
            mu = 2 * U[:, 5] - 1
            ph = 2 * np.pi * U[:, 6]
            st = np.sqrt(np.maximum(0.0, 1 - mu ** 2))
            u = np.column_stack([st * np.cos(ph), st * np.sin(ph), mu])
            return dict(r=r, u=u, E=E, w=w, tag=np.full(mm, tag, dtype=np.int32),
                        lc=np.full(mm, -1, np.int64), ln=np.full(mm, -1, np.int32),
                        pk=np.ones(mm, np.int8), pElo=edges[j].copy(), pEhi=edges[j + 1].copy())
        if systematic:
            cs = np.cumsum(expect)
            pts = rng.random() + np.arange(n)
            nb = np.bincount(np.minimum(np.searchsorted(cs, pts, side='right'), a.size - 1),
                             minlength=a.size).astype(np.int64)
        else:
            nb = np.floor(expect + rng.random(a.size)).astype(np.int64)
        live = np.flatnonzero(nb > 0)
        cell = np.repeat(live, nb[live])
        w = np.repeat(c.ravel()[live] / expect[live], nb[live])
        nbin = c.shape[1]
        reg, j = cell // nbin, cell % nbin
        mm = len(cell)
        r = np.empty((mm, 3))
        todo = np.arange(mm)
        while todo.size:
            lo, hi = rep.lo[reg[todo]], rep.hi[reg[todo]]
            cand = lo + (hi - lo) * rng.random((todo.size, 3))
            ok = self.rmc.field_locate(cand) == reg[todo]
            r[todo[ok]] = cand[ok]
            todo = todo[~ok]
        E = edges[j] + rng.random(mm) * (edges[j + 1] - edges[j])
        mu = 2 * rng.random(mm) - 1
        ph = 2 * np.pi * rng.random(mm)
        st = np.sqrt(np.maximum(0.0, 1 - mu ** 2))
        u = np.column_stack([st * np.cos(ph), st * np.sin(ph), mu])
        # placed with a known law: uniform in the region (its site is the
        # record), flat in [pElo, pEhi), isotropic
        return dict(r=r, u=u, E=E, w=w, tag=np.full(mm, tag, dtype=np.int32),
                    lc=np.full(mm, -1, np.int64), ln=np.full(mm, -1, np.int32),
                    pk=np.ones(mm, np.int8), pElo=edges[j].copy(), pEhi=edges[j + 1].copy())

    def _place_iid(self, c, n, edges, tag, rng):
        """About n particles for amplitudes c [R, n_bins] with a smooth
        energy law per region: N_r ~ stochastic rounding of n |c_r| / sum |c|
        particles in region r, each with its bin drawn independently with
        probability |c_rj| / |c_r| and its energy uniform in the bin, uniform
        in the region, isotropic, weight sgn(c_rj) sum |c| / n. Given its
        region, a particle's law is the table |c_rj| / (|c_r| dE_j) with the
        sign of its bin (pk 2): the signed table is kept in self.iid_law for
        the one-collision kernel (exact for any grouping that does not use the
        particle's own energy)."""
        rep = self.rep
        a = np.abs(c)
        ar = a.sum(1)
        W = float(ar.sum())
        if not W > 0.0 or n <= 0:
            return None
        expect = n * ar / W
        Nr = np.floor(expect + rng.random(ar.size)).astype(np.int64)
        live = np.flatnonzero(Nr > 0)
        reg = np.repeat(live, Nr[live])
        mm = len(reg)
        nbin = c.shape[1]
        j = np.empty(mm, np.int64)
        st_ = np.r_[0, np.cumsum(Nr[live])]
        for q, rr in enumerate(live):
            cdf = np.cumsum(a[rr]) / ar[rr]
            j[st_[q]:st_[q + 1]] = np.minimum(np.searchsorted(cdf, rng.random(Nr[rr]), side='right'), nbin - 1)
        w = np.sign(c[reg, j]) * (W / n)
        r = np.empty((mm, 3))
        todo = np.arange(mm)
        while todo.size:
            lo, hi = rep.lo[reg[todo]], rep.hi[reg[todo]]
            cand = lo + (hi - lo) * rng.random((todo.size, 3))
            ok = self.rmc.field_locate(cand) == reg[todo]
            r[todo[ok]] = cand[ok]
            todo = todo[~ok]
        E = edges[j] + rng.random(mm) * (edges[j + 1] - edges[j])
        mu = 2 * rng.random(mm) - 1
        ph = 2 * np.pi * rng.random(mm)
        st = np.sqrt(np.maximum(0.0, 1 - mu ** 2))
        uu = np.column_stack([st * np.cos(ph), st * np.sin(ph), mu])
        dE = np.diff(edges)
        law = np.where(ar[:, None] > 0, c / np.maximum(ar[:, None], 1e-300) / dE[None, :], 0.0)
        self.iid_law = dict(dens=law, edges=np.asarray(edges, float))
        return dict(r=r, u=uu, E=E, w=w, tag=np.full(mm, tag, dtype=np.int32),
                    lc=np.full(mm, -1, np.int64), ln=np.full(mm, -1, np.int32),
                    pk=np.full(mm, 2, np.int8), pElo=np.full(mm, float(edges[0])),
                    pEhi=np.full(mm, float(edges[-1])))

    # -- incident-first near part (forward-backward hybrid) ------------------
    def _inc_tables(self):
        """Per (material, group): bin edges, lane of every bin, elastic cross
        section per bin and the bins sorted by lane with cumulative draw
        weights du * Sigma_el (built once)."""
        if getattr(self, '_inc_tab', None) is not None:
            return self._inc_tab
        ctx = self.ctx
        tab = {}
        for (mi, g), inf in ctx['info'].items():
            e = np.asarray(ctx['grids'][g], float)
            du = np.diff(np.log(e))
            band = np.asarray(inf['band'], np.int64)
            sel = np.maximum(np.asarray(inf['sigma_el'], float), 0.0)
            w = du * sel
            order = np.argsort(band, kind='stable')
            L = int(np.asarray(inf['mass']).size)
            cnt = np.bincount(band, minlength=L)
            start = np.concatenate([[0], np.cumsum(cnt)])
            cw = np.cumsum(w[order])
            Wl = np.bincount(band, weights=w, minlength=L)
            tab[(mi, g)] = dict(e=e, du=du, band=band, sel=sel, order=order, start=start, cw=cw, W=Wl,
                                mass=np.asarray(inf['mass'], float))
        self._inc_tab = tab
        return tab

    def _inc_lane_table(self, phi, alpha, skip):
        """P(r, l): (1 - alpha) by the control's elastic collision mass V_r
        phi_rl <Sigma_el>_l, alpha by its flux mass V_r phi_rl; lanes wholly
        inside the carve-out (material skip[0], energies skip[1:3]) excluded."""
        tab = self._inc_tables()
        R, NL = phi.shape
        Wm = np.zeros((len(self.ctx['mats']), NL))
        inside = np.zeros((len(self.ctx['mats']), NL), bool)
        for (mi, g), t in tab.items():
            lo, hi = self.off[g], self.off[g] + t['W'].size
            Wm[mi, lo:hi] = t['W'] / np.maximum(t['mass'], 1e-300)
            if skip is not None and mi == skip[0]:
                e = t['e']
                emin = np.full(t['W'].size, np.inf)
                emax = np.zeros(t['W'].size)
                np.minimum.at(emin, t['band'], e[:-1])
                np.maximum.at(emax, t['band'], e[1:])
                inside[mi, lo:hi] = (emin >= skip[1]) & (emax <= skip[2])
        m = np.maximum(self.region_mat, 0)
        ok = (self.region_mat >= 0)[:, None] & ~inside[m]
        flux = np.where(ok, np.maximum(phi, 0.0), 0.0)            # region-integrated
        P1 = flux * Wm[m]
        P = (1.0 - alpha) * P1 / max(P1.sum(), 1e-300) + alpha * flux / max(flux.sum(), 1e-300)
        return P

    def _inc_density(self, P, reg, E):
        """Incident density per unit volume and energy (direction excluded)
        at regions reg and energies E: P(r, l) / V_r * Sigma_el,j / (W_ml E)."""
        tab = self._inc_tables()
        edges = np.array(self.rmc.field_groups())
        out = np.zeros(len(E))
        g = np.searchsorted(edges, E, side='right') - 1
        m = np.maximum(self.region_mat[reg], 0)
        for (mi, gg), t in tab.items():
            s = (g == gg) & (m == mi) & (reg >= 0)
            if not s.any():
                continue
            j = np.searchsorted(t['e'], E[s], side='right') - 1
            okj = (j >= 0) & (j < t['band'].size)
            jj = np.clip(j, 0, t['band'].size - 1)
            kb = t['band'][jj]
            Wl = t['W'][kb]
            val = P[reg[s], self.off[gg] + kb] / self.V[reg[s]] * t['sel'][jj] / np.where(Wl > 0, Wl, np.inf) / E[s]
            out[s] = np.where(okj, val, 0.0)
        return out

    def _inc_sample(self, P, N, rng):
        """N incident states (x, E, Omega) from P(r, l) x (du Sigma_el)/W in
        the lane x log-uniform in the bin, uniform in the region, isotropic."""
        tab = self._inc_tables()
        R, NL = P.shape
        cdf = np.cumsum(P.ravel())
        cell = np.minimum(np.searchsorted(cdf, rng.random(N) * cdf[-1], side='right'), cdf.size - 1)
        reg, lane = cell // NL, cell % NL
        g = np.searchsorted(self.off, lane, side='right') - 1
        kb = lane - self.off[g]
        m = np.maximum(self.region_mat[reg], 0)
        E = np.zeros(N)
        for (mi, gg), t in tab.items():
            s = np.flatnonzero((g == gg) & (m == mi))
            if s.size == 0:
                continue
            k = kb[s]
            c0 = np.where(t['start'][k] > 0, t['cw'][np.maximum(t['start'][k] - 1, 0)], 0.0)
            xq = c0 + rng.random(s.size) * t['W'][k]
            pos = np.searchsorted(t['cw'], xq, side='right')
            pos = np.clip(pos, t['start'][k], t['start'][k + 1] - 1)
            j = t['order'][pos]
            E[s] = t['e'][j] * np.exp(rng.random(s.size) * t['du'][j])
        rep = self.rep
        r = np.empty((N, 3))
        todo = np.arange(N)
        while todo.size:
            lo, hi = rep.lo[reg[todo]], rep.hi[reg[todo]]
            cand = lo + (hi - lo) * rng.random((todo.size, 3))
            ok = self.rmc.field_locate(cand) == reg[todo]
            r[todo[ok]] = cand[ok]
            todo = todo[~ok]
        mu = 2 * rng.random(N) - 1
        ph = 2 * np.pi * rng.random(N)
        st = np.sqrt(np.maximum(0.0, 1 - mu ** 2))
        u = np.column_stack([st * np.cos(ph), st * np.sin(ph), mu])
        return r, u, E, reg

    def _inc_nearpart(self, phi, a, hy, seed, rng):
        """The hybrid add-back by incident-first sampling with rotation (and
        optionally reflection) averaging at the sampled outgoing state."""
        inc = hy['inc']
        N, M = int(inc.get('N', 8000)), int(inc.get('M', 8))
        reflect = bool(inc.get('reflect', False))
        skip = hy.get('skip')
        P = self._inc_lane_table(phi, float(inc.get('alpha', 0.1)), skip)
        x, u, E, reg = self._inc_sample(P, N, rng)
        ca = float(inc.get('chord', -1.0))
        out = self.rmc.incident_nearpart(x, u, E, phi / self.V[:, None], M=M, reflect=reflect, a=a, seed=seed,
                                         chord_alpha=ca)
        if ca >= 0.0:
            x = out[:, 14:17].copy()
        p1 = self._inc_density(P, reg, E)
        import os as _os
        if _os.environ.get('RMC_INC_DUMP'):
            np.savez(_os.environ['RMC_INC_DUMP'], out=out, p1=p1, E=E, reg=reg, x=x, P=P)
        valid = out[:, 13] > 0
        S, A0, Ab = out[:, 4], out[:, 5], out[:, 6]
        w = np.zeros(N)
        if ca >= 0.0:
            # chord positions: the (x, Omega) density of a member is L p_t / (4 pi V),
            # so the uniform-position density p1 / (4 pi) becomes p1 L p_t / (4 pi);
            # over the M rotations the denominator sums L p_t
            lp1 = out[:, 17] / M
            valid = valid & (lp1 > 0)
            p1 = p1 * np.where(valid, lp1, 0.0)
        good = valid & (p1 > 0)
        w[good] = 4.0 * np.pi * S[good] * (A0[good] if inc.get('plain') else Ab[good]) / p1[good] / N
        if reflect:
            k1, k2, E2, s1, s2, Ar = out[:, 7], out[:, 8], out[:, 9], out[:, 10], out[:, 11], out[:, 12]
            rs = good & (k1 > 0) & (k2 > 0) & (s1 > 0) & (s2 > 0)
            p2 = np.zeros(N)
            p2[rs] = self._inc_density(P, reg[rs], E2[rs])
            if ca >= 0.0:
                p2 = p2 * out[:, 18] / M
            num = k1[rs] * Ab[rs] + k2[rs] * Ar[rs]
            den = k1[rs] * p1[rs] / (4.0 * np.pi * s1[rs]) + k2[rs] * p2[rs] / (4.0 * np.pi * s2[rs])
            w[rs] = num / den / N
        keep = valid & (w != 0.0)
        n = int(keep.sum())
        pz = dict(r=x[keep], u=out[keep, 1:4], E=out[keep, 0], w=w[keep], tag=np.zeros(n, np.int32),
                  lc=np.full(n, -1, np.int64), ln=np.full(n, -1, np.int32), pk=np.zeros(n, np.int8),
                  pElo=np.zeros(n), pEhi=np.zeros(n))
        self.info_inc = dict(N=N, M=M, n=n, W_plain=float(np.abs(4.0 * np.pi * S[good] * A0[good] / p1[good] / N).sum()),
                             w2_plain=float(((4.0 * np.pi * S[good] * A0[good] / p1[good] / N) ** 2).sum()))
        return pz

    def _state_shape(self):
        """The within-cell (depth x cosine) proposal of the common states
        (state_shape.py), built once; its exact shell volumes are a
        precompute cost."""
        if getattr(self, '_shape', None) is None:
            import state_shape
            import os
            beta = float(os.environ.get('RMC_SHAPE_BETA', 0.5))
            n_mu = int(os.environ.get('RMC_SHAPE_NMU', 4))
            self._shape = state_shape.StateShape(self.rmc, self.region_mat, self.rep.lo, self.rep.hi, self.sub,
                                                 beta=beta, n_mu=n_mu)
            self.cost['shape_precompute'] = self._shape.precompute_time
        return self._shape

    def _lifted_prop(self, base_sub, beta=0.5):
        """Proposal over (region, lift fine bin): beta times the lifted
        scattering emission (resonance-resolved) plus (1 - beta) times the
        sub-bin proposal base_sub spread flat in energy over the fine bins."""
        fine = self.lfine
        mid = 0.5 * (fine[:-1] + fine[1:])
        sb = np.clip(np.searchsorted(self.sub, mid, side='right') - 1, 0, len(self.sub) - 2)
        frac = np.diff(fine) / np.diff(self.sub)[sb]
        b = base_sub[:, sb] * frac[None, :]
        return beta * self.lift_s / self.lift_s.sum() + (1 - beta) * b / b.sum()

    def _shadow_prop(self, path, mat=0):
        """Proposal over (region, sub-bin): V_r int_bin S(E) dE / E in the
        regions of material mat, zero elsewhere, normalized."""
        if getattr(self, '_shadow_cache', None) is None:
            d = np.load(path)
            E, S = d['E'], d['S']
            u = np.log(E)
            c = np.concatenate([[0.0], np.cumsum(0.5 * (S[1:] + S[:-1]) * np.diff(u))])
            us = np.log(np.clip(self.sub, E[0], E[-1]))
            mass = np.diff(np.interp(us, u, c))
            P = np.outer((np.asarray(self.region_mat) == mat) * self.V, mass)
            self._shadow_cache = P / P.sum()
        return self._shadow_cache

    def _fine_index(self, reg, E):
        nf = len(self.lfine) - 1
        j = np.clip(np.searchsorted(self.lfine, E, side='right') - 1, 0, nf - 1)
        return reg * nf + j

    def _adaptive(self, key, prop0, imp=None, beta=0.5):
        """Defensive adaptive proposal over (region, sub-bin) cells: half
        prop0, half a lagged per-cell RMS of the estimate's cell mass
        |r(z)| |cell| from earlier generations (cells not yet visited take
        prop0's share at the visited cells' scale). Fixed before this
        generation's draws, so every weight stays exact."""
        p0 = prop0 / prop0.sum()
        st = getattr(self, '_ad', {}).get(key)
        if st is None or not (st['n'] > 0).any():
            return p0
        seen = st['n'] > 0
        rms = np.sqrt(st['s2'] / np.maximum(st['n'], 1)).reshape(p0.shape)
        seen = seen.reshape(p0.shape)
        if imp is not None:
            rms = rms * imp
        scale = rms[seen].sum() / max(p0[seen].sum(), 1e-300)
        A = np.where(seen, rms, scale * p0)
        return (1.0 - beta) * p0 + beta * A / A.sum()

    def _adapt_update(self, key, size, cells, vals):
        if not hasattr(self, '_ad'):
            self._ad = {}
        st = self._ad.setdefault(key, dict(n=np.zeros(size), s2=np.zeros(size)))
        np.add.at(st['n'], cells, 1.0)
        np.add.at(st['s2'], cells, vals ** 2)

    def _adj_cells(self, ua, pedges):
        """Cell importance [R, nbin] on (region, pedges bin): the lethargy mean of |u| over
        the fine bins of ua = (u [R, nF], fine edges), floored at 1e-3 of each region's
        maximum (any positive table is exact)."""
        u, fe = np.abs(ua[0]), np.asarray(ua[1], float)
        lfe = np.log(np.maximum(fe, 1e-5))
        lpe = np.log(np.maximum(pedges, 1e-5))
        out = np.zeros((u.shape[0], len(pedges) - 1))
        for j in range(len(pedges) - 1):
            lo_, hi_ = lpe[j], lpe[j + 1]
            ov = np.clip(np.minimum(lfe[1:], hi_) - np.maximum(lfe[:-1], lo_), 0.0, None)
            if ov.sum() > 0:
                out[:, j] = (u * ov[None, :]).sum(1) / ov.sum()
        mx = np.maximum(out.max(1, keepdims=True), 1e-300)
        return np.maximum(out, 1e-3 * mx)

    def _bank_cells(self, bank, pedges, cidx, shape):
        """Absolute weight of a population per (region, bin) cell, shaped like the proposal."""
        r = np.asarray(bank['r'], float)
        if len(r) == 0:
            return np.zeros(shape)
        reg = self.rmc.field_locate(r)
        E = np.asarray(bank['E'], float)
        ok = (reg >= 0) & (E > pedges[0]) & (E < pedges[-1])
        c = cidx(reg[ok], E[ok])
        n_ = int(np.prod(shape))
        return np.bincount(c, weights=np.abs(np.asarray(bank['w'], float)[ok]), minlength=n_)[:n_].reshape(shape)

    def _cell_index(self, reg, E):
        """Flat index of (region, sub-bin) cells for particles at (reg, E)."""
        j = np.clip(np.searchsorted(self.sub, E, side='right') - 1, 0, len(self.sub) - 2)
        return reg * (len(self.sub) - 1) + j

    # -- one generation -------------------------------------------------------
    def generation(self, a, b, k, seed):
        """The residual's particles of this generation: dict s, f of banks
        (r, u, E, w, tag) and per-term diagnostics in self.info."""
        rmc = self.rmc
        rng = np.random.default_rng(seed + 5)
        self.generation_index = getattr(self, 'generation_index', -1) + 1
        self._sweep(seed + 1)
        abar = (a[0] * self.M_s + a[1] * self.M_f) / (self.M_s + self.M_f)
        phi_c = self.phi_ctl()
        # the control's amplitude: any lam is exact (T2, T3 and T4 all use it);
        # lam = b moves the field-shaped mismatch (abar - b) F out of T4
        if getattr(self, 'control_amp', 'abar') == 'b':
            lam = (b[0] * self.M_s + b[1] * self.M_f) / (self.M_s + self.M_f)
        else:
            lam = abar
        phi = lam * phi_c                                    # region-integrated
        info = dict(abar=abar, lam=lam, n_sweeps=self.n)
        # T1, T2
        t0 = time.time()
        rmc.long_ray_set_lanes(self.chunk_len, 0)
        rmc.long_ray_set_t1_only(self.t2_band is not None)
        n_rays = self.n_rays if self.backward is None else int(self.backward.get('rays_f', self.n_rays))
        hy = self.hybrid
        carve = (self.backward or {}).get('carve')
        if hy is not None:
            rmc.set_hybrid(float(hy['d']), bool(hy.get('t1', False)))
            rmc.set_hybrid_ce(bool(hy.get('ce', False)))
            rmc.set_hybrid_all_images(bool(hy.get('allimg', False)))
            rmc.set_hybrid_skip(*(hy.get('skip') or (-1, 0.0, 0.0)))
            if hy.get('table'):
                # tabulated ordered paths (path_table.h), built once per
                # geometry and depth; the build time is a precompute cost
                if getattr(self, '_pt_key', None) != (tuple(hy['table']), float(hy['d'])):
                    nx, ny, nphi = hy['table']
                    import problems as _pb
                    _h = _pb.PITCH / 2
                    box = hy.get('box', (-_h, _h, -_h, _h))
                    self.pt_info = rmc.path_table_build(int(nx), int(ny), int(nphi), float(hy['d']), box)
                    self._pt_key = (tuple(hy['table']), float(hy['d']))
                    self.cost['path_table'] = self.cost.get('path_table', 0.0) + self.pt_info['build_time']
                rmc.path_table_set(True)
        if carve:
            # carve-out backward: the rays' scattering sites emit only inside
            # the carve-out, and the backward trace leaves it out
            rmc.set_hybrid_skip(*carve)
            rmc.set_carve(True)
        rmc.set_site_expo(bool(getattr(self, 'site_expo', False)))
        # splitting of heavy site points into independent outgoing draws:
        # the threshold is split_f times the previous generation's mean |w|
        # per ray point (any threshold is exact)
        sf_ = float(getattr(self, 'split_f', 0.0) or 0.0)
        prev = getattr(self, '_w_pt', None)
        rmc.set_split_w(sf_ * prev if (sf_ > 0.0 and prev) else 0.0)
        sres = getattr(self, 'site_res', None)
        rmc.set_site_res(sres is not None and sres > 0, float(sres or 0.05))
        beta = float(getattr(self, 'lane_adapt', 0.0) or 0.0)
        if beta > 0.0 and getattr(self, '_lane_n', None) is not None and (self._lane_n > 0).any():
            # lagged lane-energy proposal: a site's weight is proportional to
            # its lane's total site mass M over p_E(E), so the sum of squared
            # weights is smallest for p_E(E) proportional to sqrt(E[M^2 | E]);
            # bins not yet visited keep p_E0's share at the visited scale
            dE = np.diff(self.e_edges)
            seen = self._lane_n > 0
            rms = np.sqrt(self._lane_s2 / np.maximum(self._lane_n, 1)) * dE
            scale = rms[seen].sum() / max(self.p_E0[seen].sum(), 1e-300)
            A = np.where(seen, rms, scale * self.p_E0)
            pn = (1.0 - beta) * self.p_E0 / self.p_E0.sum() + beta * A / A.sum()
            dpb = float(getattr(self, 'd_beta', 0.0) or 0.0)
            if dpb > 0.0 and getattr(self, 'd_prop', None) is not None:
                # share d_beta of the ray energies from the pin difference
                # term's lagged rms contribution per fine bin (RayQoi): the
                # rays' estimators divide by the realized density, so exact
                pn = (1.0 - dpb) * pn + dpb * self.d_prop / self.d_prop.sum()
            self.e_cdf = np.cumsum(pn)
        rfl = float(getattr(self, 'ray_floor', 0.0) or 0.0)
        if rfl > 0.0:
            # defensive floor of the rays' energy proposal: half the static
            # emission proposal, half uniform in lethargy over the whole
            # grid, so that energies the adapted parts neglect (a starved
            # group, the fission spectrum's tail) keep a density bounded
            # below; fixed before the draws, so exact
            p_ = np.diff(np.concatenate([[0.0], self.e_cdf]))
            p_ = p_ / p_.sum()
            du_ = np.diff(np.log(np.maximum(self.e_edges, 1e-300)))
            fl_ = 0.5 * self.p_E0 / self.p_E0.sum() + 0.5 * du_ / du_.sum()
            self.e_cdf = np.cumsum((1.0 - rfl) * p_ + rfl * fl_)
        # mass-proportional site allocation: the reference site weight is
        # site_alloc times the previous generation's mean lane bound
        # C0 M / (p_E n_sites) (deterministic given the past, so exact)
        sal = float(getattr(self, 'site_alloc', 0.0) or 0.0)
        if sal > 0.0 and getattr(self, '_lane_bound', None):
            rmc.set_site_wref(sal * self._lane_bound, int(getattr(self, 'site_nmax', 16)))
        else:
            rmc.set_site_wref(0.0)
        qm = float(getattr(self, 'qoi_mix', 0.0) or 0.0)
        rmix = float(getattr(self, 'resp_mix', 0.0) or 0.0)
        if qm <= 0.0 and rmix > 0.0:
            # the depletion responses' share of the tally-only energies (round 22): per field group, the mean over
            # the responses of each response's share of its own low-part rate (the multigroup sweep flux of the
            # past generations times the response's collapsed cross section), uniform in lethargy within the
            # group, floored at 1e-3 of the rays' own proposal; mixed with the rays' proposal. Records at the
            # energies where the capture QOI seldom draws (the fast range: U-238 fission, the flux) then carry
            # bounded weights. Fixed before the draws, so exact.
            pr_ = np.diff(np.concatenate([[0.0], self.e_cdf]))
            pr_ = pr_ / pr_.sum()
            pdr = None
            try:
                ph_ = self.mg_flux().sum(0)                       # [R, G]
                rate = np.einsum('rgx,rg->gx', self.resp_sig_mg, ph_)
                share = rate / np.maximum(rate.sum(0, keepdims=True), 1e-300)
                wg = share.mean(1)
                import band_field as bfm
                fine_ = self.e_edges
                gof_ = bfm.group_of_fine(fine_, np.array(self.rmc.field_groups()))
                du_ = np.diff(np.log(np.maximum(fine_, 1e-300)))
                dug_ = np.bincount(gof_, weights=du_, minlength=len(wg))
                pdr = wg[gof_] * du_ / np.maximum(dug_[gof_], 1e-300)
                pdr = 0.999 * pdr / pdr.sum() + 0.001 * pr_
            except Exception as e_:
                pdr = None
                if not getattr(self, '_resp_mix_warned', False):
                    print(f'  resp mix: no proposal ({e_!r}); the rays\' own', flush=True)
                    self._resp_mix_warned = True
            if pdr is not None and np.isfinite(pdr).all():
                rmc.long_ray_set_qoi_cdf(np.cumsum((1.0 - rmix) * pr_ + rmix * pdr / pdr.sum()))
        if qm > 0.0:
            # the tally-only energies' own proposal: a defensive mixture of
            # the rays' (adapted to the residual's lanes) with the static
            # emission proposal p_E0, which covers every energy the field
            # emits at, so that the pin fission at energies the residual
            # seldom needs (fast fission) is never drawn with a tiny density;
            # fixed before the draws, so exact
            pr_ = np.diff(np.concatenate([[0.0], self.e_cdf]))
            pr_ = pr_ / pr_.sum()
            # the defensive part follows the multigroup low part's own fission
            # rate per group (the running sweep flux of the past generations
            # times nu Sigma_f), uniform in lethargy within each group, which
            # is the scale of the tally-only energies' integrand group by
            # group, so that no group carrying pin fission in the low part
            # is drawn with a tiny density
            fr = None
            try:
                ph_ = self.mg_flux().sum(0)                       # [R, G]
                m_ = np.asarray(self.region_mat)
                ok_ = m_ >= 0
                fr = (self.mg_nsf[m_[ok_]] * ph_[ok_]).sum(0)
            except Exception:
                fr = None
            fine_ = self.e_edges
            if fr is not None and np.isfinite(fr).all() and fr.sum() > 0:
                import band_field as bfm
                gof_ = bfm.group_of_fine(fine_, np.array(self.rmc.field_groups()))
                du_ = np.diff(np.log(np.maximum(fine_, 1e-300)))
                dug_ = np.bincount(gof_, weights=du_, minlength=len(fr))
                pd_ = (fr / fr.sum())[gof_] * du_ / np.maximum(dug_[gof_], 1e-300)
                # floor every group at 1e-3 of the rays' own share so that
                # nothing the rays could draw is impossible here
                pd_ = 0.999 * pd_ / pd_.sum() + 0.001 * pr_
            else:
                pd_ = self.p_E0 / self.p_E0.sum()
            rmc.long_ray_set_qoi_cdf(np.cumsum((1.0 - qm) * pr_ + qm * pd_ / pd_.sum()))
        fJ = getattr(self, 'f_cur_J', None)
        if fJ is not None:
            # first-moment control of the fission tag's T2 (its image is
            # exactly zero: nothing is added back), at the control's amplitude
            rmc.long_ray_set_fcur(lam * np.moveaxis(fJ, 0, -1) / self.V[:, None, None])
        try:
            rmc.long_ray_set_pair(bool(getattr(self, 'pair', False)))
            pts, st = rmc.long_ray_residual(n_rays, self.K, self.n_sites, self.e_edges, self.e_cdf,
                                            phi_cv=phi / self.V[:, None], a=a, k=k, tau_dead=self.tau_dead,
                                            active=self.active, seed=seed, merge=self.merge)
        finally:
            if fJ is not None:
                rmc.long_ray_set_fcur(None)
            if hy is not None:
                rmc.set_hybrid(0.0, False)
                rmc.path_table_set(False)
            if carve:
                rmc.set_carve(False)
        self.cost['rays'] += time.time() - t0
        rmc.set_split_w(0.0)
        rmc.set_site_wref(0.0)
        if sal > 0.0:
            El, Ml = rmc.long_ray_lanes()
            if len(El):
                cdf = self.e_cdf
                jb = np.clip(np.searchsorted(self.e_edges, El, side='right') - 1, 0, len(cdf) - 1)
                pj = np.diff(np.concatenate([[0.0], cdf]))[jb] / cdf[-1] / np.diff(self.e_edges)[jb]
                C0 = 4.0 * np.pi * self.vbox / (self.active * n_rays * self.K) * (0.5 if getattr(self, 'pair', False) else 1.0)
                self._lane_bound = float(np.mean(C0 * Ml / (pj * self.n_sites)))
            info['sites_drawn'] = st.get('sites_drawn', 0.0)
        info['rays'] = st
        if len(pts['w']):
            # mean |w| per unsplit draw: total over the number of site draws
            self._w_pt = float(np.abs(pts['w']).sum()) / max(1, len(np.unique(
                np.column_stack([pts['ray'], pts['r'][:, 0]]), axis=0))) if 'ray' in pts else \
                float(np.abs(pts['w']).mean())
        if float(getattr(self, 'lane_adapt', 0.0) or 0.0) > 0.0:
            El, Ml = rmc.long_ray_lanes()
            nb = len(self.e_edges) - 1
            if getattr(self, '_lane_n', None) is None:
                self._lane_n, self._lane_s2 = np.zeros(nb), np.zeros(nb)
            jb = np.clip(np.searchsorted(self.e_edges, El, side='right') - 1, 0, nb - 1)
            np.add.at(self._lane_n, jb, 1.0)
            np.add.at(self._lane_s2, jb, Ml ** 2)
        if self.mg is not None:
            # this generation's multigroup lanes and per-tag CE constants join
            # the running sums after its residual is drawn: the control of a
            # generation never depends on its own rays (lagged)
            m = rmc.long_ray_get_mg()
            self.mg_I += m['I']
            self.mg_len += m['len']
            self._mg_last = (np.array(m['I'], float), np.array(m['len'], float))
            if getattr(self, 'ql_on', False):
                # the QOI's RESOLVE lanes on the same rays (patch 0099)
                I_, m0_, m1_ = rmc.long_ray_get_qoi_lanes()
                if I_.size:
                    if getattr(self, 'ql_I', None) is None:
                        self.ql_I = np.zeros((2, len(self.V), I_.size // (2 * len(self.V))))
                        self.ql_len = np.zeros(len(self.V))
                    self.ql_I += I_.reshape(self.ql_I.shape)
                    self.ql_len += np.asarray(m['len'], float).reshape(-1)
                    # this generation's own lane integrals (the run-level noise
                    # of the accumulated lane flux, for the variance theory)
                    self._ql_last = (I_.reshape(self.ql_I.shape).copy(), np.asarray(m['len'], float).reshape(-1).copy())
                    if getattr(self, 'ql_S', None) is not None:
                        # raw per-generation lane ingredients in the production
                        # contraction (lanes weighted by S, QOI regions), for the
                        # predictive-theory operation log: the run's lane flux is
                        # the ratio of their sums
                        rg = self.ql_reg
                        self.ql_log_I.append((self.ql_S[None] * self._ql_last[0]).sum(-1)[:, rg])
                        self.ql_log_len.append(self._ql_last[1][rg])
                        if getattr(self, 'resp_Sx', None) is not None:
                            # the responses' lane integrals of this generation [2, QOI regions, NX]
                            # (responses.py lanes mode, round 21)
                            self.resp_rx_log.append(np.einsum('trl,rlx->trx', self._ql_last[0][:, rg],
                                                              self.resp_Sx[rg]).astype(np.float32))
                        if getattr(self, 'gcl_on', False):
                            # geometric control lanes of this generation [NC, QOI regions] (round 15)
                            G_ = rmc.long_ray_get_gcl()
                            self.gcl_log_I.append(G_.reshape(self.gcl_NC, -1)[:, rg].astype(np.float32))
                            if getattr(self, 'gcl_mg_log', None) is not None:
                                # this generation's multigroup lane integrals [2, QOI regions, G]: the
                                # depletion responses' low part (responses.py) is linear in them (round 19)
                                self.gcl_mg_log.append(np.asarray(m['I'], float)[:, rg, :].astype(np.float32))
                self._ql_rec = (m0_, m1_)
            self.XLt['X'] += m['X']
            self.XLt['L'] += m['L']
            self.XLt['n'] += 1
            self.n += 1
            info['mg'] = self.mg_low(a)
            info['mg_unit'] = self.mg_low()
        p2 = None
        if self.t2_band is not None:
            t1 = time.time()
            nr, ns, nsm = self.t2_band
            p2, Phi2, inf2 = rmc.band_ray_t2(nr, ns, phi / self.V[:, None], a=a, k=k, n_sample=nsm,
                                             seed=seed + 101)
            info['t2_band'] = inf2
            if self.lane_control:
                self.S += Phi2 / abar       # lagged: used from the next generation
                self.n += 1
            self.cost['sweeps'] += time.time() - t1
        # the lanes' own estimates of the field's CE production and net loss
        # at these amplitudes (for running constants)
        self.XL = (st['X'], st['L'], tuple(a))
        self._last_tallies = pts.get('tallies')
        if getattr(self, 'ql_on', False) and self._last_tallies is not None and getattr(self, '_ql_rec', None) is not None:
            tl_ = self._last_tallies
            idx_ = np.flatnonzero(np.asarray(tl_.get('lane', [])) == -2)
            m0_, m1_ = self._ql_rec
            if len(idx_) == len(m0_):
                tl_['ml0'] = np.full(len(tl_['lane']), np.nan)
                tl_['ml1'] = np.full(len(tl_['lane']), np.nan)
                tl_['ml0'][idx_] = m0_
                tl_['ml1'][idx_] = m1_
        if self.lane_control:
            t1 = time.time()
            tl = pts['tallies']
            C0 = 4.0 * np.pi * self.vbox / (self.active * self.n_rays * self.K)
            if getattr(self, 'pair', False):
                C0 *= 0.5
            Phi = np.zeros_like(self.Phi_F)
            lk = tl['lane'] >= 0
            np.add.at(Phi, (tl['region'][lk], tl['lane'][lk]), C0 * tl['value'][lk] / tl['pE'][lk])
            # the lanes carry a . Q^F; the control is per unit amplitude
            self.S += Phi / abar
            self.n += 1
            self.cost['sweeps'] += time.time() - t1
        if self.chunk_len > 0:
            ch = rmc.lane_chunks(0)
            nC = len(ch['E'])
            rg = np.random.default_rng(seed + 9)
            order = np.lexsort((rg.random(nC), np.maximum(ch['region'], 0), np.floor(np.log10(ch['E']) * getattr(self, 'lane_ekey', 10))))
            G = self.lane_group
            n_g = (nC + G - 1) // G
            gid = np.empty(nC, np.int64)
            gid[order] = np.arange(nC) // G
            self.lane_groups = dict(gid=gid, members=order.astype(np.int64), E=np.asarray(ch['E']),
                                    region=np.asarray(ch['region']),
                                    offset=np.minimum(np.arange(n_g + 1) * G, nC).astype(np.int64))
            info['chunks'] = int(nC)
        info['n_points'] = int(len(pts['w']))
        # T3
        # T3 and K_low phi are linear in phi = abar phi_bar: recomputed only
        # when phi_bar changes (a sweep), then scaled
        t0 = time.time()
        if getattr(self, '_cache_n', None) != self._phi_n:
            pb = phi_c
            em = dtm.emission(self.dk, pb, self.off, self.region_mat, self.n_sub, self.nF)
            c = self.tables.collide(pb, self.off, self.region_mat, which=('el', 'ne', 'fp'))
            self._cache = dict(T3s=em['el'], T3f=em['fp'], Ks=c['el'] + c['ne'], Kf=c['fp'])
            self._cache_n = self._phi_n
        C = self._cache
        T3 = dict(s=lam * C['T3s'], f=lam * C['T3f'] / k)
        if self.F_sub is not None:
            # the field is resolved on the sub-bins: T4 there (K_low flat in
            # each fine bin), so that T3 + T4 = lam K phi - b F cell by cell
            rep = lambda x: np.repeat(x / self.n_sub, self.n_sub, axis=1)
            T4 = dict(s=lam * rep(C['Ks']) - b[0] * self.F_sub['s'],
                      f=lam * rep(C['Kf']) / k - b[1] * self.F_sub['f'])
            terms = {t: (('T3', T3[t], self.sub), ('T4', T4[t], self.sub)) for t in 'sf'}
        else:
            T4 = dict(s=lam * C['Ks'] - b[0] * self.F['s'], f=lam * C['Kf'] / k - b[1] * self.F['f'])
            terms = {t: (('T3', T3[t], self.sub), ('T4', T4[t], self.fine)) for t in 'sf'}
        t4sub = (lambda x: x) if self.F_sub is not None else \
            (lambda x: np.repeat(x / self.n_sub, self.n_sub, axis=1))
        if hy is not None and hy.get('t34'):
            T34n = np.abs(T3['s'] + t4sub(T4['s']))
            self._t34_prop = T34n / max(T34n.sum(), 1e-300)
            import crn
            crn.share('t34', self, ('_t34_prop',))
        if getattr(self, 'combine_t34', False):
            # both flat in their cells: T4 spread flat into the sub-bins and
            # netted with T3 cell by cell before placement (exact)
            for t in 'sf':
                info[f'{t}_T3_abs'] = float(np.abs(T3[t]).sum())
                info[f'{t}_T4_abs'] = float(np.abs(T4[t]).sum())
            terms = {t: (('T34', T3[t] + t4sub(T4[t]), self.sub),)
                     for t in 'sf'}
        self.cost['data'] += time.time() - t0
        if self.backward is not None:
            # scattering: backward estimate at sampled outgoing states replaces
            # the rays' tag-s points and the placed T3, T4 of tag s
            t0 = time.time()
            bw = self.backward
            T34s = T3['s'] + t4sub(T4['s'])
            Fs = np.repeat(np.abs(self.F['s']) / self.n_sub, self.n_sub, axis=1)
            al = float(bw.get('alpha', 0.5))
            prop = al * np.abs(T34s) / max(np.abs(T34s).sum(), 1e-300) + (1 - al) * Fs / Fs.sum()
            if bw.get('adapt'):
                prop = self._adaptive('bw', prop)
            pedges, cidx = self.sub, self._cell_index
            if bw.get('lifted'):
                prop = self._lifted_prop(prop, float(bw.get('lifted')))
                pedges, cidx = self.lfine, self._fine_index
            pz = self._place(prop, int(bw.get('Nz', 4000)), pedges, 0, rng)
            f_sh, cells_sh = None, None
            if bw.get('shape'):
                pz, f_sh, cells_sh = self._state_shape().redraw(pz, rng)
            # pz['w'] = prop_cell / E[n_cell]: E[n_cell] = Nz prop_cell / sum(prop)
            # weight = r(z) |cell| / E[n_cell], |cell| = V_r dE 4 pi
            reg = self.rmc.field_locate(pz['r'])
            dE = pz['pEhi'] - pz['pElo']
            rmc.set_mu_is(int(bw.get('mu_is', 0) or 0))
            rr = rmc.backward_residual_s(pz['r'], pz['u'], pz['E'], phi / self.V[:, None],
                                         M=int(bw.get('M', 16)), J=int(bw.get('J', 64)), a=a, b_s=b[0],
                                         rr_tau=float(bw.get('rr_tau', 2.0)), rr_p=float(bw.get('rr_p', 0.5)),
                                         seed=seed + 77)
            rmc.set_mu_is(0)
            if carve:
                rmc.set_hybrid_skip(-1, 0.0, 0.0)
            # _place gave w = prop_cell / E[n_cell] = sum(prop) / Nz for every particle
            n_exp = int(bw.get('Nz', 4000)) / prop.sum()
            cell_meas = self.V[reg] * dE * 4.0 * np.pi
            if f_sh is not None:
                # within-cell shape: the density relative to the uniform law
                g_u = rr[:, 0] * cell_meas / (n_exp * prop.ravel()[cidx(reg, pz['E'])])
                self._shape.update(cells_sh, g_u)
                cell_meas = cell_meas / f_sh
            pz['w'] = rr[:, 0] * cell_meas / (n_exp * prop.ravel()[cidx(reg, pz['E'])])
            self._bw_rr = rr * (cell_meas / (n_exp * prop.ravel()[cidx(reg, pz['E'])]))[:, None]
            if bw.get('adapt'):
                self._adapt_update('bw', prop.size, cidx(reg, pz['E']), np.abs(rr[:, 0]) * cell_meas)
            pz['pk'] = np.zeros(len(pz['w']), np.int8)
            info['s_bw_ess'] = float(np.abs(pz['w']).sum() ** 2 / max((pz['w'] ** 2).sum(), 1e-300) / len(pz['w']))
            self._bw_parts = pz
            info['s_bw_abs'] = float(np.abs(pz['w']).sum())
            info['s_bw_net'] = float(pz['w'].sum())
            info['s_bw_n'] = int(len(pz['w']))
            info['s_bw_parts'] = [float(np.abs(rr[:, j] * cell_meas / (n_exp * prop.ravel()[cidx(reg, pz["E"])])).sum())
                                  for j in (1, 2, 3)]
            self.cost['backward'] = self.cost.get('backward', 0.0) + time.time() - t0
        self._hy_parts = None
        if hy is not None:
            # add-back of the hybrid control: K(g psi~_d + dpsi_d - phi~) by
            # common-state integration at states drawn from |F_s|
            t0 = time.time()
            Fs = np.repeat(np.abs(self.F['s']) / self.n_sub, self.n_sub, axis=1)
            Nz = int(hy.get('Nz', 1000))
            t34_on = bool(hy.get('t34')) and getattr(self, '_t34_prop', None) is not None
            if t34_on:
                # proposal mixed with |T3 + T4| (of the previous generation's
                # control: fixed before this generation's draws)
                bt = float(hy.get('t34'))
                Fs = (1.0 - bt) * Fs / Fs.sum() + bt * self._t34_prop
            pedges, cidx = self.sub, self._cell_index
            self._fs_base = Fs / Fs.sum()
            if hy.get('shadow'):
                # mixture with the elastic resonance shadow of the fuel: cell
                # mass V_r int S(E) dE / E over the sub-bin, S the in-scatter
                # density of a flat flux (precomputed, shadow_fuel.npz), so
                # that outgoing states sit below the resonances where the
                # images' kernel peaks; fixed before the draws, so exact
                bt = float(hy['shadow'][0])
                Fs = (1.0 - bt) * Fs / Fs.sum() + bt * self._shadow_prop(hy['shadow'][1])
            if hy.get('lifted'):
                Fs = self._lifted_prop(Fs, float(hy.get('lifted')))
                pedges, cidx = self.lfine, self._fine_index
            imp = None
            si = getattr(self, 'state_imp', None)
            ua = getattr(self, 'adj_imp', None)
            if ua is not None:
                # the low-order adjoint as the add-back's importance (patch 0098): the cell mean
                # of |u| over the fine lift bins, u the stored RESOLVE emission importance of the
                # response; the proposal follows |r| |u|; exact for any table
                key_ = ('adj', len(pedges), Fs.shape)
                if getattr(self, '_imp_key', None) != key_:
                    self._imp_cells = self._adj_cells(ua, np.asarray(pedges))
                    self._imp_key = key_
                imp = self._imp_cells
                self._fs_noimp = Fs
                Fs = Fs * imp
            elif si is not None:
                # pin-shape importance of the cells (shape_importance.py):
                # the proposal follows |r| times the importance, the optimal
                # proposal of the injection's floor; exact for any table
                key_ = (len(pedges), Fs.shape)
                if getattr(self, '_imp_key', None) != key_:
                    import shape_importance as shi
                    self._imp_cells = shi.cell_importance(si, self.rep, self.region_mat, np.asarray(pedges))
                    self._imp_key = key_
                imp = self._imp_cells ** float(getattr(self, 'state_imp_gamma', 1.0))
                self._fs_noimp = Fs
                Fs = Fs * imp
            if hy.get('adapt'):
                # after lifting, so the lagged statistics live on the same cells
                Fs = self._adaptive('hyb', Fs, imp=imp, beta=float(getattr(self, 'adapt_beta', 0.5)))
            bk = getattr(self, 'bank_cells_src', None)
            bb_ = float(getattr(self, 'bank_prop', 0.0) or 0.0)
            if bb_ > 0.0 and bk is not None:
                # residual states along the bank (patch 0098): mixture with the incoming
                # bank's absolute weight per (region, bin) cell, times |u| when the adjoint
                # importance is on; the bank is fixed before the draws, so exact
                Bc = self._bank_cells(bk, np.asarray(pedges), cidx, Fs.shape)
                if imp is not None:
                    Bc = Bc * imp
                if Bc.sum() > 0:
                    Fs = (1.0 - bb_) * Fs / Fs.sum() + bb_ * Bc / Bc.sum()
                    info['bank_prop'] = bb_
            mix_ = float(getattr(self, 'state_imp_mix', 1.0))
            if imp is not None and mix_ < 1.0:
                # defensive mixture with the proposal without the importance:
                # every state's weight is at most 1/(1 - mix) times its weight
                # under that proposal (fixed before the draws, exact)
                P0_ = self._fs_noimp
                if hy.get('adapt'):
                    P0_ = self._adaptive('hyb', P0_, imp=None, beta=float(getattr(self, 'adapt_beta', 0.5)))
                Fs = (1.0 - mix_) * P0_ / P0_.sum() + mix_ * Fs / Fs.sum()
            hfl = float(getattr(self, 'hyb_floor', 0.0) or 0.0)
            if hfl > 0.0:
                # defensive floor: a share of the states uniform in volume
                # and lethargy over every (region, bin) cell with a material,
                # so that no cell whose defect is large relative to its
                # emission (the fission spectrum's tail above 10 MeV in a
                # fast lattice) is drawn with a tiny density; fixed before
                # the draws, so exact
                pe_ = np.asarray(pedges, float)
                du_ = np.diff(np.log(np.maximum(pe_, 1e-300)))
                vol_ = np.where(np.asarray(self.region_mat) >= 0, self.V, 0.0)
                U_ = vol_[:, None] * du_[None, :]
                if U_.shape == Fs.shape and U_.sum() > 0:
                    Fs = (1.0 - hfl) * Fs / Fs.sum() + hfl * U_ / U_.sum()
            if hy.get('inc'):
                rmc.set_hybrid(float(hy['d']), bool(hy.get('t1', False)))
                rmc.set_hybrid_ce(bool(hy.get('ce', False)))
                rmc.set_hybrid_all_images(bool(hy.get('allimg', False)))
                rmc.path_table_set(bool(hy.get('table')))
                try:
                    pz = self._inc_nearpart(phi, a, hy, seed + 79, rng)
                finally:
                    rmc.set_hybrid(0.0, False)
                    rmc.path_table_set(False)
                self._hy_parts = pz
                info['s_hyb_abs'] = float(np.abs(pz['w']).sum())
                info['s_hyb_net'] = float(pz['w'].sum())
                info['s_hyb_ess'] = float(np.abs(pz['w']).sum() ** 2 / max((pz['w'] ** 2).sum(), 1e-300) / max(len(pz['w']), 1))
                info['inc'] = self.info_inc
                self.cost['hybrid'] = self.cost.get('hybrid', 0.0) + time.time() - t0
            else:
                rim = hy.get('rim')
                fan = hy.get('fan')
                Kf = int(fan[0]) if fan else 1
                Kd = int(hy.get('dirs', 1) or 1)
                Ns = int(round(float(rim[0]) * Nz)) if rim else 0
                # with a fan, Nz counts every state: (Nz - Ns) / K primaries;
                # with direction clusters, (Nz - Ns) / (K Kd) positions and
                # energies, each with Kd directions
                anti = bool(hy.get('anti')) and Kf == 1 and Kd == 1
                Uq = None
                rot_q = None
                if hy.get('rqmc'):
                    if anti or Kf > 1 or Kd > 1:
                        raise ValueError('hybrid rqmc: not with antithetic, fan or direction-cluster states')
                    Uq = self._rqmc_points(hy['rqmc'], Nz - Ns, seed)
                    rot_q = Uq[:, 7:10]
                pz = self._place(Fs, (Nz - Ns) // (2 if anti else Kf * Kd), pedges, 0, rng,
                                 systematic=bool(hy.get('sys')), U=(Uq[:, :7] if Uq is not None else None))
                if Kd > 1:
                    # direction clusters: every primary position and energy
                    # carries Kd directions, a fixed Kd-point spherical set
                    # under an independent uniformly random rotation, so every
                    # member is marginally a draw of the isotropic cell
                    # proposal and the expected state density is Kd times the
                    # primaries' (exact); their first flights together are a
                    # Kd-point quadrature of the state's outgoing directions
                    pz = _direction_clusters(pz, Kd, rng)
                if anti:
                    # antithetic directions: every primary is paired with the
                    # same position and energy and the opposite direction;
                    # both members are marginally draws of the isotropic cell
                    # proposal, so the expected density at every state is that
                    # of (Nz - Ns) independent draws (exact), while the pair's
                    # first flights see opposite sides of the state
                    pz = {k_: (np.concatenate([pz[k_], -pz[k_]]) if k_ == 'u'
                               else np.concatenate([pz[k_], pz[k_]])) for k_ in pz}
                nb1 = len(pz['w'])
                if Ns > 0:
                    # second batch: Ns states uniform in the fuel's surface
                    # shell R - delta < r < R, energies from the fuel marginal
                    # of Fs; every state is weighted by the summed expected
                    # density of both batches (exact)
                    _, dl, Rr, cx, cy, z0, z1 = rim
                    nbin = Fs.shape[1]
                    pE = Fs[np.asarray(self.region_mat) == 0].sum(0)
                    pE = pE / pE.sum()
                    jj = rng.choice(nbin, Ns, p=pE)
                    rr2 = (Rr - dl) ** 2 + ((Rr ** 2) - (Rr - dl) ** 2) * rng.random(Ns)
                    ph_ = 2 * np.pi * rng.random(Ns)
                    rs = np.column_stack([cx + np.sqrt(rr2) * np.cos(ph_), cy + np.sqrt(rr2) * np.sin(ph_),
                                          z0 + (z1 - z0) * rng.random(Ns)])
                    mu_ = 2 * rng.random(Ns) - 1
                    ph2 = 2 * np.pi * rng.random(Ns)
                    st_ = np.sqrt(np.maximum(0.0, 1 - mu_ ** 2))
                    us = np.column_stack([st_ * np.cos(ph2), st_ * np.sin(ph2), mu_])
                    Es = pedges[jj] + rng.random(Ns) * (pedges[jj + 1] - pedges[jj])
                    sh = dict(r=rs, u=us, E=Es, w=np.zeros(Ns), tag=np.zeros(Ns, np.int32),
                              lc=np.full(Ns, -1, np.int64), ln=np.full(Ns, -1, np.int32),
                              pk=np.ones(Ns, np.int8), pElo=pedges[jj].copy(), pEhi=pedges[jj + 1].copy())
                    pz = {k_: np.concatenate([pz[k_], sh[k_]]) for k_ in pz}
                    self._rim_dens = (Ns, pE, np.pi * (Rr ** 2 - (Rr - dl) ** 2) * (z1 - z0), Rr, dl, cx, cy)
                nfan = 0
                if Kf > 1:
                    # energy fan: K - 1 siblings of every primary at its position
                    # and direction, energies E exp(eps) with eps ~ U(-delta,
                    # delta); every state is weighted by the summed expected
                    # density of all batches (exact), and the siblings' common
                    # line makes their grandchildren's two-collision laws
                    # overlap, so that the fine-energy sign structure of the
                    # add-back cancels in the reweighting groups
                    dlf = float(fan[1])
                    rp_ = np.repeat(np.arange(nb1), Kf - 1)
                    Ek_ = pz['E'][rp_] * np.exp(rng.uniform(-dlf, dlf, size=rp_.size))
                    okf = (Ek_ > pedges[0]) & (Ek_ < pedges[-1])
                    rp_, Ek_ = rp_[okf], Ek_[okf]
                    jk_ = np.clip(np.searchsorted(pedges, Ek_, side='right') - 1, 0, len(pedges) - 2)
                    nfan = len(Ek_)
                    sibs = dict(r=pz['r'][rp_].copy(), u=pz['u'][rp_].copy(), E=Ek_, w=np.zeros(nfan),
                                tag=np.zeros(nfan, np.int32), lc=np.full(nfan, -1, np.int64),
                                ln=np.full(nfan, -1, np.int32), pk=np.ones(nfan, np.int8),
                                pElo=pedges[jk_].copy(), pEhi=pedges[jk_ + 1].copy())
                    pz = {k_: np.concatenate([pz[k_], sibs[k_]]) for k_ in pz}
                f_sh, cells_sh = None, None
                if hy.get('shape'):
                    pz, f_sh, cells_sh = self._state_shape().redraw(pz, rng)
                reg = self.rmc.field_locate(pz['r'])
                dE = pz['pEhi'] - pz['pElo']
                rmc.set_hybrid(float(hy['d']), bool(hy.get('t1', False)))
                rmc.set_hybrid_ce(bool(hy.get('ce', False)))
                rmc.set_hybrid_all_images(bool(hy.get('allimg', False)))
                rmc.set_mu_is(int(hy.get('mu_is', 0) or 0))
                rmc.path_table_set(bool(hy.get('table')))
                nstate = len(pz['E'])
                lcount, rot_all = None, None
                if rot_q is not None:
                    # the primary states' line rotations from their QMC points,
                    # the rim batch's from independent uniforms
                    rot_all = np.vstack([rot_q, rng.random((nstate - len(rot_q), 3))])
                if hy.get('lines'):
                    lcount = self._line_counts(hy, reg, pz['E'], nstate, self.generation_index)
                want_var = bool(hy.get('lines')) or bool(os.environ.get('RMC_LINE_VAR'))
                lvar = None
                if lcount is not None or rot_all is not None or want_var:
                    lvar = rmc.set_line_options(nstate, count=lcount, rot=rot_all, want_var=want_var)
                try:
                    rr = rmc.backward_residual_s(pz['r'], pz['u'], pz['E'], phi / self.V[:, None],
                                                 M=int(hy.get('M', 64)), J=0, a=a, b_s=b[0],
                                                 seed=seed + 79, hybrid=True)
                    if os.environ.get('RMC_HYB_DUMP2'):
                        # diagnostic: a second, independent evaluation of the
                        # same states (line noise against structure)
                        self._hyb_rr2 = rmc.backward_residual_s(pz['r'], pz['u'], pz['E'], phi / self.V[:, None],
                                                                M=int(hy.get('M', 64)), J=0, a=a, b_s=b[0],
                                                                seed=seed + 7979, hybrid=True)
                finally:
                    rmc.set_hybrid(0.0, False)
                    rmc.set_mu_is(0)
                    rmc.path_table_set(False)
                    rmc.set_line_options(-1)
                if os.environ.get('RMC_ADDBACK_TEST'):
                    # gate of the state proposals: a smooth known integrand in
                    # place of the add-back
                    # (1 + 4 r^2) times the base proposal's density, which every
                    # proposal covers with a bounded weight
                    rr = np.zeros_like(rr)
                    ci_t = cidx(reg, pz['E'])
                    sp_ = (1.0 + 4.0 * (pz['r'][:, 0] ** 2 + pz['r'][:, 1] ** 2)) \
                        if os.environ.get('RMC_ADDBACK_TEST') != '2' else 1.0
                    # (test 2: energy-only, total exactly sum of the base proposal = 1)
                    rr[:, 0] = sp_ * self._fs_base.ravel()[ci_t] / (self.V[reg] * dE * 4.0 * np.pi)
                n_exp = ((2 * ((Nz - Ns) // 2)) if anti else (Kd * ((Nz - Ns) // (Kf * Kd)))) / Fs.sum()
                info['s_hyb_dirs'] = int(Kd)
                cm_ = self.V[reg] * dE * 4.0 * np.pi
                ci_ = cidx(reg, pz['E'])
                if f_sh is not None:
                    self._shape.update(cells_sh, rr[:, 0] * cm_ / (n_exp * Fs.ravel()[ci_]))
                    cm_ = cm_ / f_sh
                pz['w'] = rr[:, 0] * cm_ / (n_exp * Fs.ravel()[ci_])
                _dens = n_exp * Fs.ravel()[ci_] / cm_      # state density per unit volume, energy, sr
                if Kf > 1:
                    if f_sh is not None:
                        raise ValueError('hybrid fan: the state shape is not supported')
                    # expected densities per unit volume, energy and steradian
                    d1f = n_exp * Fs.ravel()[ci_] / cm_
                    # siblings: (K-1)/(2 delta E) int over [E e^-d, E e^d] of d1
                    nbin = Fs.shape[1]
                    Cc = np.concatenate([np.zeros((Fs.shape[0], 1)), np.cumsum(Fs, axis=1)], axis=1)
                    def cumF(rg, Ex):
                        jx = np.clip(np.searchsorted(pedges, Ex, side='right') - 1, 0, nbin - 1)
                        fr = np.clip((Ex - pedges[jx]) / (pedges[jx + 1] - pedges[jx]), 0.0, 1.0)
                        val = Cc[rg, jx] + fr * Fs[rg, jx]
                        return np.where(Ex <= pedges[0], 0.0, np.where(Ex >= pedges[-1], Cc[rg, -1], val))
                    Ein = pz['E']
                    win = cumF(reg, Ein * np.exp(dlf)) - cumF(reg, Ein * np.exp(-dlf))
                    dsf = (Kf - 1) / (2.0 * dlf * Ein) * n_exp * win / (self.V[reg] * 4.0 * np.pi)
                    dtot = d1f + dsf
                    if Ns > 0:
                        Ns_, pE_, Vsh, Rr, dl, cx, cy = self._rim_dens
                        jb = ci_ % Fs.shape[1]
                        rad_ = np.hypot(pz['r'][:, 0] - cx, pz['r'][:, 1] - cy)
                        insh = (rad_ > Rr - dl) & (rad_ < Rr)
                        dtot = dtot + np.where(insh, Ns_ * pE_[jb] / dE / Vsh / (4.0 * np.pi), 0.0)
                    pz['w'] = rr[:, 0] / dtot
                    _dens = dtot
                    pz['b1'] = np.arange(len(pz['w'])) < nb1
                    info['s_hyb_fan'] = int(nfan)
                elif Ns > 0:
                    # expected state density (per unit volume, energy, steradian)
                    # of both batches at every state
                    Ns_, pE_, Vsh, Rr, dl, cx, cy = self._rim_dens
                    d1 = n_exp * Fs.ravel()[ci_] / cm_
                    jb = ci_ % Fs.shape[1]
                    rad_ = np.hypot(pz['r'][:, 0] - cx, pz['r'][:, 1] - cy)
                    insh = (rad_ > Rr - dl) & (rad_ < Rr)
                    d2 = np.where(insh, Ns_ * pE_[jb] / dE / Vsh / (4.0 * np.pi), 0.0)
                    pz['w'] = rr[:, 0] / (d1 + d2)
                    _dens = d1 + d2
                    pz['b1'] = np.arange(len(pz['w'])) < nb1
                q1p = getattr(self, 'hyb_p1', None)
                if q1p is not None:
                    # first-moment control of the add-back: the anisotropic
                    # emission lam 3 Omega.q1 / (4 pi V dE) of the control's
                    # current (q1 = K1 J per region and cell, region-integrated)
                    # is subtracted at every state and placed below as
                    # antithetic dipoles; exact for any q1
                    if f_sh is not None or q1p.shape[2] != len(pedges) - 1:
                        raise ValueError('hybrid p1: needs the plain cell proposal on the q1 grid')
                    jb_ = ci_ % (len(pedges) - 1)
                    q1z = q1p[:, reg, jb_].T                                  # [n, 3]
                    fz = lam * 3.0 * np.einsum('ij,ij->i', pz['u'], q1z) / (4.0 * np.pi * self.V[reg] * dE)
                    info['s_hyb_abs_pre_p1'] = float(np.abs(pz['w']).sum())
                    pz['w'] = pz['w'] - fz / _dens
                    self._hy_p1_edges = pedges
                if lvar is not None and want_var:
                    # importance-weighted line variance of each state's weight
                    imp_c = getattr(self, '_imp_cells', None)
                    imp_s = imp_c.ravel()[ci_] if imp_c is not None and imp_c.size == Fs.size else 1.0
                    self._line_stats_update(hy, reg, pz['E'], lvar * (imp_s / _dens) ** 2,
                                            lcount if lcount is not None else np.full(nstate, int(hy.get('M', 64))))
                    info['s_hyb_lines_mean'] = float(np.mean(lcount)) if lcount is not None else float(hy.get('M', 64))
                if t34_on:
                    # T3 + T4 of tag s are absorbed into the add-back's states
                    # after they are computed below: keep what that needs
                    self._hy_t34 = dict(ci=ci_, n_exp=n_exp, prop=Fs.ravel()[ci_])
                _hd = os.environ.get('RMC_HYB_DUMP')
                if _hd:
                    # diagnostic: the add-back's states, defect values and
                    # state densities (w = D / density), one file per generation
                    self._hyb_dump_n = getattr(self, '_hyb_dump_n', 0) + 1
                    _dn = np.where(pz['w'] != 0, rr[:, 0] / np.where(pz['w'] != 0, pz['w'], 1.0), np.nan)
                    np.savez(f'{_hd}_{self._hyb_dump_n:03d}.npz', r=pz['r'], u=pz['u'], E=pz['E'], reg=reg,
                             D=rr[:, 0], dens=_dn, b1=pz.get('b1', np.ones(len(pz['w']), bool)),
                             **({'D2': self._hyb_rr2[:, 0]} if os.environ.get('RMC_HYB_DUMP2') else {}))
                if hy.get('adapt'):
                    self._adapt_update('hyb', Fs.size, ci_, np.abs(rr[:, 0]) * cm_)
                info['s_hyb_ess'] = float(np.abs(pz['w']).sum() ** 2 / max((pz['w'] ** 2).sum(), 1e-300) / len(pz['w']))
                # the weight depends on the state within the cell, so the parent
                # law of the placed one-collision kernel (flat, isotropic, constant
                # weight) does not hold: not marked as placed
                pz['pk'] = np.zeros(len(pz['w']), np.int8)
                self._hy_parts = pz
                info['s_hyb_abs'] = float(np.abs(pz['w']).sum())
                info['s_hyb_net'] = float(pz['w'].sum())
                self.cost['hybrid'] = self.cost.get('hybrid', 0.0) + time.time() - t0
        if hy is not None and hy.get('t34') and getattr(self, '_hy_t34', None) is not None and self._hy_parts is not None:
            # (after this generation's add-back states are drawn)
            # absorb tag-s T3 + T4 into the add-back: each state gains
            # (T3 + T4)(cell) / (n_exp prop(cell)), exact because the proposal
            # covers every cell where T3 + T4 is not zero; no placed T3, T4 of tag s
            T34s = T3['s'] + t4sub(T4['s'])
            h = self._hy_t34
            add = T34s.ravel()[h['ci']] / (h['n_exp'] * h['prop'])
            if 'b1' in self._hy_parts:
                # T3 + T4 are estimated by the first batch's cell counts only
                add = np.where(self._hy_parts['b1'], add, 0.0)
            info['s_hyb_abs_pre_t34'] = float(np.abs(self._hy_parts['w']).sum())
            self._hy_parts['w'] = self._hy_parts['w'] + add
            _zr = os.environ.get('RMC_DIAG_ZERO_ADDBACK')
            if _zr:
                # diagnostic only (biased): drop the add-back's weight in an
                # outgoing-energy range to measure its share of the noise
                _lo, _hi = (float(v) for v in _zr.split(','))
                _E = self._hy_parts['E']
                self._hy_parts['w'] = np.where((_E >= _lo) & (_E < _hi), 0.0, self._hy_parts['w'])
            info['s_hyb_abs'] = float(np.abs(self._hy_parts['w']).sum())
            info['s_hyb_w2'] = float((self._hy_parts['w'] ** 2).sum())
            # diagnostic: net and absolute injected weight by (fuel/moderator, field group)
            _w = self._hy_parts['w']
            _fu = np.hypot(self._hy_parts['r'][:, 0], self._hy_parts['r'][:, 1]) < 0.4096
            _ge = np.array([0.0, 5.8e-2, 1.4e-1, 2.8e-1, 6.25e-1, 4.0, 5.53e3, 8.21e5, 2.1e7])
            _g = np.clip(np.searchsorted(_ge, self._hy_parts['E'], side='right') - 1, 0, 7)
            _c = _g + 8 * (~_fu)
            info['inj_net'] = np.bincount(_c, weights=_w, minlength=16).tolist()
            info['inj_abs'] = np.bincount(_c, weights=np.abs(_w), minlength=16).tolist()
            info['s_hyb_max'] = float(np.abs(self._hy_parts['w']).max()) if len(self._hy_parts['w']) else 0.0
            if len(self._hy_parts['w']):
                im_ = int(np.argmax(np.abs(self._hy_parts['w'])))
                info['s_hyb_max_E'] = float(self._hy_parts['E'][im_])
                info['s_hyb_max_rad'] = float(np.hypot(self._hy_parts['r'][im_, 0], self._hy_parts['r'][im_, 1]))
                info['s_hyb_max_b1'] = float(self._hy_parts['b1'][im_]) if 'b1' in self._hy_parts else 1.0
            info['s_T3_abs'], info['s_T4_abs'] = float(np.abs(T3['s']).sum()), float(np.abs(T4['s']).sum())
            terms['s'] = ()
            self._hy_t34 = None
        if hy is not None and getattr(self, 'hyb_p1', None) is not None and self._hy_parts is not None \
                and getattr(self, '_hy_p1_edges', None) is not None:
            # the add-back's first-moment control booked back: antithetic
            # dipoles at the cells of |q1|, weight lam 3 (u.q1_hat) W / n
            q1p = self.hyb_p1
            mag = np.sqrt((q1p ** 2).sum(0))
            nd = int(getattr(self, 'hyb_p1_n', 0) or max(1, len(self._hy_parts['w']) // 2))
            pd = self._place(mag, nd, self._hy_p1_edges, 0, rng)
            if pd is not None:
                nbin_ = len(self._hy_p1_edges) - 1
                regd = self.rmc.field_locate(pd['r'])
                jd = np.clip(np.searchsorted(self._hy_p1_edges, pd['E'], side='right') - 1, 0, nbin_ - 1)
                qh = q1p[:, regd, jd].T / np.maximum(mag[regd, jd], 1e-300)[:, None]
                wd = lam * 3.0 * pd['w'] * np.einsum('ij,ij->i', pd['u'], qh) * 0.5
                pd2 = {k_: np.concatenate([pd[k_], -pd[k_]]) if k_ == 'u' else np.concatenate([pd[k_], pd[k_]])
                       for k_ in pd}
                pd2['w'] = np.concatenate([wd, -wd])
                pd2['pk'] = np.zeros(len(pd2['w']), np.int8)
                if 'b1' in self._hy_parts:
                    pd2['b1'] = np.zeros(len(pd2['w']), bool)
                for k_ in self._hy_parts:
                    if k_ not in pd2:
                        raise ValueError(f'hybrid p1: add-back field {k_} not set for the dipoles')
                self._hy_parts = {k_: np.concatenate([self._hy_parts[k_], pd2[k_]]) for k_ in self._hy_parts}
                info['s_p1_abs'] = float(np.abs(pd2['w']).sum())
                info['s_hyb_abs'] = float(np.abs(self._hy_parts['w']).sum())
                info['s_hyb_net'] = float(self._hy_parts['w'].sum())
        # particles: the same weight per particle as the rays' points
        t0 = time.time()
        out = {}
        for ti, t in enumerate('sf'):
            if self.backward is not None:
                self._bw_parts['org'] = np.full(len(self._bw_parts['w']), 4, np.int8)
                self._bw_parts['age'] = np.zeros(len(self._bw_parts['w']), np.int16)
            if self._hy_parts is not None:
                self._hy_parts['org'] = np.full(len(self._hy_parts['w']), 5, np.int8)
                self._hy_parts['age'] = np.zeros(len(self._hy_parts['w']), np.int16)
            if self.backward is not None and t == 's' and not carve:
                out['s'] = {key: self._bw_parts[key] for key in self._bw_parts}
                continue
            sel = pts['tag'] == ti
            Wr = float(np.abs(pts['w'][sel]).sum())
            w0 = Wr / max(int(sel.sum()), 1) if self.ppw is None else 1.0 / self.ppw
            ns_ = int(sel.sum())
            lane_ok = (pts['kind'][sel] == 0) & (pts['chunk'][sel] >= 0) & (ti == 0)
            parts = [dict(r=pts['r'][sel], u=pts['u'][sel], E=pts['E'][sel], w=pts['w'][sel],
                          tag=np.full(ns_, ti, dtype=np.int32),
                          lc=np.where(lane_ok, pts['chunk'][sel], -1).astype(np.int64),
                          ln=np.where(lane_ok, pts['nuc'][sel], -1).astype(np.int32),
                          pk=np.zeros(ns_, np.int8), pElo=np.zeros(ns_), pEhi=np.zeros(ns_),
                          org=np.full(ns_, 1 if ti == 0 else 6, np.int8), age=np.zeros(ns_, np.int16))]
            if p2 is not None:
                s2 = p2['tag'] == ti
                n2 = int(s2.sum())
                parts.append(dict(r=p2['r'][s2], u=p2['u'][s2], E=p2['E'][s2], w=p2['w'][s2],
                                  tag=np.full(n2, ti, dtype=np.int32), lc=np.full(n2, -1, np.int64),
                                  ln=np.full(n2, -1, np.int32), pk=np.zeros(n2, np.int8),
                                  pElo=np.zeros(n2), pEhi=np.zeros(n2)))
                info[f'{t}_t2band_abs'] = float(np.abs(p2['w'][s2]).sum())
            for name, arr, edges in (terms[t] if not (carve and t == 's') else ()):
                Wt = float(np.abs(arr).sum())
                info[f'{t}_{name}_abs'], info[f'{t}_{name}_net'] = Wt, float(arr.sum())
                nn = int(round(Wt / w0)) if w0 > 0 else 0
                cap_ = getattr(self, 'place_cap', 0)
                if cap_ and nn > cap_:
                    nn = int(cap_)          # any count is exact; fewer, heavier particles
                cEc_, cN_ = getattr(self, 'comp_Ec', 0.0), int(getattr(self, 'comp_n', 0) or 0)
                if ti == 1 and name == 'T4' and getattr(self, 'f_iid', False):
                    p = self._place_iid(arr, max(nn, 1), edges, ti, rng)
                elif ti == 0 and cEc_ > 0 and cN_ > 0 and np.any(np.asarray(edges)[1:] <= cEc_):
                    # the part of the term below an analog completion region's
                    # E_c is placed with its own count (the region's distinct
                    # entries); the two parts are placed independently (exact)
                    inA_ = (np.asarray(edges)[1:] <= cEc_)[None, :]
                    arrA_, arrR_ = np.where(inA_, arr, 0.0), np.where(inA_, 0.0, arr)
                    WR_ = float(np.abs(arrR_).sum())
                    pA_ = self._place(arrA_, cN_, edges, ti, rng)
                    pR_ = self._place(arrR_, max(int(round(nn * WR_ / max(Wt, 1e-300))), 1), edges, ti, rng)
                    pp_ = [q_ for q_ in (pR_, pA_) if q_ is not None]
                    p = {key: np.concatenate([q_[key] for q_ in pp_]) for key in pp_[0]} if pp_ else None
                    info[f'{t}_{name}_nA'] = 0 if pA_ is None else int(len(pA_['w']))
                else:
                    p = self._place(arr, max(nn, 1), edges, ti, rng)
                if p is not None:
                    code = {'T3': 2, 'T4': 3, 'T34': 2}[name] + (5 if ti == 1 else 0)
                    p['org'] = np.full(len(p['w']), code, np.int8)
                    p['age'] = np.zeros(len(p['w']), np.int16)
                    parts.append(p)
                    info[f'{t}_{name}_n'] = int(len(p['w']))
            if t == 's' and self._hy_parts is not None:
                parts.append({key: self._hy_parts[key] for key in parts[0]})
            if t == 's' and carve:
                parts.append({key: self._bw_parts[key] for key in parts[0]})
            out[t] = {key: np.concatenate([pp[key] for pp in parts]) for key in parts[0]}
            info[f'{t}_rays_abs'] = Wr
        self.cost['place'] += time.time() - t0
        nb1_ = int(getattr(self, 'p1_births', 0) or 0)
        if nb1_ > 0 and 'f' in out and len(out['f']['w']):
            # the fission tag's share of the field's first-moment part: the
            # fission births of its first flight (the add-back carries its
            # scattering, the first-flight constants its X, L and pins)
            t1_ = time.time()
            bb_ = rmc.p1_fission_births(nb1_, seed=int(seed) * 13 + 977, k=k)
            m_ = len(bb_['w'])
            if m_:
                tm_ = out['f']
                pt_ = {}
                for key_, v_ in tm_.items():
                    if key_ in ('r', 'u', 'E'):
                        pt_[key_] = np.asarray(bb_[key_], v_.dtype)
                    elif key_ == 'w':
                        pt_[key_] = a[0] * bb_['w']
                    elif key_ == 'tag':
                        pt_[key_] = np.ones(m_, v_.dtype)
                    elif key_ in ('lc', 'ln'):
                        pt_[key_] = np.full(m_, -1, v_.dtype)
                    elif key_ == 'org':
                        pt_[key_] = np.full(m_, 9, v_.dtype)
                    else:
                        pt_[key_] = np.zeros((m_,) + v_.shape[1:], v_.dtype)
                out['f'] = {key_: np.concatenate([tm_[key_], pt_[key_]]) for key_ in tm_}
                info['f_p1_abs'] = float(np.abs(pt_['w']).sum())
                info['f_p1_net'] = float(pt_['w'].sum())
                info['f_p1_n'] = int(m_)
            self.cost['p1_births'] = self.cost.get('p1_births', 0.0) + time.time() - t1_
        if os.environ.get('RMC_INJ_DIAG'):
            # signed net and sum of squares of the injection by origin, energy
            # band (<1 eV, 1 eV-1 keV, 1-100 keV, >100 keV) and fuel/moderator
            comp = {}
            for t_, d_ in out.items():
                fu_ = np.hypot(d_['r'][:, 0], d_['r'][:, 1]) < 0.4096
                bd_ = np.digitize(d_['E'], [1.0, 1e3, 1e5])
                for o_ in np.unique(d_['org']):
                    so_ = d_['org'] == o_
                    for b_ in range(4):
                        for m_ in (0, 1):
                            sel_ = so_ & (bd_ == b_) & (fu_ == (m_ == 0))
                            if sel_.any():
                                ww_ = d_['w'][sel_]
                                comp['%s%d:%d:%s' % (t_, o_, b_, 'fm'[m_])] = (float(ww_.sum()), float((ww_ ** 2).sum()))
            info['inj_comp'] = comp
        info['cost'] = dict(self.cost)
        self._last_pts = pts
        self.info = info
        return out
