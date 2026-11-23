"""Tandem iteration: the low-order field is advanced by one sweep of itself
every generation, and the bank receives only the paired difference.

In generation n, with current field F = a_n Q^F_n (the loaded field times the
driver's amplitudes):

- u: the low-order emission of F from one sweep (band sweep for a band field,
  random ray for a multigroup field). It becomes the next field, unnormalized;
  the driver's common normalization then scales field and bank together.
- c - m: the forward points of F, CE minus the low-order partner on the same
  rays (band field: parts 8 and 7; multigroup field: part 0, with part 2's
  unpaired multigroup remainder in m).
- CE emission without a partner (non-elastic, part 1) is booked: the bank also
  receives minus the sweep's own non-elastic emission (band field), so that
  the total's non-elastic part is the CE one whatever the sweep's.

The total is u + (c - m) (+ the bank's children). Since E[u | F] = E[m | F],
the mismatch m - u is not banked (the unbooked tandem of the advisor report,
Section 4.7): no frozen bracket, and no constant of the field is reused across
generations. The field's net loss for the balance eigenvalue is estimated
afresh each generation (forward rays) for the same reason.
"""
import math
import shutil
from pathlib import Path

import h5py
import numpy as np


def _cell_particles(rmc, rep, c, tag, n, rng):
    """About n signed particles for an emission given by (region, fine bin)
    cells c [R, nF] (region-integrated): cells by |c| with stochastic
    rounding, each particle uniform in its region and fine bin, isotropic."""
    a = np.abs(c).ravel()
    W = a.sum()
    if not W > 0.0:
        return None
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
        ok = rmc.field_locate(cand) == reg[todo]
        r[todo[ok]] = cand[ok]
        todo = todo[~ok]
    E = rep.fine[j] + rng.random(m) * (rep.fine[j + 1] - rep.fine[j])
    mu = 2 * rng.random(m) - 1
    ph = 2 * np.pi * rng.random(m)
    st = np.sqrt(np.maximum(0.0, 1 - mu**2))
    u = np.column_stack([st * np.cos(ph), st * np.sin(ph), mu])
    return dict(r=r, u=u, E=E, w=w, tag=np.full(m, tag, dtype=np.int32))


def refresh_representation(rmc, rep):
    """Drop the netting representation's caches of the loaded field."""
    rep.Q = {t: np.array([rmc.field_emission(r, t) for r in range(rep.R)]) for t in 'sf'}
    rep._hmass, rep._cdf = {}, {}
    for attr in ('_rw', '_ftables'):
        if hasattr(rep, attr):
            setattr(rep, attr, None if attr == '_ftables' else {})


class BandTandem:
    """Band field advanced by a band sweep each generation."""

    def __init__(self, rmc, files, mg_files, b, m, workdir, rays_s=10, rays_f=3):
        import band_field as bfm
        self.rmc, self.bfm = rmc, bfm
        self.files = dict(files)          # the band field (initial field)
        self.mg_files = dict(mg_files)    # template of write_field (base lift rows, volumes)
        self.ctx = bfm.setup(rmc, files, b, m)
        self.tables = bfm.load_tables(rmc, mg_files, self.ctx, b, m,
                                      cache=Path(files['field']).parent / 'tables.pkl')
        self.off = bfm.offsets(self.tables)
        with h5py.File(files['volumes']) as f:
            self.V = f['V_A'][()]
        self.workdir = Path(workdir)
        self.rays_s, self.rays_f = rays_s, rays_f
        self.gen = 0
        self._band_maps()
        self.pending = None
        self.cost = dict(sweep=0.0, swap=0.0)

    def _band_maps(self):
        """Per group: the fine bin of every union-grid point and its band, so
        that the partner's source band coefficients follow from a lift row
        (piecewise constant on the fine grid) by one matrix product."""
        fine = self.tables.fine
        self.T, self.sqm = {}, {}
        mi0 = next(iter(self.ctx['mats']))
        for g, edges in self.ctx['grids'].items():
            Em = np.sqrt(edges[:-1] * edges[1:])
            w = np.diff(np.log(edges))
            info = self.ctx['info'][(mi0, g)]
            band, mass = info['band'], info['mass']
            j = np.clip(np.searchsorted(fine, Em, side='right') - 1, 0, fine.size - 2)
            j0, j1 = j.min(), j.max() + 1
            T = np.zeros((j1 - j0, mass.size))
            np.add.at(T, (j - j0, band), w * Em)
            self.T[g] = (j0, j1, T)
            self.sqm[g] = np.sqrt(mass)

    def sweep(self, a, k, seed):
        """u of a F: band sweeps of the loaded field's tag-s and tag-f sources.
        Returns the booked non-elastic cells (minus the sweep's non-elastic
        emission, region-integrated)."""
        import time
        t0 = time.time()
        rmc, T = self.rmc, self.tables
        Phi = None
        for tag, rays, amp in ((1, self.rays_s, a[0]), (2, self.rays_f, a[1])):
            P, off = rmc.band_sweep(rays, dead=40.0, active=200.0, seed=seed + 31 * tag, tags=tag)
            Phi = amp * P if Phi is None else Phi + amp * P
        c = T.collide(Phi, self.off, self.ctx['region_mat'])
        self.pending = dict(Phi=Phi, s=(c['el'] + c['ne']) / self.V[:, None],
                            f=c['fp'] / self.V[:, None], k=k)
        self.cost['sweep'] += time.time() - t0
        return {0: -c['ne']}

    def swap(self):
        """Load u as the field (no normalization of its own), and give the
        partner its source band coefficients."""
        import time
        t0 = time.time()
        p = self.pending
        out = self.workdir / f'gen{self.gen % 2}'
        self.gen += 1
        new = self.bfm.write_field(self.mg_files, out, p['s'], p['f'], p['k'], p['Phi'], self.off,
                                   self.tables, self.ctx['region_mat'], self.V)
        with h5py.File(new['volumes'], 'r+') as vf:
            vf.attrs['scale'] = 1.0
        self.rmc.field_load(new['field'], new['lifts'], new['volumes'])
        self._set_sources(new)
        self.cost['swap'] += time.time() - t0
        return new

    def _set_sources(self, new):
        rmc = self.rmc
        with h5py.File(new['lifts']) as lf:
            rows = lf['region_rows'][()]
            H = {key: lf[key][()].reshape(-1, self.tables.nF) for key in ('h_s', 'h_f')}
        rm = self.ctx['region_mat']
        regs = np.flatnonzero(rm >= 0)
        C = {}
        for t, key in enumerate(('h_s', 'h_f')):
            Hr = H[key][rows[regs]]
            for g, (j0, j1, Tg) in self.T.items():
                C[(t, g)] = (Hr[:, j0:j1] @ Tg) / self.sqm[g]
        for slot in (0, 1):
            rmc.resolve_select(slot)
            for (t, g), M in C.items():
                for i, r in enumerate(regs):
                    if M[i].sum() > 0:
                        rmc.resolve_set_source(int(r), t, g, M[i])
        rmc.resolve_select(0)


class MGTandem:
    """Multigroup field advanced by a random ray sweep each generation (one
    batch of the sweep session's rays). Lifts are per material and fixed."""

    def __init__(self, rmc, files, workdir):
        import field as fld
        self.rmc = rmc
        self.files = dict(files)
        self.F = fld.FieldFile.load(files['field'])
        with h5py.File(files['field']) as f:
            self.mat = f['regions/material_id'][()]
        with h5py.File(files['volumes']) as f:
            self.scale = float(f.attrs.get('scale', 1.0))
        self.row = {int(m): i for i, m in enumerate(self.F.mat_ids)}
        self.workdir = Path(workdir)
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.gen, self.batch = 0, 4
        self.pending = None
        self.cost = dict(sweep=0.0, swap=0.0)

    def sweep(self, a, k, seed):
        import time
        t0 = time.time()
        rmc = self.rmc
        rmc.sweep_field(batch=self.batch)
        self.batch += 1
        R, G = rmc.field_n_regions(), len(rmc.field_groups()) - 1
        phi = np.zeros((R, G))
        for r in range(R):
            seg = rmc.sweep_field_region(r)
            L = seg['length'].sum()
            if L > 0:
                phi[r] = 4 * math.pi * (seg['length'][:, None] *
                                        (a[0] * seg['psi_s'] + a[1] * seg['psi_f'])).sum(axis=0) / L
        Qs, Qf = np.zeros((R, G)), np.zeros((R, G))
        for r in range(R):
            m = int(self.mat[r])
            if m not in self.row:
                continue
            i = self.row[m]
            Qs[r] = self.F.sigma_s[i].T @ phi[r]
            Qf[r] = self.F.chi[i] * (self.F.nu_sigma_f[i] @ phi[r]) / k
        self.pending = dict(Qs=Qs, Qf=Qf, phi=phi)
        self.cost['sweep'] += time.time() - t0
        return None

    def swap(self):
        import time
        t0 = time.time()
        p = self.pending
        out = self.workdir / f'gen{self.gen % 2}'
        out.mkdir(parents=True, exist_ok=True)
        self.gen += 1
        field = out / 'rmc_field.h5'
        shutil.copy(self.files['field'], field)
        with h5py.File(field, 'r+') as ff:
            for key, arr in (('Q_s', p['Qs']), ('Q_f', p['Qf']), ('phi', p['phi'])):
                ds = ff['regions'][key]
                ds[...] = (arr / self.scale).reshape(ds.shape)
        self.rmc.field_load(field, self.files['lifts'], self.files['volumes'])
        self.cost['swap'] += time.time() - t0
        return dict(self.files, field=field)


class MGFrozen(MGTandem):
    """The frozen multigroup counterpart of MGTandem, for comparison: the field
    stays; the bracket u - b Q^F (the multigroup emission of the field's
    first-flight flux less the field) is precomputed from n_sweeps random ray
    sweeps of the initial field and added as particles at the field's own
    resolution (region x fine lift bin) every generation."""

    def __init__(self, rmc, files, workdir, n_sweeps, rep):
        import time
        super().__init__(rmc, files, workdir)
        t0 = time.time()
        R, G = rmc.field_n_regions(), len(rmc.field_groups()) - 1
        acc = np.zeros((2, R, G))
        for i in range(n_sweeps):
            rmc.sweep_field(batch=self.batch)
            self.batch += 1
            for r in range(R):
                seg = rmc.sweep_field_region(r)
                L = seg['length'].sum()
                if L > 0:
                    for it, key in enumerate(('psi_s', 'psi_f')):
                        acc[it, r] += 4 * math.pi * (seg['length'][:, None] * seg[key]).sum(axis=0) / L
        self.phibar = acc / n_sweeps
        self.precompute_time = time.time() - t0
        self.Q0 = {t: np.array([rmc.field_emission(r, t) for r in range(R)]) for t in 'sf'}
        with h5py.File(files['volumes']) as f:
            self.V = f['V_A'][()]
        # lift masses per fine bin by region and tag, and the fine bin's group
        mid = 0.5 * (rep.fine[:-1] + rep.fine[1:])
        dE = np.diff(rep.fine)
        self.gof = np.clip(np.searchsorted(rmc.field_groups(), mid, side='right') - 1, 0, G - 1)
        self.H = {t: np.array([rmc.field_shape(np.full(mid.size, r), mid, t) * dE for r in range(R)])
                  for t in 'sf'}

    def sweep(self, a, k, seed):
        R, G = self.Q0['s'].shape
        phi = a[0] * self.phibar[0] + a[1] * self.phibar[1]
        Qs, Qf = np.zeros((R, G)), np.zeros((R, G))
        for r in range(R):
            m = int(self.mat[r])
            if m not in self.row:
                continue
            i = self.row[m]
            Qs[r] = self.F.sigma_s[i].T @ phi[r]
            Qf[r] = self.F.chi[i] * (self.F.nu_sigma_f[i] @ phi[r]) / k
        b = self.b
        cells = {}
        for it, (t, Qn) in enumerate((('s', Qs), ('f', Qf))):
            D = Qn - b[it] * self.Q0[t]
            cells[it] = self.V[:, None] * D[:, self.gof] * self.H[t]
        return cells

    def swap(self):
        return None
