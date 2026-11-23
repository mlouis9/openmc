"""Pooled exact cancellation of one generation's elastic emissions.

Two kinds of particle enter the next bank as elastic emission states
(site, energy, direction):

* the elastic forward points of the residual (part 8), each drawn from a
  ray whose source record (site x0, region, tag, group, factor) is known;
  its density given the record integrates out the ray direction
  (rmc.point_ray_sums: target T, proposal Q);
* the elastic grandchildren of the bank, each produced by a bank particle of
  the previous generation (its grandparent, a directional record) through
  two elastic collisions; its density integrates out the intermediate
  collision (rmc.two_collision_sums_g), jointly with the two collision
  nuclides (n1, n2).

Both kinds are reweighted by one deterministic mixture over a partition of
the union of the records, fixed from the records alone. Candidates live in
the extended space (state, n1, n2): a point is given labels drawn from a
fixed pmf p(n | material at its site), which makes its density
Q(z) p(n1) p(n2). With

    F(z) = sum_bank w_j g_j(z, n1, n2) + p(n1, n2 | z) sum_rays f_j T_j(z)
    A(z) = sum_bank |w_j| g_j(z, n1, n2) + c p(n1, n2 | z) sum_rays Q_j(z)

a grandchild gets |w| F/A and a point c F/A (c > 0 fixed in advance). The
estimator is unbiased for any partition and any pmf; both only set how much
cancels.
"""
import time
import numpy as np

SIGMA_POT = {'C': 4.7, 'O': 3.8, 'U': 10.0, 'H': 20.0}


def label_pmf(region_mat, mats):
    """Per material index (region_mat's indexing): nuclide indices and the
    pmf p(n) proportional to atom density times a potential cross section."""
    import openmc.lib
    pmf = {}
    for i, mid in mats.items():
        m = openmc.lib.materials[mid]
        names, dens = m.nuclides, np.array(m.densities)
        idx = np.array([openmc.lib.nuclides[n]._index for n in names], dtype=np.int32)
        sig = np.array([SIGMA_POT.get(''.join(ch for ch in n if ch.isalpha()).rstrip('_m'), 5.0)
                        for n in names])
        s = dens * sig
        pmf[i] = (idx, s / s.sum())
    return pmf


def _csr(groups, which):
    lists = [groups[q] for q in which]
    lens = np.fromiter((len(x) for x in lists), dtype=np.int64, count=len(lists))
    off = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
    mem = np.concatenate(lists).astype(np.int64) if lens.sum() else np.zeros(0, np.int64)
    return off, mem


class PooledCancellation:
    def __init__(self, rmc, rep, region_mat, mats, group, s_max, d_max, pck_dmax, per_decade=10):
        self.rmc, self.rep = rmc, rep
        self.region_mat = np.asarray(region_mat)
        self.pmf = label_pmf(region_mat, mats)
        self.G, self.s_max, self.d_max, self.pck_dmax = group, s_max, d_max, pck_dmax
        self.per_decade = per_decade
        edges = np.array(rmc.field_groups(), dtype=float)
        edges[0] = 1e-5
        self.edges = edges
        self.points = None
        self.bank = None

    # inputs of this generation -------------------------------------------
    def set_points(self, pts, w, src):
        """The part-8 points (all of them, in the order they enter the
        candidate) with their raw weights and their rays' records."""
        self.points = dict(r=pts['r'], u=pts['u'], E=pts['E'], w=w,
                           rec=dict(src, g=pts['g_in']), dist=src['dist'])

    def set_bank(self, idx, y, E, u, n1, n2, gp, rec):
        """The eligible grandchildren (indices into the children array),
        their states, collision nuclides, grandparent indices into rec (the
        previous bank: r, u, E, w)."""
        self.bank = dict(idx=idx, y=y, E=E, u=u, n1=n1.astype(np.int32), n2=n2.astype(np.int32),
                         gp=gp.astype(np.int64), rec=rec)

    # labels -----------------------------------------------------------------
    def _lab_prob(self, mat, n1, n2):
        out = np.zeros(len(mat))
        for mi in np.unique(mat):
            if mi < 0:
                continue
            idx, p = self.pmf[mi]
            sel = np.flatnonzero(mat == mi)
            lut = dict(zip(idx.tolist(), p.tolist()))
            p1 = np.array([lut.get(int(a), 0.0) for a in n1[sel]])
            p2 = np.array([lut.get(int(b), 0.0) for b in n2[sel]])
            out[sel] = p1 * p2
        return out

    def _draw(self, mat, rng):
        n1 = np.full(len(mat), -1, np.int32)
        n2 = n1.copy()
        for mi in np.unique(mat):
            if mi < 0:
                continue
            idx, p = self.pmf[mi]
            sel = np.flatnonzero(mat == mi)
            n1[sel] = idx[rng.choice(len(p), size=sel.size, p=p)]
            n2[sel] = idx[rng.choice(len(p), size=sel.size, p=p)]
        return n1, n2

    def _mat(self, x):
        reg = self.rmc.field_locate(x)
        return reg, np.where(reg >= 0, self.region_mat[np.maximum(reg, 0)], -1)

    # the reweighting ---------------------------------------------------------
    def apply(self, w_points, w_children, seed):
        """New weights of the part-8 points (w_points, all of them) and of
        the children (w_children), in place; returns diagnostics."""
        rmc, rep = self.rmc, self.rep
        P, B = self.points, self.bank
        info = dict(pool_group=self.G)
        if P is None:
            return info
        rng = np.random.default_rng(seed)
        m = len(P['E'])
        has_bank = B is not None and len(B['idx']) > 0
        nb = len(B['rec']['w']) if has_bank else 0
        # one partition of the records: zone, energy (per_decade bins per
        # decade), position; rays carry their source group's mid energy
        rec_r = P['rec']
        Er = np.sqrt(self.edges[rec_r['g']] * self.edges[rec_r['g'] + 1])
        zr = rep.zone[np.maximum(rec_r['r0'], 0)]
        if has_bank:
            R = B['rec']
            zb = rep.zone[np.maximum(rmc.field_locate(R['r']), 0)]
            E_all = np.concatenate([R['E'], Er])
            z_all = np.concatenate([zb, zr])
            X = np.concatenate([R['r'], rec_r['x0']])
        else:
            E_all, z_all, X = Er, zr, rec_r['x0']
        n_all = len(E_all)
        ek = np.floor(np.log10(np.maximum(E_all, 1e-6)) * self.per_decade)
        order = np.lexsort((rng.random(n_all), np.round(X[:, 1], 2), np.round(X[:, 0], 2), ek, z_all))
        G = self.G
        gid = np.empty(n_all, np.int64)
        gid[order] = np.arange(n_all) // G
        n_g = (n_all + G - 1) // G
        grp = [order[q * G:(q + 1) * G] for q in range(n_g)]
        bmem = [g[g < nb] for g in grp]
        rmem = [g[g >= nb] - nb for g in grp]
        t0 = time.perf_counter()
        # points
        cp = np.flatnonzero(P['dist'] < self.pck_dmax)
        wp0 = P['w'][cp]
        c = float(np.mean(np.abs(wp0))) if cp.size else 1.0
        regp, matp = self._mat(P['r'][cp])
        n1p, n2p = self._draw(matp, rng)
        plp = self._lab_prob(matp, n1p, n2p)
        gq = gid[nb + cp]
        off, mem = _csr(rmem, gq)
        nr_p, dr_p = rmc.point_ray_sums(P['r'][cp], P['E'][cp], P['u'][cp], off, mem, rec_r, self.pck_dmax)
        t_pr = time.perf_counter() - t0
        nb_p, db_p = np.zeros(cp.size), np.zeros(cp.size)
        if has_bank:
            ok = n1p >= 0
            sub = np.flatnonzero(ok)
            off, mem = _csr(bmem, gq[sub])
            if mem.size:
                a_, b_ = rmc.two_collision_sums_g(P['r'][cp][sub], P['E'][cp][sub], P['u'][cp][sub],
                                                  n1p[sub], n2p[sub], regp[sub], off, mem, B['rec'],
                                                  self.s_max, self.d_max, 1e-5)
                nb_p[sub], db_p[sub] = a_, b_
        Fp = nb_p + plp * nr_p
        Ap = db_p + c * plp * dr_p
        okp = Ap > 0
        new_p = wp0.copy()
        new_p[okp] = c * Fp[okp] / Ap[okp]
        # grandchildren
        if has_bank:
            cb = B['idx']
            wb0 = w_children[cb]
            regb, matb = self._mat(B['y'])
            gb = gid[B['gp']]
            off, mem = _csr(bmem, gb)
            nb_b, db_b = rmc.two_collision_sums_g(B['y'], B['E'], B['u'], B['n1'], B['n2'], regb, off, mem,
                                                  B['rec'], self.s_max, self.d_max, 1e-5)
            off, mem = _csr(rmem, gb)
            plb = self._lab_prob(matb, B['n1'], B['n2'])
            nr_b, dr_b = np.zeros(cb.size), np.zeros(cb.size)
            if mem.size:
                nr_b, dr_b = rmc.point_ray_sums(B['y'], B['E'], B['u'], off, mem, rec_r, self.pck_dmax)
            Fb = nb_b + plb * nr_b
            Ab = db_b + c * plb * dr_b
            okb = Ab > 0
            new_b = wb0.copy()
            new_b[okb] = np.abs(wb0[okb]) * Fb[okb] / Ab[okb]
            info.update(bank_cand=int(cb.size), W_bank_before=float(np.abs(wb0).sum()),
                        W_bank_after=float(np.abs(new_b).sum()),
                        bank_own_after=float(np.abs(np.where(db_b > 0, np.abs(wb0) * nb_b /
                                                             np.where(db_b > 0, db_b, 1), wb0)).sum()),
                        bank_with_rays=float(np.mean(plb * dr_b > 0)) if cb.size else 0.0)
            w_children[cb] = new_b
        info.update(points=m, point_cand=int(cp.size), W_points=float(np.abs(P['w']).sum()),
                    W_pts_before=float(np.abs(wp0).sum()), W_pts_after=float(np.abs(new_p).sum()),
                    time=time.perf_counter() - t0, time_point_rays=t_pr)
        w_points[cp] = new_p
        self.points, self.bank = None, None
        return info
