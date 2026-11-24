"""Within-cell shape of the common-state proposal (backward estimator and
hybrid add-back): a lagged, defensive proposal over (depth below the pin
surface) x (cosine of the outgoing direction to the outward surface normal),
one table per (material, energy decade), normalized in every cell by the
exact volume fractions of its depth shells.

The outgoing states of a cell (region r, energy sub-bin j) are placed by
_place uniformly in the region and isotropically. Here they are redrawn from
the density

    q(x, Omega) = a[b(x), c(x, Omega)] / (4 pi Z_r),
    Z_r = sum_{b, c} a[b, c] (V_{r b} / V_r) (dmu_c / 2),

where b is the depth bin of x, c the cosine bin of Omega . n(x), V_{r b} the
volume of depth shell b in region r and a > 0 the table of the cell's
(material, decade). Relative to the uniform, isotropic law the density is
f(x, Omega) = a[b, c] / Z_r, which averages to 1 over the cell, so dividing a
state's weight by f keeps the estimator exact for any a, and the table can
be learned from earlier generations. The shell volumes are computed exactly
(adaptive quadrature of the chord through a rectangle) for the axially
invariant pin of radius R_pin centered at the origin, which is the only
precompute; a full core would tabulate them per pin type in pin-local
coordinates.

The optimal a is proportional to sqrt(E[g^2 | b, c]) with g the state's
weight under the uniform law; the table is a defensive mixture
(1 - beta) + beta * rms_bc / mean(rms) of a lagged estimate of that RMS.
"""
import numpy as np
from scipy.integrate import quad


def _disk_rect_area(rho, x0, x1, y0, y1):
    """Area of the disk of radius rho at the origin inside [x0,x1] x [y0,y1]."""
    if rho <= 0.0:
        return 0.0
    a, b = max(x0, -rho), min(x1, rho)
    if a >= b:
        return 0.0

    def chord(x):
        s = np.sqrt(max(rho * rho - x * x, 0.0))
        return max(0.0, min(y1, s) - max(y0, -s))
    pts = [p for p in (-np.sqrt(max(rho ** 2 - y0 ** 2, 0)), np.sqrt(max(rho ** 2 - y0 ** 2, 0)),
                       -np.sqrt(max(rho ** 2 - y1 ** 2, 0)), np.sqrt(max(rho ** 2 - y1 ** 2, 0)), 0.0)
           if a < p < b]
    v, _ = quad(chord, a, b, points=pts or None, epsabs=1e-14, epsrel=1e-12, limit=200)
    return v


class StateShape:
    def __init__(self, rmc, region_mat, lo, hi, sub_edges, R_pin=0.4096,
                 depth=(0.0, 0.005, 0.015, 0.04, 0.1, 0.25, 1.0), n_mu=4, beta=0.5,
                 fuel_mat=0, n_min=20):
        import time
        t0 = time.time()
        self.rmc = rmc
        self.region_mat = np.asarray(region_mat)
        self.lo, self.hi = np.asarray(lo), np.asarray(hi)
        self.R = float(R_pin)
        self.depth = np.asarray(depth, float)
        self.nb = len(self.depth) - 1
        self.mu = np.linspace(-1.0, 1.0, n_mu + 1)
        self.nc = n_mu
        self.beta = float(beta)
        self.fuel_mat = fuel_mat
        self.n_min = n_min
        self._sub = np.asarray(sub_edges, float)
        self.dec = np.floor(np.log10(np.maximum(sub_edges[:-1], 1e-5))).astype(int)
        self.dec -= self.dec.min()
        self.nd = self.dec.max() + 1
        nm = int(self.region_mat.max()) + 1
        R_ = len(self.region_mat)
        # exact shell volume fractions per region
        self.frac = np.zeros((R_, self.nb))
        for r in range(R_):
            x0, y0 = self.lo[r, 0], self.lo[r, 1]
            x1, y1 = self.hi[r, 0], self.hi[r, 1]
            fuel = self.region_mat[r] == fuel_mat
            areas = []
            for bb in range(self.nb):
                if fuel:
                    r_out, r_in = self.R - self.depth[bb], max(self.R - self.depth[bb + 1], 0.0)
                else:
                    r_in, r_out = self.R + self.depth[bb], self.R + self.depth[bb + 1]
                areas.append(_disk_rect_area(r_out, x0, x1, y0, y1) - _disk_rect_area(r_in, x0, x1, y0, y1))
            if not fuel:
                # the last shell takes everything beyond the table
                rest = (x1 - x0) * (y1 - y0) - _disk_rect_area(self.R + self.depth[-1], x0, x1, y0, y1)
                areas[-1] += max(rest, 0.0)
            areas = np.maximum(np.array(areas), 0.0)
            self.frac[r] = areas / max(areas.sum(), 1e-300)
        # angular sector of each region's box (full circle if it holds the axis)
        self.th_lo = np.zeros(R_)
        self.th_hi = np.full(R_, 2 * np.pi)
        for r in range(R_):
            x0, y0, x1, y1 = self.lo[r, 0], self.lo[r, 1], self.hi[r, 0], self.hi[r, 1]
            if x0 <= 0.0 <= x1 and y0 <= 0.0 <= y1:
                continue
            ang = np.arctan2([y0, y0, y1, y1], [x0, x1, x0, x1])
            if x1 < 0.0 and y0 < 0.0 < y1:
                ang = np.mod(ang, 2 * np.pi)
            self.th_lo[r], self.th_hi[r] = ang.min(), ang.max()
        self.s2 = np.zeros((nm, self.nd, self.nb, self.nc))
        self.cnt = np.zeros((nm, self.nd, self.nb, self.nc))
        self.precompute_time = time.time() - t0

    def table(self):
        """Current a[m, decade, b, c]: defensive mixture of 1 and the lagged RMS."""
        rms = np.sqrt(self.s2 / np.maximum(self.cnt, 1))
        a = np.ones_like(rms)
        for m in range(rms.shape[0]):
            for d in range(rms.shape[1]):
                seen = self.cnt[m, d] >= self.n_min
                if seen.sum() < 2:
                    continue
                mean = rms[m, d][seen].mean()
                if not mean > 0:
                    continue
                part = np.where(seen, rms[m, d] / mean, 1.0)
                a[m, d] = (1.0 - self.beta) + self.beta * part
        return a

    def _depth_bin(self, rho, fuel):
        d = np.where(fuel, self.R - rho, rho - self.R)
        return np.clip(np.searchsorted(self.depth, d, side='right') - 1, 0, self.nb - 1)

    def redraw(self, pz, rng):
        """Redraw positions and directions of placed states pz (from _place)
        from the shape; returns f (density relative to uniform-isotropic) and
        the (m, decade, b, c) cells of the draws."""
        reg = self.rmc.field_locate(pz['r'])
        n = len(reg)
        jE = np.clip(np.searchsorted(self._sub, pz['E'], side='right') - 1, 0, len(self.dec) - 1)
        m = self.region_mat[reg]
        d = self.dec[jE]
        a = self.table()
        A = a[m, d]                                            # (n, nb, nc)
        dmu = np.diff(self.mu) / 2.0
        mass = A * self.frac[reg][:, :, None] * dmu[None, None, :]
        Z = mass.reshape(n, -1).sum(1)
        cdf = np.cumsum(mass.reshape(n, -1), axis=1) / Z[:, None]
        k = (cdf < rng.random(n)[:, None]).sum(1)
        k = np.minimum(k, self.nb * self.nc - 1)
        b, c = k // self.nc, k % self.nc
        fuel = m == self.fuel_mat
        # position uniform in region r and shell b: polar rejection over the
        # shell's radii and the bounding box's angular sector
        r = np.empty((n, 3))
        todo = np.arange(n)
        z_lo, z_hi = self.lo[reg, 2], self.hi[reg, 2]
        tries = 0
        while todo.size:
            tries += 1
            rr_ = reg[todo]
            bb = b[todo]
            fu = fuel[todo]
            r_lo = np.where(fu, np.maximum(self.R - self.depth[bb + 1], 0.0), self.R + self.depth[bb])
            r_hi = np.where(fu, self.R - self.depth[bb], self.R + self.depth[bb + 1])
            last = (~fu) & (bb == self.nb - 1)
            # outermost moderator shell: everything beyond, up to the box corner
            cx = np.maximum(np.abs(self.lo[rr_, 0]), np.abs(self.hi[rr_, 0]))
            cy = np.maximum(np.abs(self.lo[rr_, 1]), np.abs(self.hi[rr_, 1]))
            r_hi = np.where(last, np.maximum(np.hypot(cx, cy), r_lo), r_hi)
            # inner radius bound by the box too (nearest point of the box)
            nx = np.clip(0.0, self.lo[rr_, 0], self.hi[rr_, 0])
            ny = np.clip(0.0, self.lo[rr_, 1], self.hi[rr_, 1])
            r_lo2 = np.maximum(r_lo, np.hypot(nx, ny))
            r_hi2 = np.minimum(r_hi, np.hypot(cx, cy))
            r_lo2 = np.minimum(r_lo2, r_hi2)
            u = rng.random(todo.size)
            rho = np.sqrt(r_lo2 ** 2 + u * (r_hi2 ** 2 - r_lo2 ** 2))
            th = self.th_lo[rr_] + (self.th_hi[rr_] - self.th_lo[rr_]) * rng.random(todo.size)
            cand = np.column_stack([rho * np.cos(th), rho * np.sin(th),
                                    z_lo[todo] + (z_hi[todo] - z_lo[todo]) * rng.random(todo.size)])
            ok = (self.rmc.field_locate(cand) == rr_) & (rho >= r_lo) & (rho <= r_hi)
            r[todo[ok]] = cand[ok]
            todo = todo[~ok]
            if tries > 2000:
                raise RuntimeError('state_shape: rejection did not converge')
        rho = np.hypot(r[:, 0], r[:, 1])
        nrm = np.column_stack([r[:, 0] / np.maximum(rho, 1e-300), r[:, 1] / np.maximum(rho, 1e-300), np.zeros(n)])
        mu = self.mu[c] + (self.mu[c + 1] - self.mu[c]) * rng.random(n)
        ph = 2 * np.pi * rng.random(n)
        st = np.sqrt(np.maximum(0.0, 1 - mu ** 2))
        e1 = np.array([0.0, 0.0, 1.0])
        e2 = np.column_stack([-nrm[:, 1], nrm[:, 0], np.zeros(n)])
        u_ = mu[:, None] * nrm + st[:, None] * (np.cos(ph)[:, None] * e1[None, :] + np.sin(ph)[:, None] * e2)
        f = A[np.arange(n), b, c] / Z
        pz = dict(pz)
        pz['r'], pz['u'] = r, u_
        return pz, f, (m, d, b, c)

    def update(self, cells, g_unif):
        m, d, b, c = cells
        np.add.at(self.s2, (m, d, b, c), np.asarray(g_unif, float) ** 2)
        np.add.at(self.cnt, (m, d, b, c), 1.0)
