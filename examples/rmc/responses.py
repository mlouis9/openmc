"""Regional reaction-rate responses (depletion rates) of the ray QOI.

RMC_RESPONSES="U235:f,U235:a,U238:a,...,flux" lists microscopic responses of
fuel nuclides: f fission, a absorption (capture = a - f), nf nu-fission, and
flux (unity). For every fuel region r and response x the rate is decomposed
exactly as the regional nu-fission of balance_ctl.RayQoi,

    R_x,r = ( sum_n [ L_x,r(a_n) + D_x,r,n + a_s,n C_x,r ] + sum_n B_x,r,n ) / sum_n f_n,

with the same lifts h, rays, bank paths and cone correction:

* L_x,r(a) = sum_g sigma_x,rg (a_s Phi_s,rg + a_f Phi_f,rg), sigma_x,rg the
  exact integral of the micro cross section (piecewise linear on its
  nuclide's grid) against the region's lift h_rg on the union of that grid
  and the lift's fine edges;
* D_x the rays' tally-energy records rescaled by sigma_x(E) / nuSigma_f(E):
  both parts of a record (CE first flight and lifted MG) carry the region
  material's nuSigma_f at the record's energy as a common factor, so the
  rescaled record is the same difference for the response sigma_x;
* B_x the bank's expected-value path tally of sigma_x (C++ responses());
* C_x the cone correction's first-flight rates of sigma_x per unit a_s.

Any fixed h keeps L_x + D_x exact, as for the nu-fission. The responses are
micro cross sections, so the twin's response functions are the node's and a
difference of rates is a difference of the flux alone.
"""
import os
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

KINDS = {'f': 0, 'a': 1, 'flux': 2, 'nf': 3}


def parse_token(t):
    """'U238:f', 'flux', or either with an incident-energy window '@lo/hi' in eV
    ('U238:f@1e6/2e7', round 23): (nuclide, kind, (lo, hi) or None)."""
    t = t.strip()
    win = None
    if '@' in t:
        t, w = t.split('@')
        lo, hi = (float(v) for v in w.split('/'))
        win = (lo, hi)
    if t == 'flux':
        return 'flux', 'flux', win
    nuc, k = t.split(':')
    return nuc, k, win


def spec():
    s = os.environ.get('RMC_RESPONSES')
    if not s:
        return None
    return [parse_token(t) for t in s.split(',')]


def windows():
    """The responses' energy windows ([lo], [hi]) or None when no token has one."""
    sp = spec()
    if sp is None or all(w is None for *_, w in sp):
        return None
    lo = [w[0] if w else 0.0 for *_, w in sp]
    hi = [w[1] if w else np.inf for *_, w in sp]
    return lo, hi


def nuclide_grid(nuc):
    """294 K energy grid of a nuclide from the cross-section library."""
    import h5py
    xml = os.environ['OPENMC_CROSS_SECTIONS']
    root = ET.parse(xml).getroot()
    for lib in root.findall('library'):
        if lib.get('materials') == nuc:
            p = Path(lib.get('path'))
            if not p.is_absolute():
                p = Path(xml).parent / p
            with h5py.File(p) as f:
                return f[f'{nuc}/energy/294K'][()]
    raise KeyError(nuc)


def setup(rmc, fuel_id):
    """Set the C++ response list; returns (labels, nuclide names, kinds) or None. fuel_id: the fuel's material, or those of all
    fuels of a lattice (a nuclide scores zero in a fuel without it)."""
    sp = spec()
    if sp is None:
        return None
    import openmc.lib as ol
    more = []
    if not np.isscalar(fuel_id):
        fuel_id, *more = fuel_id
    mat = ol.materials[fuel_id]
    idx, kinds = [], []
    for nuc, k, _ in sp:
        if k == 'flux':
            idx.append(int(ol.nuclides[mat.nuclides[0]]._index))
        else:
            idx.append(int(ol.nuclides[nuc]._index))
        kinds.append(KINDS[k])
    rmc.set_responses(mat._index, idx, kinds)
    if more:
        rmc.set_response_materials([ol.materials[i]._index for i in more])
    wn = windows()
    if wn is not None:
        rmc.set_response_windows(*wn)
    labels = [t.strip() for t in os.environ['RMC_RESPONSES'].split(',')]
    sp2 = [(nuc, k) for nuc, k, _ in sp]
    return dict(labels=labels, sp=sp2, mat_index=mat._index, mat_id=fuel_id, windows=wn)


class RegionResponses:
    """Per-generation L_x, D_x, B_x and the cone's C_x of the fuel regions."""

    def __init__(self, rmc, lr, rq, info, sig=None):
        self.rmc, self.lr, self.rq, self.info = rmc, lr, rq, info
        self.regions = rq.regions
        self.NX = len(info['labels'])
        self.sig = self._tables() if sig is None else sig
        self.a, self.D, self.B, self.f, self.C = [], [], [], [], []
        self.time = 0.0
        self.lanes = False

    def use_lanes(self):
        """Low part on the capture QOI's RESOLVE lanes (round 21): Sx [R, NL, NX] = int
        sigma_x(E) U_l(E) / E dE per lane on the lanes' grids (3-point log Gauss, the
        construction of the QOI's S in stage8.qoi_lanes_setup), the difference term from the
        records' lane flux at their energy (ml0, ml1) instead of the lifted multigroup flux."""
        ql = self.rq.ql
        off, rm, mats = np.asarray(ql['off'], int), np.asarray(ql['region_mat'], int), ql['mats']
        R, NL, NX = rm.size, int(off[-1]), self.NX
        xg = np.array([-np.sqrt(0.6), 0.0, np.sqrt(0.6)])
        wg = np.array([5.0, 8.0, 5.0]) / 18.0
        Sx = np.zeros((R, NL, NX))
        fid = int(self.info['mat_id'])
        for mi, mid in mats.items():
            if int(mid) != fid:
                continue
            rs = np.flatnonzero(rm == mi)
            row = np.zeros((NL, NX))
            for g in range(off.size - 1):
                if (mi, g) not in ql['U'] or g not in ql['grids']:
                    continue
                e_, U = ql['grids'][g], ql['U'][(mi, g)]
                a_, b_ = np.log(np.maximum(e_[:-1], 1e-5)), np.log(e_[1:])
                acc = np.zeros((e_.size - 1, NX))
                for xx, ww in zip(xg, wg):
                    Ep = np.exp(0.5 * (a_ + b_) + 0.5 * (b_ - a_) * xx)
                    vals, _ = self.rmc.response_eval(self.info['mat_index'], Ep)
                    acc += ww * vals * (b_ - a_)[:, None]
                row[off[g]:off[g] + U.shape[1]] = U.T @ acc
            Sx[rs] = row[None]
        self.Sx = Sx
        self.lanes = True

    def _tables(self):
        """sigma_x,rg [R, G, NX]: exact integrals of the micro responses
        against the regions' lifts."""
        rmc, lr, rq = self.rmc, self.lr, self.rq
        edges = np.array(rmc.field_groups())
        fine, hphi, rows = rq.fine, rq.hphi, rq.rows
        R, G, NX = len(lr.V), edges.size - 1, self.NX
        sig = np.zeros((R, G, NX))
        fid = self.info['mat_id']
        mis = [mi for mi, mid in lr.ctx['mats'].items() if int(mid) == int(fid)]
        regs = np.flatnonzero(np.isin(lr.region_mat, mis))
        grids = []
        for nuc, k in self.info['sp']:
            if k != 'flux':
                grids.append(nuclide_grid(nuc))
        wn = self.info.get('windows')
        wedges = [np.array([v for v in np.r_[wn[0], wn[1]] if np.isfinite(v) and v > 0])] if wn else []
        base = np.unique(np.concatenate(grids + [fine, edges] + wedges))
        for g in range(G):
            lo, hi = max(edges[g], 1e-5), edges[g + 1]
            pts = base[(base >= lo) & (base <= hi)]
            pts = np.unique(np.r_[lo, pts, hi])
            if pts.size < 2:
                continue
            vals, _ = rmc.response_eval(self.info['mat_index'], pts)      # [n, NX]
            jb = np.clip(np.searchsorted(fine, 0.5 * (pts[:-1] + pts[1:]), side='right') - 1, 0, fine.size - 2)
            seg = 0.5 * (vals[:-1] + vals[1:]) * np.diff(pts)[:, None]      # [n-1, NX]
            for r in regs:
                sig[r, g] = (seg * hphi[rows[r], jb][:, None]).sum(0)
        return sig

    def step(self, a, f, tl, qsel, stride, k_mg, k_n, Bx, cone_rx):
        """One active generation's parts (called by RayQoi.step)."""
        import time
        t0 = time.perf_counter()
        R = len(self.lr.V)
        D = np.zeros((R, self.NX))
        if tl is not None and len(tl.get('E', [])):
            lanes = self.lanes and 'ml0' in tl
            m0, m1 = ('ml0', 'ml1') if lanes else ('m0', 'm1')
            ok = np.isfinite(tl[m0]) & np.isfinite(tl[m1])
            if qsel is not None:
                ok &= qsel
            reg = tl['region'][ok]
            E = tl['E'][ok]
            if lanes:
                # CE less the lanes' flux at the record's energy (as RayQoi's Dl)
                d = tl['fce'][ok] - tl['ck'][ok] * tl['pf'][ok] * (a[0] * tl[m0][ok] + a[1] * tl[m1][ok])
            else:
                jf = np.clip(np.searchsorted(self.rq.fine, E, side='right') - 1, 0, self.rq.fine.size - 2)
                h = self.rq.hphi[self.rq.rows[reg], jf]
                d = tl['fce'][ok] - tl['ck'][ok] * tl['pf'][ok] * h * (a[0] * tl[m0][ok] + a[1] * tl[m1][ok])
            fu = np.isin(reg, self.regions)
            if np.any(fu):
                Eu, inv = np.unique(E[fu], return_inverse=True)
                vals, nsf = self.rmc.response_eval(self.info['mat_index'], Eu)
                ratio = np.where(nsf[:, None] > 0, vals / np.where(nsf[:, None] > 0, nsf[:, None], 1.0), 0.0)
                w = d[fu][:, None] * ratio[inv]
                for x in range(self.NX):
                    D[:, x] = np.bincount(reg[fu], weights=w[:, x], minlength=R)
                D *= stride * k_mg / k_n
                # gate: the records' score cross section against the probe's (pf = nuSigma_f / k, or capture / k)
                pfk = tl['pf'][ok][fu]
                self.pf_gate = float(np.max(np.abs(pfk / np.maximum(nsf[inv], 1e-300) - pfk[0] / max(nsf[inv][0], 1e-300))))
        self.a.append(np.asarray(a, float))
        self.D.append(D[self.regions])
        self.B.append(np.asarray(Bx, float)[self.regions] if Bx is not None else np.zeros((len(self.regions), self.NX)))
        self.f.append(float(f))
        self.C.append(np.asarray(cone_rx, float)[self.regions] if cone_rx is not None else
                      np.zeros((len(self.regions), self.NX)))
        self.time += time.perf_counter() - t0

    def low_all(self, a):
        if self.lanes:
            Phi = self.lr.ql_flux()      # [2, R, NL]
            return np.einsum('rlx,rl->rx', self.Sx, a[0] * Phi[0] + a[1] * Phi[1])
        Phi = self.lr.mg_flux()
        return np.einsum('rgx,rg->rx', self.sig, a[0] * Phi[0] + a[1] * Phi[1])

    def low(self, a):
        return self.low_all(a)[self.regions]

    def summary(self):
        if not self.f:
            return None
        A = np.array(self.a)
        F = np.array(self.f)
        Ln = np.array([self.low(a) for a in A])                   # [n, nreg, NX]
        Dn = np.array(self.D) + A[:, :1, None] * np.array(self.C)
        Bn = np.array(self.B)
        return dict(labels=self.info['labels'], sig=self.sig[self.regions].tolist(), lanes=bool(self.lanes),
                    regions=np.asarray(self.regions).tolist(), L_gen=(Ln / F[:, None, None]).tolist(),
                    D_gen=(Dn / F[:, None, None]).tolist(), B_gen=(Bn / F[:, None, None]).tolist(),
                    F_gen=F.tolist(), time=self.time, pf_gate=getattr(self, 'pf_gate', None))
