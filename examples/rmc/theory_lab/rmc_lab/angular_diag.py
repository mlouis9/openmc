"""Diagnostics of laboratory v2 that mirror the production gates of 17 Dec.

gates/samepoint_pairing.py evaluates the production residual at 144 energy-direction points
per position within one CASMO-8 group and reports, per material class and group:
mass share, the same-point L1 gain sum|r| / |sum r|, the one-signed (DC) share, and the
capture-importance-weighted injection second moment, unpaired and paired, with a coarse
84-cell importance. Here a position is a cell, the points are (energy bin in the group) x
(mu bin), and everything is exact. Two things the production gate cannot see are added:
the same-direction share of the pairable mass (what a coupled first flight can use), and
the same statistics with the exact importance instead of a coarse one.
"""
from __future__ import annotations

import numpy as np

from .angular import CASMO8

# production coarse cells (cells.py): energy bands and radial classes (cm, cylinder)
COARSE_E = [1e-5, 0.625, 4.0, 100.0, 1e4, 1e6, 2e7]
COARSE_R = [0.0, 0.25, 0.35, 0.4096, 0.6, 1.0, 1.5, 10.0]


def classes(L, edges=CASMO8):
    """(material 0 fuel / 1 moderator) per cell and CASMO-8 group per bin."""
    mat = np.ones(L.Nc, int)
    mat[L.fuel] = 0
    return mat, L.grid.group_index(edges)


def coarse_cells(L, r_fuel_pin=0.4096):
    """Map each (cell, energy bin) to a production-like coarse cell: 6 energy bands x 7
    radial classes. Fuel classes scale with the fuel half-thickness; moderator classes keep
    the production distances from the fuel surface."""
    a = L.spec.fuel_half
    s = a / r_fuel_pin
    xb = [0.0, COARSE_R[1] * s, COARSE_R[2] * s, a] + [a + (rr - r_fuel_pin) for rr in COARSE_R[4:]]
    rc = np.clip(np.searchsorted(xb, L.x_mid, side="right") - 1, 0, len(xb) - 2)
    ec = np.clip(np.searchsorted(COARSE_E, L.grid.E, side="right") - 1, 0, len(COARSE_E) - 2)
    return rc[:, None] * (len(COARSE_E) - 1) + ec[None, :]                   # (Nc, Ne)


def coarse_project(L, r, g):
    """|r|-weighted mean of the importance over each coarse cell (what an impulse response per
    coarse cell measures), broadcast back to the fine states."""
    cc = coarse_cells(L)
    a = np.abs(r).sum(-1)
    w = (np.abs(r) * g).sum(-1)
    n = cc.max() + 1
    num = np.bincount(cc.ravel(), w.ravel(), n)
    den = np.bincount(cc.ravel(), a.ravel(), n)
    gc = np.where(den > 0, num / np.where(den > 0, den, 1), 0.0)
    return np.repeat(gc[cc][:, :, None], L.Nm, axis=2)


def _blocks(L, edges=CASMO8):
    mat, gi = classes(L, edges)
    G = gi.max() + 1
    return mat, gi, G


def mass_split(L, r, edges=CASMO8):
    mat, gi, G = _blocks(L, edges)
    a = np.abs(r).sum(-1)
    tot = a.sum()
    out = {}
    for m in (0, 1):
        for g in range(G):
            out[(m, g)] = float(a[np.ix_(mat == m, gi == g)].sum() / tot)
    return out


def samepoint(L, r, edges=CASMO8):
    """Per (material, group): mass share, L1 gain, DC share, same-direction share of the
    pairable mass, and the anisotropic share of the absolute mass."""
    mat, gi, G = _blocks(L, edges)
    w = L.grid.du[None, :, None] * np.full(L.Nm, 2.0 / L.Nm)[None, None, :]   # point measure
    riso = r.mean(-1, keepdims=True)
    tot = np.abs(r).sum()
    out = {}
    for m in (0, 1):
        for g in range(G):
            cs = np.nonzero(mat == m)[0]
            es = gi == g
            A = net = dc_num = dc_den = pair_all = pair_dir = an = 0.0
            for c in cs:
                rb = r[c][es]                                                # (ne, Nm)
                wb = np.broadcast_to(w[0][es], rb.shape)
                A += np.abs(rb).sum()
                s = rb.sum()
                net += abs(s)
                dc_num += s * s
                dc_den += wb.sum() * (rb * rb / wb).sum()
                pp, pn = np.clip(rb, 0, None), np.clip(-rb, 0, None)
                pair_all += min(pp.sum(), pn.sum())
                pair_dir += np.minimum(pp.sum(0), pn.sum(0)).sum()
                an += np.abs(rb - riso[c][es]).sum()
            if A <= 0:
                continue
            out[(m, g)] = dict(mass=A / tot, l1_gain=A / max(net, 1e-300), dc=dc_num / max(dc_den, 1e-300),
                               same_dir=pair_dir / max(pair_all, 1e-300), aniso=an / A)
    return out


def _paired_moment(rv, gv, key, Vv=None):
    """Second moment per unit position mass of the same-point paired injection of one block
    (production's paired_second_moment, with exact masses): sum over quantile-coupled
    segments of seg * (g+ - g-)^2 plus the excess drawn from the larger side. Returns
    (pair_mass + excess_mass, moment)."""
    pos, neg = rv > 0, rv < 0
    mp, mn = rv[pos].sum(), -rv[neg].sum()
    m = min(mp, mn)
    if Vv is None:
        Vv = np.zeros_like(gv)
    if m <= 0:
        return abs(mp - mn), float((np.abs(rv) * gv ** 2).sum()), float((np.abs(rv) * Vv).sum()), \
            float((np.abs(rv) * Vv).sum())

    def q(mask, mass):
        o = np.argsort(key[mask], kind="stable")
        return np.cumsum(np.abs(rv[mask])[o] * (m / mass)), gv[mask][o], Vv[mask][o]

    cp, gp, vp = q(pos, mp)
    cn, gn, vn = q(neg, mn)
    br = np.union1d(cp, cn)
    br = br[br <= m * (1 + 1e-12)]
    lo = np.concatenate([[0.0], br[:-1]])
    seg = br - lo
    mid = 0.5 * (br + lo)
    ip = np.minimum(np.searchsorted(cp, mid), len(gp) - 1)
    im = np.minimum(np.searchsorted(cn, mid), len(gn) - 1)
    dg = gp[ip] - gn[im]
    side = pos if mp > mn else neg
    exm = abs(mp - mn)
    s = max(mp, mn)
    ex = (np.abs(rv[side]) * (exm / s) * gv[side] ** 2).sum()
    exV = (np.abs(rv[side]) * (exm / s) * Vv[side]).sum()
    # injection moment; transport with independent continuations of both members; transport
    # with perfectly coupled members (matched mass annihilates: only the excess continues)
    return m + exm, float((seg * dg ** 2).sum() + ex), float((seg * (vp[ip] + vn[im])).sum() + exV), float(exV)


def injection_moment(L, r, g, edges=CASMO8, keys=("lethargy", "importance"), V=None):
    """Unpaired and same-point paired injection second moments of one importance g.

    Unpaired: |r|_1 <|r|, g^2>, decomposed by (material, group).
    Paired within each (cell, group) block, quantile coupling by lethargy (response-free)
    or by the importance itself (the best for this response). Returns the per-class share of
    the unpaired moment and the per-class and total gains (ratios of second moments)."""
    mat, gi, G = _blocks(L, edges)
    u = L.grid.u_mid
    tot_abs = np.abs(r).sum()
    res = {}
    UT = VT = 0.0
    PT = {k: [0.0, 0.0, 0.0, 0.0] for k in keys}                   # [mass, inj, tr indep, tr coupled]
    for m in (0, 1):
        for gg in range(G):
            es = np.nonzero(gi == gg)[0]
            U = A = VV = 0.0
            P = {k: [0.0, 0.0, 0.0, 0.0] for k in keys}
            for c in np.nonzero(mat == m)[0]:
                rv = r[c][es].ravel()
                gv = g[c][es].ravel()
                Vv = None if V is None else V[c][es].ravel()
                A += np.abs(rv).sum()
                U += (np.abs(rv) * gv ** 2).sum()
                if Vv is not None:
                    VV += (np.abs(rv) * Vv).sum()
                for k in keys:
                    key = (np.repeat(u[es], L.Nm) + 1e-9 * np.tile(np.arange(L.Nm), len(es))) if k == "lethargy" else gv
                    out = _paired_moment(rv, gv, key, Vv)
                    for i in range(4):
                        P[k][i] += out[i]
            if A <= 0:
                continue
            res[(m, gg)] = dict(U=U, A=A, Vt=VV, **{f"gain_{k}": (A * U) / max(P[k][0] * P[k][1], 1e-300) for k in keys})
            UT += U
            VT += VV
            for k in keys:
                for i in range(4):
                    PT[k][i] += P[k][i]
    for v in res.values():
        v["share"] = v["U"] / UT
        if V is not None:
            v["share_total"] = (v["U"] + v["Vt"]) / (UT + VT)
    total = {f"gain_{k}": (tot_abs * UT) / max(PT[k][0] * PT[k][1], 1e-300) for k in keys}
    if V is not None:
        total["transport_fraction_unpaired"] = VT / (UT + VT)
        for k in keys:
            total[f"gain_total_indep_{k}"] = tot_abs * (UT + VT) / max(PT[k][0] * (PT[k][1] + PT[k][2]), 1e-300)
            total[f"gain_total_coupled_{k}"] = tot_abs * (UT + VT) / max(PT[k][0] * (PT[k][1] + PT[k][3]), 1e-300)
    return res, total


def collided_ratio(L, r, edges=CASMO8):
    """|B r|(z) / |r|(z) summed over the states z of each (material, group): the collided residual
    compared with the residual at the same states, as in gates/collided_g30.py."""
    Br = L.apply_B(r)
    mat, gi, G = _blocks(L, edges)
    a, b = np.abs(r).sum(-1), np.abs(Br).sum(-1)
    out = {"all": float(b.sum() / a.sum())}
    for m in (0, 1):
        for g in range(G):
            s = np.ix_(mat == m, gi == g)
            if a[s].sum() > 0:
                out[(m, g)] = float(b[s].sum() / a[s].sum())
    return out
