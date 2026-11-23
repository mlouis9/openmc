"""Exact grouped cancellation of the elastic children of parents with known
smooth laws (one deferred collision).

A particle placed by the netting (cancellation.BinnedNetting, field placement)
has a known law given its site: energy from the region's lift within its
energy bin (fine bin by the lift's mass, uniform within the fine bin),
direction uniform in its direction bin (tag s) or isotropic (tag f),
independently of the site within the region. Its elastic children (one
flight, one stationary-target elastic collision) therefore have a density
g_j(y, E', u') in all six dimensions (rmc.ock_sums), and the children of a
group of such parents can be reweighted by the deterministic mixture

    w'_c = |w_c| * sum_j w_j g_j(y_c) / sum_j |w_j| g_j(y_c),

which is unbiased for any grouping fixed before the flights and never
increases |w|. Eligible children: elastic, stationary target (incident
energy above E_min), flight shorter than d_max, parent with a known law.
"""
import numpy as np


def density_table(rep):
    """[2, R, F] energy density (per eV) of the netting placement's energy law
    for a parent in region R whose energy lies in fine bin j: the lift's
    value in j over the lift's mass in j's energy bin."""
    R, F = rep.R, len(rep.fine) - 1
    out = np.zeros((2, R, F))
    for it, t in enumerate('sf'):
        for r in range(R):
            m = rep._lift_mass(r, t)
            M = np.bincount(rep.fine2e, weights=m, minlength=rep.NE)[rep.fine2e]
            out[it, r] = np.where(M > 0, m / np.diff(rep.fine) / np.where(M > 0, M, 1.0), 0.0)
    return out


def laws(rep, rmc, bank, kind=None):
    """Smooth laws of the bank's particles, from their coordinates (netting
    placement: kind 1) or for the bracket's particles (kind 2: uniform in the
    fine bin, isotropic). Returns a dict for rmc.ock_sums plus 'ok'."""
    n = len(bank['w'])
    kind = np.ones(n, dtype=np.int8) if kind is None else kind
    reg = rmc.field_locate(bank['r'])
    j = np.clip(np.searchsorted(rep.fine, bank['E'], side='right') - 1, 0, len(rep.fine) - 2)
    e = rep.fine2e[j]
    e_lo = np.searchsorted(rep.fine2e, np.arange(rep.NE), side='left')
    e_hi = np.searchsorted(rep.fine2e, np.arange(rep.NE), side='right')
    tag = np.asarray(bank['tag'])
    u = bank['u']
    imu = np.clip(((u[:, 2] + 1.0) * 0.5 * rep.n_mu).astype(int), 0, rep.n_mu - 1)
    phi = np.mod(np.arctan2(u[:, 1], u[:, 0]), 2 * np.pi)
    iph = np.clip((phi / (2 * np.pi) * rep.n_phi).astype(int), 0, rep.n_phi - 1)
    placed = kind == 1
    out = dict(r=bank['r'], w=bank['w'],
               E_lo=np.where(placed, rep.fine[e_lo[e]], rep.fine[j]),
               E_hi=np.where(placed, rep.fine[e_hi[e]], rep.fine[j + 1]),
               table=np.where(placed, tag, -1).astype(np.int32),
               region=np.maximum(reg, 0),
               imu=np.where(placed & (tag == 0), imu, -1).astype(np.int32),
               iph=np.where(placed & (tag == 0), iph, 0).astype(np.int32),
               ebin=e, ok=(reg >= 0) & (kind > 0))
    return out


def make_groups(rep, rmc, par, size, rng):
    """Groups of `size` parents with a law, adjacent after sorting by energy
    bin, zone and position (random order within ties). Returns (gid,
    offset, members)."""
    n = len(par['w'])
    gid = np.full(n, -1, dtype=np.int64)
    el = np.flatnonzero(par['ok'])
    if el.size == 0:
        return gid, np.zeros(1, dtype=np.int64), np.zeros(0, dtype=np.int64)
    z = rep.zone[par['region'][el]]
    r = par['r'][el]
    import os
    if os.environ.get('RMC_OCK_ORDER') == 'zone':
        order = np.lexsort((rng.random(el.size), par['ebin'][el], z))
    else:
        order = np.lexsort((rng.random(el.size), np.round(r[:, 1], 2), np.round(r[:, 0], 2), z,
                            par['ebin'][el]))
    members = el[order]
    gid[members] = np.arange(members.size) // size
    n_g = (members.size + size - 1) // size
    offset = np.minimum(np.arange(n_g + 1) * size, members.size).astype(np.int64)
    return gid, offset, members


def grouped_weights(rmc, rep, par, dens, children, aux, gid, offset, members,
                    d_max=2.0, E_min=10.2):
    """New weights of the eligible children (others unchanged) and the
    eligible mask; diagnostics."""
    w = children['w'].copy()
    parent = aux['parent']
    elig = ((aux['mt'] == 2) & (aux['E_in'] > E_min) & (aux['path'] < d_max) &
            (gid[parent] >= 0) & (children['tag'] == 0))
    c = np.flatnonzero(elig)
    info = dict(children=int(len(w)), eligible=int(c.size),
                W_children=float(np.abs(w).sum()), W_eligible=float(np.abs(w[c]).sum()))
    if c.size == 0:
        return w, elig, info
    g = gid[parent[c]]
    lens = offset[g + 1] - offset[g]
    off = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
    mem = np.concatenate([members[offset[k]:offset[k + 1]] for k in g]) if c.size else np.zeros(0, np.int64)
    reg = rmc.field_locate(children['r'][c])
    num, den = rmc.ock_sums(children['r'][c], children['E'][c], children['u'][c],
                            aux['nuclide'][c], reg, off, mem, par, rep.n_mu, rep.n_phi,
                            dens, d_max, E_min)
    ok = den > 0
    w[c[ok]] = np.abs(w[c[ok]]) * num[ok] / den[ok]
    elig[c[~ok]] = False
    info.update(zero_den=int((~ok).sum()), W_eligible_after=float(np.abs(w[c[ok]]).sum()),
                W_eligible_before_ok=float(np.abs(children['w'][c[ok]]).sum()))
    return w, elig, info
