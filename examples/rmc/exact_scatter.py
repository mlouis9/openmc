"""Exact (grouped, deterministic-mixture) cancellation of scattering-born
particles with two-collision deferred records.

A bank particle j is a realized state (site, direction, energy, signed
weight w_j). After one stationary elastic collision its child lives on a
3-dimensional set of the 6-dimensional emission phase space, so the children
of different particles never overlap and cannot cancel. After two elastic
collisions (with the flights between) the grandchild's state (y, E'', u'')
has a density K_j over the full phase space, so the grandchildren of a group
of particles can be given the deterministic-mixture weight

    W = |w_own| * sum_j w_j K_j(y, E'', u'') / sum_j |w_j| K_j(y, E'', u''),

which keeps every bin's expected total (exact) and cancels where members of
opposite sign reach the same state. Eligible chains: both collisions elastic
off carbon in graphite, above E_STATIONARY, first collision within s_max of the
particle's start, second flight shorter than d_max (rmc.two_collision_sums).

Functions here: grouping, one two-flight step with grouped weights, and the
gate (bin totals with and without the grouped weights over repeated flights).
"""
import numpy as np

E_STATIONARY = 11.0


def graphite_info(rmc, files):
    import h5py
    import openmc.lib
    mats = list(openmc.lib.materials)
    import problems
    mat_mod = mats.index(problems.MAT_MOD)
    nucs = list(openmc.lib.nuclides)
    with h5py.File(files['field']) as f:
        region_mat = f['regions/material_id'][()]
    # the moderator's scattering nuclide: carbon in graphite, hydrogen in
    # water, oxygen in the fast benchmark's coolant
    nuc = nucs.index(next(n for n in ('C0', 'H1', 'O16') if n in nucs))
    return dict(mat=mat_mod, nuc=nuc, region_is_mod=(region_mat == problems.MAT_MOD))


def make_groups(rmc, rep, bank, eligible, size=8, rng=None):
    """Group id of every bank entry (-1 not grouped): eligible entries sorted
    by zone then log energy, cut into runs of `size`. Returns (gid, offset,
    members)."""
    rng = rng or np.random.default_rng(0)
    n = len(bank['w'])
    gid = np.full(n, -1, dtype=np.int64)
    el = np.flatnonzero(eligible)
    if len(el) == 0:
        return gid, np.zeros(1, dtype=np.int64), np.zeros(0, dtype=np.int64)
    reg = np.maximum(rmc.field_locate(bank['r'][el]), 0)
    order = np.lexsort((rng.random(len(el)), np.log(bank['E'][el]), rep.zone[reg]))
    members = el[order]
    gid[members] = np.arange(len(members)) // size
    n_g = (len(members) + size - 1) // size
    offset = np.minimum(np.arange(n_g + 1) * size, len(members)).astype(np.int64)
    return gid, offset, members


def two_flights(rmc, bank, n1, k, seed, gi, s_max, d_max):
    """Fly the bank once (n1 flights), keep its eligible elastic children
    (carbon, graphite, above E_STATIONARY, first flight < s_max), fly those
    once (one flight each in expectation), and return the grandchildren with
    their chain: dict of the grandchildren (r, u, E, w, tag), 'eligible'
    (second collision elastic off carbon in graphite, flight < d_max, both
    energies above E_STATIONARY), 'grand' (index of the grandparent in the
    bank), and counts."""
    B = rmc.Bank(r=bank['r'], u=bank['u'], E=bank['E'], w=bank['w'],
                 tag=bank['tag'].astype(np.int32))
    o, st1, aux1 = rmc.propagate_aux(B, n1, k, seed=seed, children=True, region_tally=False)
    ch = o.arrays(); o.free(); B.free()
    reg = rmc.field_locate(ch['r'])
    in_mod = (reg >= 0) & gi['region_is_mod'][np.maximum(reg, 0)]
    elig1 = ((aux1['mt'] == 2) & (aux1['nuclide'] == gi['nuc']) & in_mod &
             (aux1['E_in'] > E_STATIONARY) & (ch['E'] > E_STATIONARY) & (aux1['path'] < s_max))
    C = {key: v[elig1] for key, v in ch.items()}
    par1 = aux1['parent'][elig1]
    info = dict(children=int(len(ch['w'])), children_eligible=int(elig1.sum()),
                W_children=float(np.abs(ch['w']).sum()), W_children_eligible=float(np.abs(C['w']).sum()))
    if len(C['w']) == 0:
        return None, info
    Cb = rmc.Bank(r=C['r'], u=C['u'], E=C['E'], w=C['w'], tag=C['tag'].astype(np.int32))
    o, st2, aux2 = rmc.propagate_aux(Cb, len(C['w']), k, seed=seed + 7, children=True, region_tally=False)
    g = o.arrays(); o.free(); Cb.free()
    reg = rmc.field_locate(g['r'])
    in_mod = (reg >= 0) & gi['region_is_mod'][np.maximum(reg, 0)]
    elig2 = ((aux2['mt'] == 2) & (aux2['nuclide'] == gi['nuc']) & in_mod &
             (aux2['E_in'] > E_STATIONARY) & (g['E'] > E_STATIONARY) & (aux2['path'] < d_max))
    g['eligible'] = elig2
    g['grand'] = par1[aux2['parent']]
    info.update(grandchildren=int(len(g['w'])), grandchildren_eligible=int(elig2.sum()))
    return g, info


def grouped_weights(rmc, bank, g, gid, offset, members, gi, s_max, d_max):
    """Grouped weights of the eligible grandchildren (others unchanged)."""
    w = g['w'].copy()
    cand = np.flatnonzero(g['eligible'] & (gid[g['grand']] >= 0))
    if len(cand) == 0:
        return w, cand, np.zeros(0)
    q = gid[g['grand'][cand]]
    sizes = offset[q + 1] - offset[q]
    coff = np.r_[0, np.cumsum(sizes)].astype(np.int64)
    cmem = np.concatenate([members[offset[x]:offset[x + 1]] for x in q])
    num, den = rmc.two_collision_sums(g['r'][cand], g['E'][cand], g['u'][cand], coff, cmem,
                                      bank, gi['nuc'], gi['mat'], s_max, d_max, E_STATIONARY)
    ok = den > 0
    w[cand[ok]] = np.abs(g['w'][cand[ok]]) * num[ok] / den[ok]
    return w, cand[ok], den
