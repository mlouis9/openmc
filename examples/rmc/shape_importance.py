"""Pin-shape importance of add-back states, precomputed once per problem.

For a state z = (x, Omega, E) the importance m(z) is the root mean square
over the fuel regions of the sensitivity of the normalized regional fission
shape to a unit-weight particle emitted at z, over one generation of its
history (through its scatterings until capture, fission or leakage):

    d_i(z) = (v_i(z) - S_i sum_j v_j(z)) / Y_i,   m(z)^2 = mean_i d_i(z)^2,

with v_i the expected nu-fission in fuel region i, Y_i the regional rate and
S_i = Y_i / sum Y. The table holds the mean of m^2 over states drawn
uniformly in position and direction within cells of (radial class, energy
bin). Each state's m^2 is estimated without bias from two independent
half-batches of histories as the mean of d^(1)_i d^(2)_i, so that the
histories' noise does not inflate it.

The table enters only the add-back's proposal, which keeps the iteration
exact for any table (every proposal fixed before a generation's draws is
exact), so its own noise and resolution affect the efficiency only.

response='capture' (round 18) builds the same table for one nuclide's regional
capture per neutron produced, the ledger's response, instead of the fission
shape. With c_i the expected capture of the nuclide in fuel region i over the
state's history (the response atlas's expected-value score along every flight,
rmc.atlas_set) and p the history's expected nu-fission production,

    d_i(z) = c_i(z) / R_i - p(z),      m(z)^2 = mean_i d_i(z)^2,

the relative sensitivity of R_i = C_i / P (per unit production) to a unit
particle at z. R_i are the regional captures per neutron produced (capture_R;
default: the total capture_total spread over the fuel regions by volume).
Capture's importance sits in the moderator's resonance range and at the fuel
rim, where the fission-shape table is 30-100 times smaller than at thermal
states near the fuel (theory_lab/lab20: the fission-shape table costs about
4-7x in capture's add-back injection variance); smooth the capture table with
pool_above above the resonance range, since its position dependence there is
the point.
"""
import time

import numpy as np

import os
# radial classes (cm from the pin axis); RMC_SHI_REDGES overrides for other
# pitches (comma-separated, ending with a bound beyond the cell's corner)
R_EDGES = np.array([float(x) for x in os.environ['RMC_SHI_REDGES'].split(',')]) \
    if os.environ.get('RMC_SHI_REDGES') else np.array([0.0, 0.2, 0.3, 0.37, 0.4096, 0.5, 0.6, 0.7, 10.0])


def radial_class(rad):
    return np.clip(np.searchsorted(R_EDGES, rad, side='right') - 1, 0, len(R_EDGES) - 2)


def build(rmc, rep, Y_fuel, fuel_regions, region_mat, per_decade=4, n_states=48, n_hist=8, k=0.711,
          seed=1, E_lo=1e-5, E_hi=2e7, verbose=True, response='shape', capture_nuclide='U238',
          capture_R=None, capture_total=0.3511):
    """Returns dict(table [n_rad, n_E], e_edges, r_edges, response)."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    R = len(region_mat)
    lo, hi = np.asarray(rep.lo), np.asarray(rep.hi)
    ctr = 0.5 * (lo + hi)
    rad_reg = np.hypot(ctr[:, 0], ctr[:, 1])
    vol = np.prod(hi - lo, axis=1)
    cls_reg = radial_class(rad_reg)
    n_rad = len(R_EDGES) - 1
    nE = int(round(np.log10(E_hi / E_lo) * per_decade))
    e_edges = np.exp(np.linspace(np.log(E_lo), np.log(E_hi), nE + 1))
    Y = np.asarray(Y_fuel, float)
    S = Y / Y.sum()
    fu = np.asarray(fuel_regions)
    if response == 'capture':
        if capture_R is None:
            vf = vol[fu]
            capture_R = capture_total * vf / vf.sum()
        Rcap = np.asarray(capture_R, float)
        rmc.atlas_set([capture_nuclide], [1])
        rmc.atlas_get(reset=True)
    elif response != 'shape':
        raise ValueError(response)
    table = np.zeros((n_rad, nE))
    for c in range(n_rad):
        regs = np.flatnonzero(cls_reg == c)
        if regs.size == 0:
            continue
        pr = vol[regs] / vol[regs].sum()
        for e in range(nE):
            acc = 0.0
            for s in range(n_states):
                r_ = regs[rng.choice(regs.size, p=pr)]
                while True:
                    x = lo[r_] + (hi[r_] - lo[r_]) * rng.random(3)
                    if rmc.field_locate(x[None, :])[0] == r_:
                        break
                mu = 2 * rng.random() - 1
                ph = 2 * np.pi * rng.random()
                st = np.sqrt(1 - mu * mu)
                u = np.array([st * np.cos(ph), st * np.sin(ph), mu])
                E = np.exp(np.log(e_edges[e]) + (np.log(e_edges[e + 1]) - np.log(e_edges[e])) * rng.random())
                d = []
                for half in range(2):
                    b = rmc.Bank(r=np.repeat(x[None, :], n_hist, 0), u=np.repeat(u[None, :], n_hist, 0),
                                 E=np.full(n_hist, E), w=np.full(n_hist, 1.0 / n_hist),
                                 tag=np.zeros(n_hist, np.int32))
                    o, _, aux = rmc.propagate_aux(b, n_hist, k, seed=int(rng.integers(1 << 62)), children=False,
                                                  history=True)
                    o.free()
                    b.free()
                    if response == 'capture':
                        c_ = rmc.atlas_get(reset=True)[0][fu]
                        p_ = float(np.asarray(aux['region_nu_fission'], float).sum())
                        d.append(c_ / Rcap - p_)
                    else:
                        v = np.asarray(aux['region_nu_fission'], float)[fu]
                        d.append((v - S * v.sum()) / Y)
                acc += float(np.mean(d[0] * d[1]))
            table[c, e] = max(acc / n_states, 0.0)
        if verbose:
            print(f'  shape importance: radial class {c} done, {time.perf_counter() - t0:.0f} s', flush=True)
    if response == 'capture':
        rmc.atlas_set([], [])
    return dict(table=table, e_edges=e_edges, r_edges=R_EDGES, time=time.perf_counter() - t0,
                response=np.array(response))


def cell_importance(info, rep, region_mat, edges):
    """m (not m^2) on the cells (region, bin of edges), floored at a small
    fraction of its mean so that every cell keeps a positive proposal."""
    lo, hi = np.asarray(rep.lo), np.asarray(rep.hi)
    ctr = 0.5 * (lo + hi)
    cls_reg = radial_class(np.hypot(ctr[:, 0], ctr[:, 1]))
    mid = np.sqrt(np.maximum(edges[:-1], 1e-6) * edges[1:])
    eb = np.clip(np.searchsorted(info['e_edges'], mid, side='right') - 1, 0, info['table'].shape[1] - 1)
    if 'region_table' in info:
        # per field region (sm_state_prop.py: the deflated all-generation shape importance)
        m = np.sqrt(np.asarray(info['region_table'], float)[:, eb])
        floor = 0.02 * m[m > 0].mean() if (m > 0).any() else 1.0
        return np.maximum(m, floor)
    m = np.sqrt(info['table'][cls_reg][:, eb])
    floor = 0.02 * m[m > 0].mean() if (m > 0).any() else 1.0
    return np.maximum(m, floor)


def smooth(info, window=2, pool_above=1.0, floor=0.2):
    """A table whose cells are averaged over 2 window + 1 neighbouring energy
    bins within each radial class, pooled over the classes above pool_above
    eV (where the one-generation estimate is noisy about small values and
    the importance hardly depends on the position), and floored at floor
    times the median of m. Noisy zeros in the raw table starve cells and
    produce heavy weights; the smoothed table does not."""
    T = np.asarray(info['table'], float)
    e = np.asarray(info['e_edges'], float)
    mid = np.sqrt(e[1:] * e[:-1])
    C, N = T.shape
    S = np.zeros_like(T)
    for c in range(C):
        for j in range(N):
            S[c, j] = T[c, max(0, j - window):j + window + 1].mean()
    for j in np.flatnonzero(mid > pool_above):
        S[:, j] = T[:, max(0, j - window):j + window + 1].mean()
    m = np.sqrt(S)
    fl = floor * np.median(m[m > 0]) if (m > 0).any() else 1.0
    out = dict(info)
    out['table'] = np.maximum(m, fl) ** 2
    return out

