"""Build the cone correction of the control (src/rmc/cone.cpp) for the pincell.

The table needs, on the field's fine bins, the fuel's volume-averaged lifted
scattering emission and the moderator's volume-averaged lifted scalar flux
(both per steradian), the map of field regions to fuel regions, and each fuel
region's radial weights on the table's rho nodes (area-uniform bins).
"""
import os
import math
import time

import h5py
import numpy as np

R_FUEL = 0.4096
KB = 8.617333262e-5


def build(rmc, field_dir, lam=0.7, E_lo=1.0, E_hi=1.0e5, NE=4000, nr=12, nz=8, nps=16, nphi=8,
          nwin_heavy=400, nwin_light=60, T=294.0, seed=5, verbose=True, cache=True):
    t0 = time.perf_counter()
    with h5py.File(f'{field_dir}/rmc_field.h5') as f:
        ge = f['group_edges'][()]
        G = ge.size - 1
        Qs = f['regions/Q_s'][()].reshape(-1, G)
        phi = f['regions/phi'][()].reshape(-1, G)
        mat = f['regions/material_id'][()]
        vol = f['regions/volume_rr'][()]
    with h5py.File(f'{field_dir}/rmc_lifts.h5') as f:
        fe = f['fine_edges'][()]
        rows = f['region_rows'][()]
        nf = fe.size - 1
        hs = f['h_s'][()].reshape(-1, nf)
        hp = f['h_phi'][()].reshape(-1, nf)
    mid = np.sqrt(fe[1:] * np.maximum(fe[:-1], 1e-6))
    gidx = np.clip(np.searchsorted(ge, mid, side='right') - 1, 0, G - 1)
    fu, md = mat == 1, mat != 1
    wf = vol[fu] / vol[fu].sum()
    wm = vol[md] / vol[md].sum()
    qf = (wf[:, None] * Qs[fu][:, gidx] * hs[rows[fu]]).sum(0) / (4 * np.pi)
    pb = (wm[:, None] * phi[md][:, gidx] * hp[rows[md]]).sum(0) / (4 * np.pi)
    R = mat.size
    reg_fuel = -np.ones(R, np.int32)
    fuel_ids = np.flatnonzero(fu)
    reg_fuel[fuel_ids] = np.arange(fuel_ids.size)
    # radial weights of each fuel region on area-uniform rho bins
    rng = np.random.default_rng(seed)
    cnt = np.zeros((fuel_ids.size, nr))
    for _ in range(40):
        rr = R_FUEL * np.sqrt(rng.random(20000))
        th = 2 * np.pi * rng.random(20000)
        p = np.column_stack([rr * np.cos(th), rr * np.sin(th), np.zeros_like(rr)])
        reg = rmc.field_locate(p)
        ok = reg >= 0
        rf = reg_fuel[reg[ok]]
        k = np.minimum((rr[ok] / R_FUEL) ** 2 * nr, nr - 1).astype(int)
        good = rf >= 0
        np.add.at(cnt, (rf[good], k[good]), 1.0)
    region_w = cnt / np.maximum(cnt.sum(1, keepdims=True), 1)
    fm = int(rmc.trace([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], max_segments=1)['material'][0])
    import os
    path = os.path.join(field_dir, f'cone_{NE}_{nr}_{nz}_{nps}_{nphi}_{nwin_heavy}_{nwin_light}_{E_lo:g}_{E_hi:g}.npz')
    if cache and os.path.exists(path):
        # allocate with nphi = 0 (no computation), then load the cached arrays
        rmc.cone_build(fm, R_FUEL, lam, E_lo, E_hi, NE, nr, nz, nps, 0, nwin_heavy, nwin_light,
                       fe, qf, pb, reg_fuel, region_w, math.sqrt(KB * T), 1.0)
        z = np.load(path)
        rmc.cone_tables(z['T'], z['S'])
        src = 'cache'
    else:
        rmc.cone_build(fm, R_FUEL, lam, E_lo, E_hi, NE, nr, nz, nps, nphi, nwin_heavy, nwin_light,
                       fe, qf, pb, reg_fuel, region_w, math.sqrt(KB * T), 1.0)
        if cache:
            T_, S_ = rmc.cone_tables()
            np.savez(path, T=T_, S=S_)
        src = 'built'
    if verbose:
        print(f'  cone correction: table {NE} x {nr}x{nz}x{nps}, lam {lam}, [{E_lo:g}, {E_hi:g}) eV, '
              f'fuel material index {fm}, {src} in {time.perf_counter() - t0:.1f} s', flush=True)
    return dict(qf=qf, pb=pb, reg_fuel=reg_fuel, region_w=region_w, fuel_mat=fm)


def build_lattice_model(rmc, field_dir, Mg=64, tau_cut=4.0, P=None, verbose=True):
    """Lattice model of the low-order flux for the add-back's control variate."""
    if P is None:
        import problems
        P = problems.PITCH
    import openmc.data
    import openmc.lib
    t0 = time.perf_counter()
    with h5py.File(f'{field_dir}/rmc_field.h5') as f:
        ge = f['group_edges'][()]
        G = ge.size - 1
        Qs = f['regions/Q_s'][()].reshape(-1, G)
        Qf = f['regions/Q_f'][()].reshape(-1, G)
        phi = f['regions/phi'][()].reshape(-1, G)
        mat = f['regions/material_id'][()]
        vol = f['regions/volume_rr'][()]
    with h5py.File(f'{field_dir}/rmc_lifts.h5') as f:
        fe = f['fine_edges'][()]
        rows = f['region_rows'][()]
        nf = fe.size - 1
        hs = f['h_s'][()].reshape(-1, nf)
        hf = f['h_f'][()].reshape(-1, nf)
        hp = f['h_phi'][()].reshape(-1, nf)
    mid = np.sqrt(fe[1:] * np.maximum(fe[:-1], 1e-6))
    gidx = np.clip(np.searchsorted(ge, mid, side='right') - 1, 0, G - 1)
    fu, md = mat == 1, mat != 1
    wf = vol[fu] / vol[fu].sum()
    wm = vol[md] / vol[md].sum()
    qf = (wf[:, None] * (Qs[fu][:, gidx] * hs[rows[fu]] + Qf[fu][:, gidx] * hf[rows[fu]])).sum(0) / (4 * np.pi)
    qg = (wm[:, None] * Qs[md][:, gidx] * hs[rows[md]]).sum(0) / (4 * np.pi)
    pb = (wm[:, None] * phi[md][:, gidx] * hp[rows[md]]).sum(0) / (4 * np.pi)
    fm = int(rmc.trace([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], max_segments=1)['material'][0])
    mm = int(rmc.trace([0.6, 0.6, 0.0], [1.0, 0.0, 0.0], max_segments=1)['material'][0])
    mats = list(openmc.lib.materials.values())
    lib = openmc.data.DataLibrary.from_xml(os.environ.get('OPENMC_CROSS_SECTIONS', '/home/claude/xs_noinel/cross_sections.xml'))
    data, grids = {}, []
    comp = {}
    for mi in (fm, mm):
        m = mats[mi]
        dens = np.asarray(m.densities, float)
        keep = [(n, d) for n, d in zip(m.nuclides, dens) if d >= 1e-3 * dens.max()]
        comp[mi] = keep
        for n, _ in keep:
            if n not in data:
                d = openmc.data.IncidentNeutron.from_hdf5(lib.get_by_material(n)['path'])
                el = d.reactions[2].xs['294K']
                ab = [r.xs['294K'] for mt, r in d.reactions.items() if 18 <= mt < 200]
                data[n] = (el, ab)
                grids.append(d.energy['294K'])
    Ex = np.unique(np.concatenate(grids))
    Ex = Ex[(Ex >= 1e-5) & (Ex <= 2.0e7)]
    sig_t = {n: data[n][0](Ex) + sum(a(Ex) for a in data[n][1]) for n in data}
    stf = sum(d * sig_t[n] for n, d in comp[fm])
    stg = sum(d * sig_t[n] for n, d in comp[mm])
    names = list(data)
    nuc_idx = [openmc.lib.nuclides[n]._index for n in names]
    sel = np.array([data[n][0](Ex) for n in names])
    rmc.lmodel_build(P, R_FUEL, tau_cut, Mg, fm, mm, fe, qf, qg, pb, Ex, stf, stg, nuc_idx, sel)
    if verbose:
        print(f'  lattice model: {len(names)} nuclides, {Ex.size} xs points, Mg {Mg}, tau_cut {tau_cut}, '
              f'{time.perf_counter() - t0:.1f} s', flush=True)
