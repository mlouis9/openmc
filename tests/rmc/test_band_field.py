"""The band field (examples/rmc/band_field.py) on the graphite pincell.

G8.18: the band emission tables agree with OpenMC's data and laws: elastic
rows sum to the band mean of the C++ elastic cross section, the fission
production per band is the C++ nu-fission, the fission spectra integrate to
one, and the elastic transfer of a band equals OpenMC's elastic sampling.

G8.19: for a band field built and written by band_field.build, the bracket
constants (band sweeps of the field's sources times the tables) equal the
band partner's expected emission, measured by the partner weights of the
forward points (part 8) of both tags, by material and outgoing group.
"""
import math

import h5py
import numpy as np
import pytest

import pipeline

BANDS = (8, 4)


@pytest.fixture(scope='module')
def session(pincell, field_files):
    import openmc.lib.rmc as rmc
    model, mesh = pincell
    with pipeline.ce_session(model, mesh, field_files['work'] / 'ce_band_field'):
        rmc.field_load(field_files['field'], field_files['lifts'], field_files['volumes'])
        yield rmc
        rmc.field_free()


@pytest.fixture(scope='module')
def tables(session, field_files):
    import band_field as bf
    rmc = session
    ctx = bf.setup(rmc, field_files, *BANDS)
    t = bf.load_tables(rmc, field_files, ctx, *BANDS, verbose=False)
    return rmc, ctx, t


@pytest.mark.slow
def test_band_tables_agree_with_openmc_data_and_sampling(tables):
    """G8.18."""
    rmc, ctx, t = tables
    for (mi, g), K in t.K_el.items():
        info = ctx['info'][(mi, g)]
        e = ctx['grids'][g]
        Em, du = np.sqrt(e[:-1] * e[1:]), np.diff(np.log(e))
        _, el, nf = rmc.xs(ctx['mats'][mi], Em)
        mean = lambda x: np.bincount(info['band'], weights=du * x,
                                     minlength=info['mass'].size) / info['mass']
        rows = np.asarray(K.sum(axis=1)).ravel()
        if g > 0:   # group 0 scatters partly below the lowest fine edge
            assert np.allclose(rows, mean(el), rtol=1e-6)
        assert np.allclose(t.nu_fission(mi, g), mean(nf), rtol=1e-10, atol=1e-300)
        for chi in t.chi.get((mi, g), {}).values():
            assert np.allclose(chi.sum(axis=1), 1.0, atol=2e-3)

    # Elastic transfer of the heaviest graphite band of group 5 against
    # OpenMC's elastic sampling (incident energies by lethargy x Sigma_el)
    import openmc.lib
    mi = next(i for i, m in ctx['mats'].items()
              if 'C0' in openmc.lib.materials[m].nuclides)
    g = 5
    info = ctx['info'][(mi, g)]
    k = int(np.argmax(info['mass']))
    e = ctx['grids'][g]
    Em, du = np.sqrt(e[:-1] * e[1:]), np.diff(np.log(e))
    sel = np.flatnonzero(info['band'] == k)
    p = du[sel] * info['sigma_el'][sel]
    rng = np.random.default_rng(3)
    n = 400_000
    Ein = Em[sel[rng.choice(sel.size, size=n, p=p / p.sum())]]
    Eo, _ = rmc.sample_elastic('C0', 294.0 * 8.617333262e-5, Ein, seed=5)
    j = np.searchsorted(t.fine, Eo, side='right') - 1
    row = np.asarray(t.K_el[(mi, g)][k].todense()).ravel()
    row = row / row.sum()
    # coarse cells of equal expected content
    c = np.cumsum(row)
    cell = np.minimum((c * 20).astype(int), 19)
    exp_ = np.bincount(cell, weights=row, minlength=20) * n
    obs = np.bincount(cell[np.clip(j, 0, row.size - 1)], minlength=20)
    z = (obs - exp_) / np.sqrt(np.maximum(exp_, 1.0))
    assert np.abs(z).max() < 4.5, z


@pytest.mark.slow
def test_band_field_bracket_equals_partner_expectation(session, field_files, tmp_path_factory):
    """G8.19."""
    import band_field as bf
    rmc = session
    with h5py.File(field_files['field']) as f:
        k_mg = float(f.attrs['k_mg'])
    out = tmp_path_factory.mktemp('band_field')
    band, info = bf.build(rmc, field_files, *BANDS, out, k_mg, iterations=6, rays=10, average=3,
                          verbose=False)
    assert abs(info['k'] - k_mg) < 0.05   # 8 x 4 bands are coarse
    rmc.field_free()
    rmc.field_load(band['field'], band['lifts'], band['volumes'])
    try:
        br = bf.bracket(rmc, field_files, band, *BANDS, sweeps=6, rays=20, verbose=False)
        k = br['k']
        edges = np.array(rmc.field_groups())
        G = len(edges) - 1
        with h5py.File(band['lifts']) as f:
            fine = f['fine_edges'][()]
        with h5py.File(band['field']) as f:
            mid = f['regions/material_id'][()]
        mats = sorted(set(int(x) for x in mid))
        gof = bf.group_of_fine(fine, edges)

        def by_cells(C):
            return np.array([np.bincount(gof, weights=C[mid == m].sum(axis=0), minlength=G)
                             for m in mats])

        expect = {'s': (by_cells(br['E'][0] + br['E'][1]),
                        np.sqrt(by_cells(br['E_err'][0]**2 + br['E_err'][1]**2))),
                  'f': (by_cells(br['P'][0] + br['P'][1]) / k,
                        np.sqrt(by_cells(br['P_err'][0]**2 + br['P_err'][1]**2)) / k)}
        for tag in 'sf':
            A = []
            for i in range(12):
                p, _ = rmc.forward_points(tag, 8, 20_000, a=(1.0, 1.0), k=k, lam=0.45,
                                          seed=5100 + 31 * i + (tag == 'f'))
                m = mid[p['region']]
                go = np.clip(np.searchsorted(edges, p['E'], side='right') - 1, 0, G - 1)
                A.append([np.bincount(go[m == mm], weights=p['w_mg'][m == mm], minlength=G)
                          for mm in mats])
            A = np.array(A)
            pm, ps = A.mean(0), A.std(0, ddof=1) / math.sqrt(len(A))
            em, es = expect[tag]
            big = np.abs(em) > 1e-3 * np.abs(em).sum()
            z = (pm - em) / np.sqrt(ps**2 + es**2 + 1e-30)
            assert big.sum() >= (3 if tag == 's' else 2)   # fission: fuel, groups 6-7
            assert np.abs(z[big]).max() < 4.5, (tag, z)
    finally:
        rmc.field_free()
        rmc.field_load(field_files['field'], field_files['lifts'], field_files['volumes'])
