"""Bindings to the residual Monte Carlo (RMC) C API.

Experimental and opt-in: import as ``import openmc.lib.rmc``. Requires a
continuous-energy model initialized with :func:`openmc.lib.init`.
"""
import math
from ctypes import (c_float, byref, c_char_p, c_double, c_int, c_int32, c_int64, c_int8, c_uint64,
                    POINTER, Structure)

import numpy as np

from . import _dll
from .error import _error_handler

_f64p = np.ctypeslib.ndpointer(np.float64, flags='C_CONTIGUOUS')
_i64p = np.ctypeslib.ndpointer(np.int64, flags='C_CONTIGUOUS')
_i32p = np.ctypeslib.ndpointer(np.int32, flags='C_CONTIGUOUS')

for _name, _args in [
    ('openmc_rmc_field_load', [c_char_p, c_char_p, c_char_p]),
    ('openmc_rmc_field_free', []),
    ('openmc_rmc_field_n_regions', [POINTER(c_int64)]),
    ('openmc_rmc_field_locate', [c_int64, _f64p, _i64p]),
    ('openmc_rmc_field_evaluate', [c_int64, _i64p, _f64p, c_int, _f64p]),
    ('openmc_rmc_field_tally', [c_int64, c_int, c_int, c_double, c_uint64, _f64p,
                                _f64p, _f64p, c_int, _f64p, _f64p]),
    ('openmc_rmc_fission_chi', [c_int32, c_int, c_double, c_int64, _f64p, _f64p]),
    ('openmc_rmc_near_kernel', [c_int64, _f64p, _f64p, _f64p, c_double, _f64p]),
    ('openmc_rmc_field_mass', [c_int, POINTER(c_double)]),
    ('openmc_rmc_field_region_volumes', [c_int64, c_int64, c_uint64, _f64p, _i64p]),
    ('openmc_rmc_run_random_ray', []),
    ('openmc_rmc_sweep_init', []),
    ('openmc_rmc_sweep_iterate', [c_int]),
    ('openmc_rmc_sweep_set_recording', [c_int64, _i64p]),
    ('openmc_rmc_sweep_n_records', [POINTER(c_int64)]),
    ('openmc_rmc_sweep_records', [_i64p, _f64p, _f64p, _f64p]),
    ('openmc_rmc_sweep_n_regions', [POINTER(c_int64), POINTER(c_int)]),
    ('openmc_rmc_sweep_regions', [_i32p, _i32p, _i32p, _i64p, _f64p, _f64p,
                                  POINTER(c_double)]),
    ('openmc_rmc_sweep_finalize', []),
    ('openmc_rmc_fission_density', [c_int, c_double, c_int64, _f64p, _f64p, _f64p]),
    ('openmc_rmc_sample_fission_energy', [c_int, c_double, c_int64, c_uint64, _f64p]),
    ('openmc_rmc_elastic_image', [c_int, c_double, c_int64, _f64p, _f64p, _f64p, _f64p]),
    ('openmc_rmc_sample_elastic', [c_int, c_double, c_int64, _f64p, c_uint64, _f64p,
                                   _f64p]),
    ('openmc_rmc_tabular_law', [c_char_p, c_double, c_int64, _f64p, _f64p, _f64p,
                                c_int64, c_uint64, _f64p]),
    ('openmc_rmc_xs_total', [c_int32, c_int64, _f64p, c_double, c_double, _f64p]),
    ('openmc_rmc_backward_psi', [_f64p, _f64p, c_int, _f64p, c_double, c_double, c_int,
                                 c_double, c_double, c_int64, c_uint64, _f64p,
                                 POINTER(c_int64)]),
    ('openmc_rmc_xs', [c_int32, c_int64, _f64p, c_double, c_double, _f64p, _f64p, _f64p]),
    ('openmc_rmc_channel_production', [c_int32, c_int64, _f64p, c_double, c_double,
                                      _f64p, _f64p]),
    ('openmc_rmc_sample_sampler_route', [c_int32, c_double, _f64p, c_double, c_double,
                                         c_int64, c_uint64, _f64p, _f64p, _f64p, _i32p]),
    ('openmc_rmc_field_emission', [c_int64, c_int, _f64p]),
    ('openmc_rmc_field_shape', [c_int64, _i64p, _f64p, c_int, _f64p]),
    ('openmc_rmc_mg_control', [_f64p, _f64p, c_int64, _f64p, c_int, c_int, c_double,
                               c_double, c_int64, c_uint64, _f64p, _f64p, _f64p,
                               _f64p]),
    ('openmc_rmc_trace', [_f64p, _f64p, c_int, POINTER(c_int), _f64p, _i32p, _i64p,
                          POINTER(c_int)]),
    ('openmc_rmc_trace_dir', [_f64p, _f64p, c_int, POINTER(c_int), _f64p, _i32p, _i64p,
                              _f64p, POINTER(c_int)]),
]:
    _fn = getattr(_dll, _name)
    _fn.argtypes, _fn.restype, _fn.errcheck = _args, c_int, _error_handler

# Functions called with explicit ctypes arguments (pointers, structures): no
# argument types, but errors are still raised
for _name in ('openmc_rmc_field_groups', 'openmc_rmc_residual_sample',
              'openmc_rmc_residual_records', 'openmc_rmc_residual_directions',
              'openmc_rmc_residual_weights', 'openmc_rmc_sweep_field',
              'openmc_rmc_sweep_field_region', 'openmc_rmc_bank_create',
              'openmc_rmc_bank_size', 'openmc_rmc_bank_get', 'openmc_rmc_bank_free',
              'openmc_rmc_propagate', 'openmc_rmc_residual_records_aux',
              'openmc_rmc_flight_children', 'openmc_rmc_propagate_aux',
              'openmc_rmc_field_production', 'openmc_rmc_flight_children_incident',
              'openmc_rmc_field_first_flight_rates', 'openmc_rmc_forward_residual_bins',
              'openmc_rmc_forward_points', 'openmc_rmc_forward_points_get', 'openmc_rmc_forward_channels', 'openmc_rmc_resolve_clear', 'openmc_rmc_resolve_select', 'openmc_rmc_band_sweep', 'openmc_rmc_band_set_source', 'openmc_rmc_resolve_set_bands', 'openmc_rmc_forward_set_group_weights', 'openmc_rmc_forward_set_energy_importance', 'openmc_rmc_two_collision_sums', 'openmc_rmc_ock_sums', 'openmc_rmc_forward_points_src', 'openmc_rmc_point_ray_sums', 'openmc_rmc_two_collision_sums_g',
              'openmc_rmc_resolve_set_block', 'openmc_rmc_resolve_set_cross', 'openmc_rmc_resolve_set_source',
              'openmc_rmc_grouped_fission_weights'):
    _fn = getattr(_dll, _name)
    _fn.restype, _fn.errcheck = c_int, _error_handler

TAGS = {'s': 0, 'f': 1}


def field_load(field_file, lift_file, volume_file=None):
    """Load the frozen field. Without a volume file it is unnormalized and its
    masses are NaN; that is how region volumes are computed."""
    vol = '' if volume_file is None else str(volume_file)
    _dll.openmc_rmc_field_load(str(field_file).encode(), str(lift_file).encode(),
                               vol.encode())


def field_free():
    """Release the loaded field."""
    _dll.openmc_rmc_field_free()


def field_set_box_z(z0, z1):
    """Another axial extent of the field's box than its file's, for a problem without axial dependence. The geometry, the source-region
    mesh and the fast tracer must have the same: the images of the exact cancellation are counted in this box."""
    _dll.openmc_rmc_field_set_box_z(c_double(z0), c_double(z1))


def field_n_regions():
    n = c_int64()
    _dll.openmc_rmc_field_n_regions(n)
    return n.value


def field_locate(xyz):
    """Region index of each point in an (n, 3) array; -1 where the field is zero."""
    xyz = np.ascontiguousarray(xyz, dtype=np.float64).reshape(-1, 3)
    out = np.empty(len(xyz), dtype=np.int64)
    _dll.openmc_rmc_field_locate(len(xyz), xyz.ravel(), out)
    return out


def field_evaluate(region, E, tag):
    """Q_t per unit volume, energy, and solid angle for (region, energy) pairs."""
    region = np.ascontiguousarray(region, dtype=np.int64)
    E = np.ascontiguousarray(np.broadcast_to(E, region.shape), dtype=np.float64)
    out = np.empty(region.shape, dtype=np.float64)
    _dll.openmc_rmc_field_evaluate(region.size, region.ravel(), E.ravel(),
                                   TAGS[tag], out.ravel())
    return out


def field_mass(tag):
    """Field mass <1, Q_t>."""
    m = c_double()
    _dll.openmc_rmc_field_mass(TAGS[tag], m)
    return m.value


def field_region_volumes(n_per_voxel, seed, n_box=0):
    """Region volumes [cm^3] by locating uniform points.

    Regions on a source-region mesh use n_per_voxel points in every voxel of
    their mesh; regions without one (or outside it) use n_box points in the
    ray source box. Returns (volumes, hit counts).
    """
    n = field_n_regions()
    V = np.empty(n, dtype=np.float64)
    counts = np.empty(n, dtype=np.int64)
    _dll.openmc_rmc_field_region_volumes(int(n_per_voxel), int(n_box), int(seed),
                                         V, counts)
    return V, counts


def run_random_ray():
    """Run OpenMC's random ray solver in this continuous-energy process.

    Random ray uses the multigroup tables of ``settings.rmc['field_file']``
    and the ``settings.random_ray`` options of the initialized model. The
    solve is a complete power iteration, as in a multigroup random ray run;
    its results are reported through the usual random ray output and, if
    ``random_ray['rmc_field_file']`` is set, a new field file.
    """
    _dll.openmc_rmc_run_random_ray()


# ---------------------------------------------------------------------------
# Random ray one batch at a time
# ---------------------------------------------------------------------------

def sweep_init():
    """Start a random ray solve in this CE process, to be driven batch by
    batch with sweep_iterate(). Random ray is the solver type until
    sweep_finalize()."""
    _dll.openmc_rmc_sweep_init()


def sweep_iterate(n=1):
    """Run n batches of the random ray power iteration."""
    _dll.openmc_rmc_sweep_iterate(int(n))


def sweep_set_recording(regions=None, all_regions=False):
    """Record the active segments crossing the given source regions (indices)
    in later batches. all_regions records every region that exists now;
    neither stops recording."""
    if all_regions:
        _dll.openmc_rmc_sweep_set_recording(-1, np.zeros(1, dtype=np.int64))
        return
    r = np.ascontiguousarray(regions if regions is not None else [], dtype=np.int64)
    _dll.openmc_rmc_sweep_set_recording(len(r), r if len(r) else np.zeros(1, dtype=np.int64))


def sweep_records():
    """Segments recorded in the last batch, ordered by ray and position.

    Returns a dict of arrays: region [n], u [n, 3], length [n] (cm), and
    psi_bar [n, G], the chord-averaged 4 pi psi with groups in descending
    energy (random ray's order).
    """
    n = c_int64()
    _dll.openmc_rmc_sweep_n_records(n)
    n = n.value
    G = sweep_regions()['phi'].shape[1]
    region = np.empty(max(n, 1), dtype=np.int64)
    u = np.empty(max(3 * n, 1))
    length = np.empty(max(n, 1))
    psi = np.empty(max(n * G, 1))
    _dll.openmc_rmc_sweep_records(region, u, length, psi)
    return {'region': region[:n], 'u': u[:3 * n].reshape(n, 3),
            'length': length[:n], 'psi_bar': psi[:n * G].reshape(n, G)}


def sweep_regions():
    """Source regions of the solve: keys (cell_id, instance, mesh_id,
    mesh_bin), the volume [cm^3] the solver used, the latest scalar flux
    iterate phi [R, G] (descending energy), and the latest k."""
    n, G = c_int64(), c_int()
    _dll.openmc_rmc_sweep_n_regions(n, G)
    n, G = n.value, G.value
    out = {k: np.empty(max(n, 1), dtype=np.int32)
           for k in ('cell_id', 'instance', 'mesh_id')}
    out['mesh_bin'] = np.empty(max(n, 1), dtype=np.int64)
    out['volume'] = np.empty(max(n, 1))
    phi = np.empty(max(n * G, 1))
    k = c_double()
    _dll.openmc_rmc_sweep_regions(out['cell_id'], out['instance'], out['mesh_id'],
                                  out['mesh_bin'], out['volume'], phi, k)
    out = {key: v[:n] for key, v in out.items()}
    out['phi'] = phi[:n * G].reshape(n, G)
    out['k'] = k.value
    return out


def sweep_finalize():
    """End the batch-by-batch solve and restore the solver type."""
    _dll.openmc_rmc_sweep_finalize()


def trace(r, u, max_segments=10_000):
    """Trace one path with the C++ CharacteristicTracer on the loaded field.

    Returns a dict: length [n] (cm), material [n] (index into the model's
    materials, -1 for void), region [n] (field region or -1), and
    ends_in_vacuum.
    """
    m = int(max_segments)
    n, vac = c_int(), c_int()
    length = np.empty(m)
    material = np.empty(m, dtype=np.int32)
    region = np.empty(m, dtype=np.int64)
    _dll.openmc_rmc_trace(np.ascontiguousarray(r, dtype=float),
                          np.ascontiguousarray(u, dtype=float), m, n, length,
                          material, region, vac)
    k = n.value
    return {'length': length[:k], 'material': material[:k], 'region': region[:k],
            'ends_in_vacuum': bool(vac.value)}


def trace_dir(r, u, max_segments=10_000):
    """trace() with each segment's direction (reflections included): dict with
    length, material, region, direction [n, 3], ends_in_vacuum."""
    m = int(max_segments)
    n, vac = c_int(), c_int()
    length = np.empty(m)
    material = np.empty(m, dtype=np.int32)
    region = np.empty(m, dtype=np.int64)
    direc = np.empty(3 * m)
    _dll.openmc_rmc_trace_dir(np.ascontiguousarray(r, dtype=float),
                              np.ascontiguousarray(u, dtype=float), m, n, length,
                              material, region, direc, vac)
    k = n.value
    return {'length': length[:k], 'material': material[:k], 'region': region[:k],
            'direction': direc[:3 * k].reshape(k, 3), 'ends_in_vacuum': bool(vac.value)}


# ---------------------------------------------------------------------------
# Production evaluators, and OpenMC's samplers for comparison
# ---------------------------------------------------------------------------

def _nuclide_index(nuclide):
    import openmc.lib
    return openmc.lib.nuclides[nuclide]._index if isinstance(nuclide, str) else int(nuclide)


def fission_density(nuclide, E_in, E_out):
    """Outgoing-energy density [1/eV] and CDF of one fission neutron of the
    nuclide's first fission reaction at incident energy E_in [eV]."""
    E_out = np.ascontiguousarray(E_out, dtype=float)
    f, F = np.empty_like(E_out), np.empty_like(E_out)
    _dll.openmc_rmc_fission_density(_nuclide_index(nuclide), float(E_in), E_out.size,
                                    E_out, f, F)
    return f, F


def sample_fission_energy(nuclide, E_in, n, seed=1):
    """n fission neutron energies from OpenMC's sample_fission_neutron()."""
    out = np.empty(int(n))
    _dll.openmc_rmc_sample_fission_energy(_nuclide_index(nuclide), float(E_in), int(n),
                                          int(seed), out)
    return out


def elastic_image(nuclide, kT, E, mu0):
    """Stationary-target elastic: incident energy and density p_lab/gamma for
    each outgoing (E, mu0)."""
    E = np.ascontiguousarray(E, dtype=float)
    mu0 = np.ascontiguousarray(mu0, dtype=float)
    E_in, f = np.empty_like(E), np.empty_like(E)
    _dll.openmc_rmc_elastic_image(_nuclide_index(nuclide), float(kT), E.size, E, mu0,
                                  E_in, f)
    return E_in, f


def sample_elastic(nuclide, kT, E_in, seed=1):
    """Outgoing (E, mu0) from OpenMC's elastic_scatter() for each incident
    energy in E_in."""
    E_in = np.ascontiguousarray(E_in, dtype=float)
    E, mu = np.empty_like(E_in), np.empty_like(E_in)
    _dll.openmc_rmc_sample_elastic(_nuclide_index(nuclide), float(kT), E_in.size, E_in,
                                   int(seed), E, mu)
    return E, mu



def tabular_law(path, E_in, E_out, n_samples=0, seed=1):
    """Density, CDF, and samples of a ContinuousTabular law stored in group
    'law' of an HDF5 file (a test seam for the law's evaluate() and cdf())."""
    E_out = np.ascontiguousarray(E_out, dtype=float)
    f, F = np.empty_like(E_out), np.empty_like(E_out)
    x = np.empty(max(int(n_samples), 1))
    _dll.openmc_rmc_tabular_law(str(path).encode(), float(E_in), E_out.size, E_out,
                                f, F, int(n_samples), int(seed), x)
    return f, F, x[:int(n_samples)]


# ---------------------------------------------------------------------------
# Backward characteristic
# ---------------------------------------------------------------------------

TAILS = {'vacuum': 0, 'roulette': 1, 'fixed_length': 2}


def xs_total(material_id, E, kT=294.0 * 8.617333262e-5, density_mult=1.0):
    """Macroscopic total cross section [1/cm] of a material at energies E [eV]."""
    E = np.ascontiguousarray(E, dtype=float)
    out = np.empty_like(E)
    _dll.openmc_rmc_xs_total(int(material_id), E.size, E, float(np.sqrt(kT)),
                             float(density_mult), out)
    return out


def backward_psi(r, u, E, a=(1.0, 1.0), tail='roulette', cutoff=math.exp(-8.0),
                 length=0.0, max_segments=1_000_000, seed=1):
    """CE angular flux at r for incident direction -u, at energies E, due to
    the loaded field a_s Q_s + a_f Q_f (eq. rmc-backward-psi).

    tail is 'vacuum' (to the vacuum boundary; exact), 'roulette' (unbiased,
    with the given cutoff on exp(-tau)), or 'fixed_length' (stop after
    length cm; biased). Returns (psi, number of segments traced).
    """
    E = np.ascontiguousarray(np.atleast_1d(E), dtype=float)
    out = np.empty_like(E)
    n = c_int64()
    _dll.openmc_rmc_backward_psi(np.ascontiguousarray(r, dtype=float),
                                 np.ascontiguousarray(u, dtype=float), E.size, E,
                                 float(a[0]), float(a[1]), TAILS[tail], float(cutoff),
                                 float(length), int(max_segments), int(seed), out, n)
    return out, n.value


# ---------------------------------------------------------------------------
# Residual samples (Stage 4)
# ---------------------------------------------------------------------------

def xs(material_id, E, kT=294.0 * 8.617333262e-5, density_mult=1.0):
    """Total, elastic, and nu-fission macroscopic cross sections [1/cm]."""
    E = np.ascontiguousarray(E, dtype=float)
    t, el, nf = np.empty_like(E), np.empty_like(E), np.empty_like(E)
    _dll.openmc_rmc_xs(int(material_id), E.size, E, float(np.sqrt(kT)),
                       float(density_mult), t, el, nf)
    return t, el, nf


class ResidualConfig(Structure):
    """Mirror of openmc_rmc_residual_config (include/openmc/rmc/capi.h)."""
    _fields_ = [('directions', c_int), ('n_directions', c_int), ('control', c_int),
                ('n_control_directions', c_int), ('control_energy', c_int),
                ('sampler_route', c_int), ('tail', c_int), ('cutoff', c_double),
                ('length', c_double), ('max_segments', c_int64),
                ('voxel_mode', c_int), ('voxel_weights', POINTER(c_double)),
                ('n_voxel_weights', c_int64), ('weights_per_volume', c_int),
                ('beta', c_double), ('E_min', c_double), ('E_max', c_double),
                ('incident_mode', c_int), ('beta_in', c_double),
                ('Ein_min', c_double), ('Ein_max', c_double),
                ('all_sampler', c_int), ('n_energies', c_int),
                ('common_numbers', c_int), ('sampler_control', c_int),
                ('region_samples', c_int), ('net', c_int),
                ('E_table_edges', POINTER(c_double)), ('n_E_table_edges', c_int64),
                ('E_table', POINTER(c_double)), ('n_E_table', c_int64),
                ('cone_fraction', c_double), ('cone_kappa', c_double),
                ('cone_E0', c_double), ('cone_E1', c_double),
                ('skin_fraction', c_double), ('skin_x', c_double), ('skin_y', c_double),
                ('skin_radius', c_double), ('skin_dmin', c_double),
                ('fixed_r', POINTER(c_double)), ('fixed_E', POINTER(c_double)),
                ('fixed_u', POINTER(c_double)), ('n_fixed', c_int64),
                ('mu_fraction', c_double), ('mu_E_edges', POINTER(c_double)),
                ('n_mu_E_edges', c_int64), ('mu_n_bins', c_int),
                ('mu_table', POINTER(c_double)), ('n_mu_table', c_int64),
                ('flux_control', c_int), ('flux_quadrature', c_int),
                ('flux_control_Emin', c_double), ('flux_control_local_Emax', c_double),
                ('n_outgoing', c_int), ('image_roulette', c_double),
                ('Ein_table_edges', POINTER(c_double)), ('n_Ein_table_edges', c_int64),
                ('Ein_table', POINTER(c_double)), ('n_Ein_table', c_int64)]


DIRECTIONS = {'isotropic': 0, 'sweep': 1}
CONTROL_ENERGY = {'exact': 0, 'same_energy': 1}
VOXELS = {'box': 0, 'volume': 1, 'fissionable': 2, 'tabulated': 3}
INCIDENT = {'log_uniform': 0, 'flux': 1}
TERMS = ('C_s', 'C_f', 'M_s', 'M_f', 'R_s', 'R_f', 'U', 'Z')
SAMPLER_CONTROL = {'none': 0, 'region': 1}
RECORD_KINDS = ('density', 'sampler', 'region')


def residual_sample(tag, n, seed=1, directions='isotropic', n_directions=8,
                    control=False, n_control_directions=0, control_energy='exact',
                    sampler_route=True, tail='roulette', cutoff=math.exp(-8.0),
                    length=0.0, max_segments=10_000_000, voxel='box',
                    voxel_weights=None, weights_per_volume=False, beta=1.0,
                    E_range=(1e-5, 2e7), incident='log_uniform', beta_in=0.1,
                    Ein_range=(1e-5, 2e7), keep_directions=False,
                    all_sampler=False, n_energies=1, common_numbers=False,
                    sampler_control='none', region_samples=1, net=False,
                    E_table=None, cone=None, skin=None, fixed=None, mu_table=None,
                    flux_control=False, flux_quadrature=32, flux_control_Emin=0.0,
                    flux_control_local_Emax=0.0, n_outgoing=1,
                    image_roulette=0.0, Ein_table=None):
    """Residual records of n samples of tag 's' or 'f' with the loaded field.

    The options are those of rmc::ResidualOptions (include/openmc/rmc/
    residual.h). Returns a dict of arrays: r, u [m, 3]; E, density, tag,
    sampler, kind (index into RECORD_KINDS), channel (index into
    CHANNEL_KINDS, -1 for density records), and the terms C_s, C_f, M_s,
    M_f, R_s, R_f, U, Z [m], where m counts the n density-branch records and
    the sampler-route and region-term particles.

    Sampler route options (rmc::SamplerOptions): all_sampler puts every
    channel on the sampler route; n_energies is K, the incident energies per
    direction; common_numbers makes the K draws share a stream;
    sampler_control 'region' is the flux-difference control with
    region_samples forward samples of its region term; net (biased, for
    study) gives one outgoing state the net of the K.
    With keep_directions, also 'ce' and 'mg': the per-direction CE and MG
    estimates (G3.7). E_table = (edges, table[R, n_bins]) replaces the
    emission spectrum of the (1 - beta) part of the outgoing-energy proposal
    by per-region bin probabilities (log-uniform within a bin). cone =
    (fraction, kappa, E0, E1) draws that fraction of the directions from a
    forward cone about the outgoing direction (rmc::ResidualOptions). skin =
    (fraction, x, y, radius, d_min) draws that fraction of box destinations
    at a log-uniform depth inside a z-cylinder (rmc::VoxelOptions). fixed =
    (r[n, 3], E[n], u[n, 3]) evaluates the residual at given destinations
    and outgoing states (density 1; diagnostics). mu_table = (fraction,
    E_edges, table[n_materials, n_E, n_mu]) draws that fraction of the
    directions with learned cosines (rmc::ResidualOptions::mu_*); with
    keep_directions, 'mu' holds every kept direction's cosine.
    flux_control adds the isotropic-flux control of the density route to
    M_s and R_s (use c = 1 in residual_weights).
    """
    w = None
    if voxel_weights is not None:
        w = np.ascontiguousarray(voxel_weights, dtype=float)
    cfg = ResidualConfig(
        DIRECTIONS[directions], int(n_directions), int(bool(control)),
        int(n_control_directions), CONTROL_ENERGY[control_energy],
        int(bool(sampler_route)), TAILS[tail], float(cutoff), float(length),
        int(max_segments), VOXELS[voxel],
        w.ctypes.data_as(POINTER(c_double)) if w is not None else None,
        0 if w is None else w.size, int(bool(weights_per_volume)), float(beta),
        float(E_range[0]), float(E_range[1]), INCIDENT[incident], float(beta_in),
        float(Ein_range[0]), float(Ein_range[1]), int(bool(all_sampler)),
        int(n_energies), int(bool(common_numbers)),
        SAMPLER_CONTROL[sampler_control], int(region_samples), int(bool(net)),
        None, 0, None, 0, *(cone if cone is not None else (0.0, 0.0, 1e4, 1e7)),
        *(skin if skin is not None else (0.0, 0.0, 0.0, 0.0, 1e-5)), None, None, None, 0,
        0.0, None, 0, 0, None, 0, int(bool(flux_control)), int(flux_quadrature),
        float(flux_control_Emin), float(flux_control_local_Emax), int(n_outgoing),
        float(image_roulette), None, 0, None, 0)
    if Ein_table is not None:
        ee = np.ascontiguousarray(Ein_table[0], dtype=float)
        et = np.ascontiguousarray(Ein_table[1], dtype=float).ravel()
        cfg.Ein_table_edges = ee.ctypes.data_as(POINTER(c_double))
        cfg.n_Ein_table_edges = ee.size
        cfg.Ein_table = et.ctypes.data_as(POINTER(c_double))
        cfg.n_Ein_table = et.size
    if mu_table is not None:
        frac, mE, mt = mu_table
        mE = np.ascontiguousarray(mE, dtype=float)
        mt = np.ascontiguousarray(mt, dtype=float)
        cfg.mu_fraction = float(frac)
        cfg.mu_E_edges = mE.ctypes.data_as(POINTER(c_double))
        cfg.n_mu_E_edges = mE.size
        cfg.mu_n_bins = mt.shape[-1]
        flat = mt.ravel()
        cfg.mu_table = flat.ctypes.data_as(POINTER(c_double))
        cfg.n_mu_table = flat.size
    if fixed is not None:
        fr = np.ascontiguousarray(fixed[0], dtype=float).ravel()
        fE = np.ascontiguousarray(fixed[1], dtype=float).ravel()
        fu = np.ascontiguousarray(fixed[2], dtype=float).ravel()
        cfg.fixed_r = fr.ctypes.data_as(POINTER(c_double))
        cfg.fixed_E = fE.ctypes.data_as(POINTER(c_double))
        cfg.fixed_u = fu.ctypes.data_as(POINTER(c_double))
        cfg.n_fixed = fE.size
    if E_table is not None:
        edges = np.ascontiguousarray(E_table[0], dtype=float)
        table = np.ascontiguousarray(E_table[1], dtype=float).ravel()
        cfg.E_table_edges = edges.ctypes.data_as(POINTER(c_double))
        cfg.n_E_table_edges = edges.size
        cfg.E_table = table.ctypes.data_as(POINTER(c_double))
        cfg.n_E_table = table.size
    m = c_int64()
    _dll.openmc_rmc_residual_sample(byref(cfg), TAGS[tag], int(n), int(seed),
                                    int(bool(keep_directions)), byref(m))
    m = m.value
    out = dict(r=np.empty(3 * m), u=np.empty(3 * m), E=np.empty(m),
               density=np.empty(m), tag=np.empty(m, dtype=np.int32),
               sampler=np.empty(m, dtype=np.int32),
               kind=np.empty(m, dtype=np.int32), channel=np.empty(m, dtype=np.int32))
    terms = np.empty(len(TERMS) * max(m, 1))
    p = lambda a: a.ctypes.data_as(POINTER(c_double))
    _dll.openmc_rmc_residual_records(p(out['r']), p(out['u']), p(out['E']),
                                     p(out['density']),
                                     out['tag'].ctypes.data_as(POINTER(c_int)),
                                     out['sampler'].ctypes.data_as(POINTER(c_int)),
                                     out['kind'].ctypes.data_as(POINTER(c_int)),
                                     out['channel'].ctypes.data_as(POINTER(c_int)),
                                     p(terms))
    out['r'] = out['r'].reshape(m, 3)
    out['u'] = out['u'].reshape(m, 3)
    out['E_in'] = np.empty(m)
    out['nuclide'] = np.empty(m, dtype=np.int32)
    _dll.openmc_rmc_residual_records_aux(p(out['E_in']),
                                         out['nuclide'].ctypes.data_as(POINTER(c_int)))
    for i, name in enumerate(TERMS):
        out[name] = terms[i * m:(i + 1) * m].copy()
    if keep_directions:
        k = c_int64()
        _dll.openmc_rmc_residual_directions(byref(k), None, None)
        ce, mg = np.empty(k.value), np.empty(k.value)
        _dll.openmc_rmc_residual_directions(byref(k), p(ce), p(mg))
        out['ce'], out['mg'] = ce, mg
        mu = np.empty(k.value)
        _dll.openmc_rmc_residual_direction_mu(byref(k), _dp(mu) if k.value else None)
        out['mu'] = mu
    return out


def residual_weights(rec, N, a=(1.0, 1.0), b=(1.0, 1.0), k=1.0, c=0.0, lam=0.0):
    """Weights of residual records for amplitudes a, b, eigenvalue k, control
    coefficient c, and mixing lambda (rmc::weight_records)."""
    n = len(rec['E'])
    terms = np.ascontiguousarray(np.concatenate(
        [rec[t] if t in rec else np.zeros(len(rec['E'])) for t in TERMS]))
    if n == 0:
        return np.empty(0)
    w = np.empty(n)
    scalars = np.array([a[0], a[1], b[0], b[1], k, c, lam], dtype=float)
    p = lambda x: x.ctypes.data_as(POINTER(c_double))
    tag = np.ascontiguousarray(rec['tag'], dtype=np.int32)
    smp = np.ascontiguousarray(rec['sampler'], dtype=np.int32)
    _dll.openmc_rmc_residual_weights(
        c_int64(n), tag.ctypes.data_as(POINTER(c_int)),
        smp.ctypes.data_as(POINTER(c_int)), p(terms),
        p(np.ascontiguousarray(rec['density'], dtype=float)), c_int64(int(N)),
        p(scalars), p(w))
    return w


def sweep_field(batch):
    """One random ray transport sweep from Q_s and one from Q_f of the
    loaded field, with the rays of the given batch (needs sweep_init(), a
    few sweep_iterate() batches so that every region exists, and a field
    loaded with volumes). Returns the number of recorded segments."""
    n = c_int64()
    _dll.openmc_rmc_sweep_field(c_int64(int(batch)), byref(n))
    return n.value


def sweep_field_region(region):
    """Segments of the last field sweep in one field region: dict with u
    [n, 3], length [n], psi_s, psi_f [n, G] (ascending groups, per unit solid
    angle), and rho, the sweep's track length per unit volume."""
    rho, n = c_double(), c_int64()
    _dll.openmc_rmc_sweep_field_region(c_int64(int(region)), byref(rho), byref(n),
                                       None, None, None, None)
    m = n.value
    G = len(field_groups()) - 1
    out = dict(u=np.empty(3 * max(m, 1)), length=np.empty(max(m, 1)),
               psi_s=np.empty(max(m, 1) * G), psi_f=np.empty(max(m, 1) * G))
    p = lambda a: a.ctypes.data_as(POINTER(c_double))
    _dll.openmc_rmc_sweep_field_region(c_int64(int(region)), byref(rho), byref(n),
                                       p(out['u']), p(out['length']),
                                       p(out['psi_s']), p(out['psi_f']))
    return dict(u=out['u'][:3 * m].reshape(m, 3), length=out['length'][:m],
                psi_s=out['psi_s'][:m * G].reshape(m, G),
                psi_f=out['psi_f'][:m * G].reshape(m, G), rho=rho.value)


# ---------------------------------------------------------------------------
# Channel registry and sampler route
# ---------------------------------------------------------------------------

CHANNEL_KINDS = ('elastic', 'thermal_elastic', 'inelastic', 'fission')


def channel_production(material_id, E, kT=294.0 * 8.617333262e-5, density_mult=1.0):
    """Production nu_bar Sigma [1/cm] of a material's channels.

    Returns (by_kind, by_route): dicts of arrays over E, keyed by channel
    kind, and by (tag, route) with tags 's', 'f' and routes 'evaluator',
    'sampler'.
    """
    E = np.ascontiguousarray(E, dtype=float)
    k = np.empty(4 * E.size)
    r = np.empty(4 * E.size)
    _dll.openmc_rmc_channel_production(int(material_id), E.size, E, float(np.sqrt(kT)),
                                       float(density_mult), k, r)
    k = k.reshape(-1, 4)
    r = r.reshape(-1, 4)
    by_kind = {name: k[:, i] for i, name in enumerate(CHANNEL_KINDS)}
    by_route = {(t, route): r[:, 2 * it + ir] for it, t in enumerate('sf')
                for ir, route in enumerate(('evaluator', 'sampler'))}
    return by_kind, by_route


def sample_sampler_route(material_id, E_in, u_in, n, seed=1,
                         kT=294.0 * 8.617333262e-5, density_mult=1.0):
    """n draws of the scattering sampler route at (E_in, u_in). Returns a dict:
    production [n], E [n], u [n, 3], kind [n] (index into CHANNEL_KINDS)."""
    u_in = np.ascontiguousarray(u_in, dtype=float)
    out = dict(production=np.empty(n), E=np.empty(n), u=np.empty(3 * n),
               kind=np.empty(n, dtype=np.int32))
    _dll.openmc_rmc_sample_sampler_route(int(material_id), float(E_in), u_in,
                                         float(np.sqrt(kT)), float(density_mult),
                                         int(n), int(seed), out['production'],
                                         out['E'], out['u'], out['kind'])
    out['u'] = out['u'].reshape(n, 3)
    return out


# ---------------------------------------------------------------------------
# Field groups and shapes; multigroup control
# ---------------------------------------------------------------------------

SHAPES = {'s': 0, 'f': 1, 'phi': 2}


def field_groups():
    """Group edges [eV] of the loaded field, ascending."""
    from ctypes import byref
    G = c_int()
    _dll.openmc_rmc_field_groups(byref(G), None)
    edges = np.empty(G.value + 1)
    _dll.openmc_rmc_field_groups(byref(G), edges.ctypes.data_as(POINTER(c_double)))
    return edges


def field_emission(region, tag):
    """Group-integrated emission Q_{t,R,g} per unit volume (ascending g)."""
    Q = np.empty(len(field_groups()) - 1)
    _dll.openmc_rmc_field_emission(int(region), TAGS[tag], Q)
    return Q


def field_shape(region, E, which):
    """Within-group shape h [1/eV] of 's', 'f', or 'phi' at (region, E)."""
    region = np.ascontiguousarray(region, dtype=np.int64)
    E = np.ascontiguousarray(np.broadcast_to(E, region.shape), dtype=float)
    h = np.empty(region.shape)
    _dll.openmc_rmc_field_shape(region.size, region.ravel(), E.ravel(),
                                SHAPES[which], h.ravel())
    return h


def mg_control(r, u_in, E, tag, tail='roulette', cutoff=math.exp(-8.0),
               length=0.0, max_segments=10_000_000, seed=1):
    """MG production q^MG of tag at outgoing energies E, on one MG-only
    backward path for incident direction u_in at r. Returns (q_s, q_f,
    psi_s, psi_f): production from the MG flux of Q_s and of Q_f, and those
    group-integrated angular fluxes."""
    E = np.ascontiguousarray(np.atleast_1d(E), dtype=float)
    G = len(field_groups()) - 1
    q_s, q_f = np.empty(E.size), np.empty(E.size)
    m_s, m_f = np.empty(G), np.empty(G)
    _dll.openmc_rmc_mg_control(np.ascontiguousarray(r, dtype=float),
                               np.ascontiguousarray(u_in, dtype=float), E.size, E,
                               TAGS[tag], TAILS[tail], float(cutoff), float(length),
                               int(max_segments), int(seed), q_s, q_f, m_s, m_f)
    return q_s, q_f, m_s, m_f


# ---------------------------------------------------------------------------
# Signed banks and forward flights
# ---------------------------------------------------------------------------

def _dp(a):
    return a.ctypes.data_as(POINTER(c_double))


class Bank:
    """A signed bank held in C++ memory (rmc::SignedBank), by handle."""

    def __init__(self, r=None, u=None, E=None, w=None, tag=None):
        n = 0 if w is None else len(w)
        r = np.ascontiguousarray(np.zeros((0, 3)) if r is None else r, dtype=float)
        u = np.ascontiguousarray(np.zeros((0, 3)) if u is None else u, dtype=float)
        E = np.ascontiguousarray([] if E is None else E, dtype=float)
        w = np.ascontiguousarray([] if w is None else w, dtype=float)
        t = np.ascontiguousarray([] if tag is None else
                                 [TAGS[x] if isinstance(x, str) else int(x) for x in tag],
                                 dtype=np.int32)
        h = c_int32()
        _dll.openmc_rmc_bank_create(c_int64(n), _dp(r), _dp(u), _dp(E), _dp(w),
                                    t.ctypes.data_as(POINTER(c_int)), byref(h))
        self.handle = h.value

    def __len__(self):
        n = c_int64()
        _dll.openmc_rmc_bank_size(c_int32(self.handle), byref(n))
        return n.value

    def arrays(self):
        """Copies of the bank: dict of r, u [n, 3], E, w, tag [n]."""
        n = len(self)
        out = dict(r=np.empty((n, 3)), u=np.empty((n, 3)), E=np.empty(n),
                   w=np.empty(n), tag=np.empty(n, dtype=np.int32))
        if n:
            _dll.openmc_rmc_bank_get(c_int32(self.handle), _dp(out['r']), _dp(out['u']),
                                     _dp(out['E']), _dp(out['w']),
                                     out['tag'].ctypes.data_as(POINTER(c_int)))
        return out

    def free(self):
        if self.handle is not None:
            _dll.openmc_rmc_bank_free(c_int32(self.handle))
            self.handle = None


def propagate(bank, n, k, seed=1, out=None, tally_materials=None, tally_edges=None):
    """n forward flights from bank; children are appended to out (a new Bank
    by default). Returns (out, stats, flux): stats is a dict of the flight
    counts and W_abs; flux, with tally_materials (IDs) and tally_edges, the
    signed track length [material, energy bin]."""
    if out is None:
        out = Bank()
    mats = np.ascontiguousarray(tally_materials or [], dtype=np.int32)
    edges = np.ascontiguousarray([] if tally_edges is None else tally_edges, dtype=float)
    flux = np.zeros(max(len(mats) * max(len(edges) - 1, 0), 1))
    stats = np.zeros(6)
    _dll.openmc_rmc_propagate(c_int32(bank.handle), c_int64(int(n)), c_double(k),
                              c_uint64(int(seed)), c_int32(out.handle),
                              c_int(len(mats)), mats.ctypes.data_as(POINTER(c_int32)),
                              c_int(len(edges)), _dp(edges), _dp(flux), _dp(stats))
    names = ('flights', 'leaked', 'captured', 'scattered', 'fissions', 'W_abs')
    st = dict(zip(names, stats))
    if len(mats) and len(edges) > 1:
        return out, st, flux[:len(mats) * (len(edges) - 1)].reshape(len(mats), -1)
    return out, st, None


# ---------------------------------------------------------------------------
# Correction tallies and exact cancellation
# ---------------------------------------------------------------------------

def xs_capture(material_id, E, kT=294.0 * 8.617333262e-5, density_mult=1.0):
    """Capture (absorption less fission) macroscopic cross section [1/cm]."""
    E = np.ascontiguousarray(E, dtype=float)
    out = np.empty_like(E)
    _dll.openmc_rmc_xs_capture(c_int32(int(material_id)), c_int64(E.size), _dp(E), c_double(np.sqrt(kT)),
                               c_double(float(density_mult)), _dp(out))
    return out


def field_tally_box(lo=None, hi=None):
    """Draw field_tally's points in the box [lo, hi] (None: the field's box)."""
    if lo is None:
        _dll.openmc_rmc_field_tally_box(c_int(0), None, None)
    else:
        a, b = np.ascontiguousarray(lo, dtype=float), np.ascontiguousarray(hi, dtype=float)
        _dll.openmc_rmc_field_tally_box(c_int(1), _dp(a), _dp(b))


def field_tally_capture(on=True):
    """field_tally's first output holds capture (absorption less fission) instead of fission."""
    _dll.openmc_rmc_field_tally_capture(c_int(int(bool(on))))


def field_tally(n_points, n_E=4, tail='roulette', cutoff=math.exp(-8.0), seed=1, mg=False, extra=False):
    """The field's CE fission and nu-fission rates by field region and
    source tag ([R, 2]; columns s, f; a = 1, no 1/k), from backward traces
    at n_points uniform points (only those in fissionable material score).
    Returns (fission, nu_fission, fission_sq), fission_sq the sum of squared
    per-point scores (variance of the mean: (sq / n - mean^2) / n). With mg,
    also (nu_fission_mg, diff_sq): the MG nu-fission rate of the MG flux on
    the same paths, and the sum of squares of the per-point difference
    (needs the MG tables, i.e. a field with exported tables)."""
    R = field_n_regions()
    f, nf, sq = np.empty(2 * R), np.empty(2 * R), np.empty(2 * R)
    nm, dq = np.empty(2 * R), np.empty(2 * R)
    _dll.openmc_rmc_field_tally(int(n_points), int(n_E), TAILS[tail], float(cutoff),
                                int(seed), f, nf, sq, int(bool(mg)), nm, dq)
    out = (f.reshape(R, 2), nf.reshape(R, 2), sq.reshape(R, 2))
    if mg or extra:
        out = out + (nm.reshape(R, 2), dq.reshape(R, 2))
    return out


def fission_chi(material_id, nuclide, E_in, E_out):
    """chi(E_out | E_in) [1/eV] of one fission neutron of a nuclide (name or
    data::nuclides index), partial reactions weighted by cross section."""
    E_out = np.ascontiguousarray(E_out, dtype=float)
    out = np.empty_like(E_out)
    _dll.openmc_rmc_fission_chi(int(material_id), _nuclide_index(nuclide), float(E_in),
                                E_out.size, E_out, out)
    return out


def near_kernel(x, xp, E, d_max):
    """Near point kernel of an isotropic parent at xp [n, 3] with energy E
    [n] at x [n, 3], paths shorter than d_max (rmc::near_kernel)."""
    x = np.ascontiguousarray(x, dtype=float).reshape(-1, 3)
    xp = np.ascontiguousarray(xp, dtype=float).reshape(-1, 3)
    E = np.ascontiguousarray(np.broadcast_to(E, len(x)), dtype=float)
    out = np.empty(len(x))
    _dll.openmc_rmc_near_kernel(len(x), x, xp, E, float(d_max), out)
    return out


def field_production(n_points, n_E=4, tail='roulette', cutoff=math.exp(-4.0), seed=1,
                     score='nu-fission', hyperfine=0.0, sigma_e=1.0, classes=16):
    """CE nu-fission production of the field's first-flight flux per source
    tag, X[2], and the variance of each estimate, from backward points drawn
    from the field's own lifted MG fission rate (needs the MG tables). With
    score='loss', the net loss rate instead: absorption less the gain of
    multiplying scatterings, in every material. With hyperfine > 0, energies
    in the groups inside the resonance range (0.5 eV to 200 keV) are drawn
    from bins of that lethargy width instead of the lifts' fine bins: the
    bins are sorted into classes of Sigma_t, a class is chosen with the
    weight W_c [(1 - exp(-S_c d)) / S_c + exp(-S_c d) / sigma_e] for a path
    with d cm of the point's material behind it, and the energy within the
    class by the score's cross section. (On the graphite pincell this
    proposal gave no gain over the lifts' bins.)"""
    X, var = np.zeros(2), np.zeros(2)
    _dll.openmc_rmc_field_production(c_int64(int(n_points)), c_int(int(n_E)),
                                     c_int(TAILS[tail]), c_double(cutoff),
                                     c_uint64(int(seed)), _dp(X), _dp(var),
                                     c_int({'nu-fission': 0, 'loss': 1}[score]),
                                     c_double(hyperfine), c_double(sigma_e), c_int(int(classes)))
    return X, var


def field_first_flight_rates(n_rays, n_E=8, cutoff=math.exp(-4.0), seed=1, du=1e-4,
                             sigma_e=1.0, control=False, eta=None, eta_f=0.0, n_out=1):
    """First-collision rates of the field's emission per source tag, from
    forward rays integrated analytically (no noise from where on the ray
    the collision falls): the nu-fission production X[2] and the net loss
    L[2], and the variance of each. Source points are drawn from the field's
    emission times a rational approximation of the loss probability with
    escape cross section sigma_e, on sub-bins of lethargy width du; n_E
    energies share a ray. Returns (X, L, var_X, var_L)."""
    rate, var, mg, dvar = np.zeros(4), np.zeros(4), np.zeros(4), np.zeros(4)
    worth = np.zeros(4)
    eta_a = None if eta is None else np.ascontiguousarray(eta, dtype=np.float64).ravel()
    control = control or eta is not None
    _dll.openmc_rmc_field_first_flight_rates(c_int64(int(n_rays)), c_int(int(n_E)),
                                             c_double(cutoff), c_uint64(int(seed)),
                                             c_double(du), c_double(sigma_e),
                                             _dp(rate), _dp(var), c_int(int(control)),
                                             _dp(mg), _dp(dvar),
                                             None if eta is None else _dp(eta_a),
                                             c_double(eta_f), c_int(int(n_out)), _dp(worth))
    if eta is not None:
        # The importance of the first-collision emission: CE mean, multigroup
        # mean, variance of the CE mean, variance of the mean difference
        return worth
    if control:
        # With control: also the multigroup rates on the same rays and the
        # variance of the mean difference, as (X, L) pairs
        return (rate[[0, 2]], rate[[1, 3]], var[[0, 2]], var[[1, 3]],
                mg[[0, 2]], mg[[1, 3]], dvar[[0, 2]], dvar[[1, 3]])
    return rate[[0, 2]], rate[[1, 3]], var[[0, 2]], var[[1, 3]]


def forward_residual_bins(n_rays, tables, n_E=8, n_out=1, cutoff=math.exp(-4.0), seed=1,
                          mg_only=False, n_out_f=0):
    """The field's first-collision emission by netting bin from forward rays:
    (diff, low), each [2 source tags, n_bins]. diff is the CE deposit minus
    the multigroup deposit on the same rays, low the multigroup deposit.
    tables is a dict with zone [R], n_zone, n_mu, n_phi, fine2e [fine bins],
    n_ebin, and frac [2, materials, n_ebin] (cancellation.Representation.
    forward_tables()). bin = ((tag * n_zone + zone) * n_ebin + e) * D + d. Tag
    f deposits are productions (without 1 / k). With mg_only, only the
    multigroup deposits, with every source group carried by each ray. n_out
    forced scatterings and n_out_f forced fissions (n_out if 0) per material
    and source energy."""
    zone = np.ascontiguousarray(tables['zone'], dtype=np.int32)
    fine2e = np.ascontiguousarray(tables['fine2e'], dtype=np.int32)
    frac = np.ascontiguousarray(tables['frac'], dtype=np.float64)
    n_mu, n_phi = int(tables['n_mu']), int(tables['n_phi'])
    nb = 2 * int(tables['n_zone']) * int(tables['n_ebin']) * n_mu * n_phi
    diff, low = np.zeros(2 * nb), np.zeros(2 * nb)
    _dll.openmc_rmc_forward_residual_bins(c_int64(int(n_rays)), c_int(int(n_E)),
                                          c_int(int(n_out)), c_double(cutoff),
                                          c_uint64(int(seed)),
                                          zone.ctypes.data_as(POINTER(c_int32)),
                                          c_int(int(tables['n_zone'])), c_int(n_mu),
                                          c_int(n_phi),
                                          fine2e.ctypes.data_as(POINTER(c_int32)),
                                          c_int(int(tables['n_ebin'])), _dp(frac),
                                          c_int(int(bool(mg_only))), _dp(diff), _dp(low),
                                          c_int(int(n_out_f)))
    return diff.reshape(2, nb), low.reshape(2, nb)


def forward_points(tag, part, n, a=(1.0, 1.0), k=1.0, lam=0.5, seed=1, group_weights=None):
    """The continuous correlated forward residual: the field's first-
    collision emission of one tag, CE minus a multigroup reconstruction, as
    signed points (rmc::forward_points). part 0: the density part (CE
    stationary elastic or fission against the paired multigroup emission),
    1: CE non-elastic scattering, unpaired, 2: the unpaired share of the
    multigroup scattering. lam: probability of the CE component of the
    mixture proposal. Returns (dict of r, u, E, region, material, w_ce, w_mg,
    g_in; diagnostics [16], see forward.h); the signed weight is w_ce - w_mg.
    group_weights: positive weight per group of the source draw (the points
    are weighted by its inverse); part 1 uses its own."""
    a = np.ascontiguousarray(a, dtype=np.float64)
    u = np.ascontiguousarray(group_weights if group_weights is not None else [], dtype=np.float64)
    _dll.openmc_rmc_forward_set_group_weights(c_int(u.size), _dp(u) if u.size else None)
    diag = np.zeros(24)
    m = c_int64()
    _dll.openmc_rmc_forward_points(c_int(TAGS[tag]), c_int(int(part)), c_int64(int(n)),
                                   _dp(a), c_double(k), c_double(lam), c_uint64(int(seed)),
                                   byref(m), _dp(diag))
    m = m.value
    out = dict(r=np.empty((max(m, 1), 3)), u=np.empty((max(m, 1), 3)), E=np.empty(max(m, 1)),
               region=np.empty(max(m, 1), dtype=np.int64),
               material=np.empty(max(m, 1), dtype=np.int32),
               w_ce=np.empty(max(m, 1)), w_mg=np.empty(max(m, 1)),
               g_in=np.empty(max(m, 1), dtype=np.int32))
    _dll.openmc_rmc_forward_points_get(_dp(out['r']), _dp(out['u']), _dp(out['E']),
                                       out['region'].ctypes.data_as(POINTER(c_int64)),
                                       out['material'].ctypes.data_as(POINTER(c_int32)),
                                       _dp(out['w_ce']), _dp(out['w_mg']),
                                       out['g_in'].ctypes.data_as(POINTER(c_int32)))
    return {key: v[:m] for key, v in out.items()}, diag


def forward_energy_importance(beta, tags='f'):
    """Draw forward_points' source energies with probability beta from the
    lift times the first-collision fission yield (largest nu Sigma_f /
    Sigma_t of any material per fine bin) instead of the lift, for the
    source tags in tags ('s', 'f' or 'sf'); the points are weighted by the
    ratio of the two densities. beta = 0 turns it off."""
    mask = (1 if 's' in tags else 0) | (2 if 'f' in tags else 0)
    _dll.openmc_rmc_forward_set_energy_importance(c_double(beta), c_int(mask))


def resolve_load(n_mat, n_groups, blocks, cross, sources, slot=0, bands=None):
    """Load a RESOLVE library for forward_points part 5. blocks: {(m, g):
    (edges [n+1], U [n, L], D [L])}; cross: {(m_from, m_to, g): R [L_to,
    L_from]}; sources: {(region, tag, g): c [L]}. m are material indices.
    slot 0 is the partner, slot 1 the proposal bands of part 8; bands:
    {(m, g): (band of every bin, band lethargy widths[, per-bin draw weight])}."""
    _dll.openmc_rmc_resolve_select(c_int(slot))
    _dll.openmc_rmc_resolve_clear(c_int(n_mat), c_int(n_groups))
    for (m, g), (edges, U, D) in blocks.items():
        edges = np.ascontiguousarray(edges, dtype=np.float64)
        D = np.ascontiguousarray(D, dtype=np.float64)
        if U is None:   # band library: the lanes come with bands
            _dll.openmc_rmc_resolve_set_block(c_int(m), c_int(g), c_int(edges.size - 1), c_int(D.size),
                                              _dp(edges), None, _dp(D))
            continue
        U = np.ascontiguousarray(U, dtype=np.float64)
        _dll.openmc_rmc_resolve_set_block(c_int(m), c_int(g), c_int(U.shape[0]), c_int(U.shape[1]),
                                          _dp(edges), _dp(U), _dp(D))
    for (a, b, g), R in cross.items():
        R = np.ascontiguousarray(R, dtype=np.float64)
        _dll.openmc_rmc_resolve_set_cross(c_int(a), c_int(b), c_int(g), c_int(R.shape[0]),
                                          c_int(R.shape[1]), _dp(R))
    for (r, t, g), c in sources.items():
        c = np.ascontiguousarray(c, dtype=np.float64)
        _dll.openmc_rmc_resolve_set_source(c_int64(int(r)), c_int(t), c_int(g), c_int(c.size), _dp(c))
    for (m, g), bd in (bands or {}).items():
        band = np.ascontiguousarray(bd[0], dtype=np.int32)
        mass = np.ascontiguousarray(bd[1], dtype=np.float64)
        weight = np.ascontiguousarray(bd[2] if len(bd) > 2 else np.ones(band.size), dtype=np.float64)
        _dll.openmc_rmc_resolve_set_bands(c_int(m), c_int(g), band.ctypes.data_as(POINTER(c_int32)),
                                          _dp(mass), _dp(weight))
    _dll.openmc_rmc_resolve_select(c_int(0))


def ock_sums(y, E2, u2, nuc, region, offset, member, par, n_mu, n_phi, dens, d_max,
             E_min=10.2, grid=None):
    """Grouped one-collision sums for elastic children of parents with known
    smooth laws (rmc::one_collision_density): for every candidate c (site y,
    outgoing energy E2 and direction u2, nuclide nuc[c] of its collision,
    field region region[c]) and the parents member[offset[c]:offset[c+1]] of
    par (dict of r, w, E_lo, E_hi, table, region, imu, iph; imu < 0 is an
    isotropic law; table -2 is a fission birth with the exact emission law of
    nuclide nuc_f at incident energy E_f, both optional keys of par), num =
    sum_j w_j g_j and den = sum_j |w_j| |g_j| (a table law may be signed). dens is the
    [2, R, F] energy-density table of the parents' energy laws (per eV) on the
    field's fine grid, or on grid (F + 1 edges) when given."""
    f = lambda a, t: np.ascontiguousarray(a, dtype=t)
    y = f(y, np.float64).reshape(-1, 3)
    n = len(y)
    num, den = np.zeros(n), np.zeros(n)
    pr = f(par['r'], np.float64).reshape(-1, 3)
    _dll.openmc_rmc_ock_sums(
        c_int64(n), y.ravel().ctypes.data_as(POINTER(c_double)),
        f(E2, np.float64).ctypes.data_as(POINTER(c_double)),
        f(u2, np.float64).reshape(-1, 3).ravel().ctypes.data_as(POINTER(c_double)),
        f(nuc, np.int32).ctypes.data_as(POINTER(c_int32)),
        f(region, np.int64).ctypes.data_as(POINTER(c_int64)),
        f(offset, np.int64).ctypes.data_as(POINTER(c_int64)),
        f(member, np.int64).ctypes.data_as(POINTER(c_int64)),
        c_int64(len(pr)), pr.ravel().ctypes.data_as(POINTER(c_double)),
        f(par['w'], np.float64).ctypes.data_as(POINTER(c_double)),
        f(par['E_lo'], np.float64).ctypes.data_as(POINTER(c_double)),
        f(par['E_hi'], np.float64).ctypes.data_as(POINTER(c_double)),
        f(par['table'], np.int32).ctypes.data_as(POINTER(c_int32)),
        f(par['region'], np.int64).ctypes.data_as(POINTER(c_int64)),
        f(par['imu'], np.int32).ctypes.data_as(POINTER(c_int32)),
        f(par['iph'], np.int32).ctypes.data_as(POINTER(c_int32)),
        c_int32(n_mu), c_int32(n_phi),
        f(dens, np.float64).ctypes.data_as(POINTER(c_double)),
        c_double(d_max), c_double(E_min),
        f(par.get('E_f', np.zeros(len(pr))), np.float64).ctypes.data_as(POINTER(c_double)),
        f(par.get('nuc_f', np.full(len(pr), -1)), np.int32).ctypes.data_as(POINTER(c_int32)),
        c_int64(0 if grid is None else len(grid)),
        f(np.zeros(1) if grid is None else grid, np.float64).ctypes.data_as(POINTER(c_double)),
        num.ctypes.data_as(POINTER(c_double)), den.ctypes.data_as(POINTER(c_double)))
    return num, den


_dll.openmc_rmc_two_collision_evals.restype = c_int64
_dll.openmc_rmc_two_collision_evals.argtypes = []


def two_collision_sums_g(y, E2, u2, nuc1, nuc2, region, offset, member, rec, s_max, d_max,
                         E_min=1e-5):
    """two_collision_sums for any nuclides and materials: candidate c's first
    collision nuclide nuc1[c] (on the record's path, any material holding it)
    and second nuc2[c] (at y, in the material of field region region[c])."""
    f = lambda a, t: np.ascontiguousarray(a, dtype=t)
    y = f(y, np.float64).reshape(-1, 3)
    n = len(y)
    num, den = np.zeros(n), np.zeros(n)
    P = lambda a, t, ct: f(a, t).ctypes.data_as(POINTER(ct))
    _dll.openmc_rmc_two_collision_sums_g(
        c_int64(n), y.ravel().ctypes.data_as(POINTER(c_double)), P(E2, np.float64, c_double),
        f(u2, np.float64).reshape(-1, 3).ravel().ctypes.data_as(POINTER(c_double)),
        P(nuc1, np.int32, c_int32), P(nuc2, np.int32, c_int32), P(region, np.int64, c_int64),
        P(offset, np.int64, c_int64), P(member, np.int64, c_int64), c_int64(len(rec['E'])),
        f(rec['r'], np.float64).reshape(-1, 3).ravel().ctypes.data_as(POINTER(c_double)),
        f(rec['u'], np.float64).reshape(-1, 3).ravel().ctypes.data_as(POINTER(c_double)),
        P(rec['E'], np.float64, c_double), P(rec['w'], np.float64, c_double),
        c_double(s_max), c_double(d_max), c_double(E_min),
        num.ctypes.data_as(POINTER(c_double)), den.ctypes.data_as(POINTER(c_double)))
    return num, den


def forward_points_src(m):
    """Source records of the last forward_points call's m points: source
    site x0 [m, 3], source region r0, source tag y, ray factor."""
    out = dict(x0=np.empty((max(m, 1), 3)), r0=np.empty(max(m, 1), dtype=np.int64),
               y=np.empty(max(m, 1), dtype=np.int32), factor=np.empty(max(m, 1)),
               dist=np.empty(max(m, 1)))
    _dll.openmc_rmc_forward_points_src(_dp(out['x0']), out['r0'].ctypes.data_as(POINTER(c_int64)),
                                       out['y'].ctypes.data_as(POINTER(c_int32)), _dp(out['factor']),
                                       _dp(out['dist']))
    return {k: v[:m] for k, v in out.items()}


def point_ray_sums(x, E, u, offset, member, rec, d_max):
    """Grouped one-collision sums for elastic forward points (part 8, tag s):
    num = sum_j factor_j T_j(c), den = sum_j Q_j(c) over the rays
    member[offset[c]:offset[c+1]] of rec (x0, r0, y, g, factor)
    (rmc::point_ray_density). The exact weight of point c is num / den."""
    f = lambda a, t: np.ascontiguousarray(a, dtype=t)
    x = f(x, np.float64).reshape(-1, 3)
    n = len(x)
    num, den = np.zeros(n), np.zeros(n)
    P = lambda a, t, ct: f(a, t).ctypes.data_as(POINTER(ct))
    _dll.openmc_rmc_point_ray_sums(
        c_int64(n), x.ravel().ctypes.data_as(POINTER(c_double)), P(E, np.float64, c_double),
        f(u, np.float64).reshape(-1, 3).ravel().ctypes.data_as(POINTER(c_double)),
        P(offset, np.int64, c_int64), P(member, np.int64, c_int64), c_int64(len(rec['factor'])),
        f(rec['x0'], np.float64).reshape(-1, 3).ravel().ctypes.data_as(POINTER(c_double)),
        P(rec['r0'], np.int64, c_int64), P(rec['y'], np.int32, c_int32), P(rec['g'], np.int32, c_int32),
        P(rec['factor'], np.float64, c_double), c_double(d_max),
        num.ctypes.data_as(POINTER(c_double)), den.ctypes.data_as(POINTER(c_double)))
    return num, den


def two_collision_sums(y, E2, u2, offset, member, rec, nuclide, material, s_max, d_max,
                       E_min=11.0):
    """Grouped two-collision sums for elastic grandchildren: for every
    candidate c (site y, outgoing energy E2 and direction u2) and the records
    member[offset[c]:offset[c+1]] of rec (dict of r, u, E, w: realized
    particles), num = sum_j w_j K_j and den = sum_j |w_j| K_j, with K_j the
    density of producing the candidate's state by two stationary elastic
    collisions with `nuclide` in `material` (index), the first on the
    record's own path within s_max, the second at y after a flight shorter
    than d_max (rmc::two_collision_density)."""
    y = np.ascontiguousarray(y, dtype=np.float64).reshape(-1, 3)
    n = len(y)
    E2 = np.ascontiguousarray(E2, dtype=np.float64)
    u2 = np.ascontiguousarray(u2, dtype=np.float64).reshape(-1, 3)
    offset = np.ascontiguousarray(offset, dtype=np.int64)
    member = np.ascontiguousarray(member, dtype=np.int64)
    rr = np.ascontiguousarray(rec['r'], dtype=np.float64).reshape(-1, 3)
    ru = np.ascontiguousarray(rec['u'], dtype=np.float64).reshape(-1, 3)
    rE = np.ascontiguousarray(rec['E'], dtype=np.float64)
    rw = np.ascontiguousarray(rec['w'], dtype=np.float64)
    num, den = np.zeros(n), np.zeros(n)
    _dll.openmc_rmc_two_collision_sums(
        c_int64(n), _dp(y), _dp(E2), _dp(u2), offset.ctypes.data_as(POINTER(c_int64)),
        member.ctypes.data_as(POINTER(c_int64)), c_int64(len(rE)), _dp(rr), _dp(ru), _dp(rE),
        _dp(rw), c_int(int(nuclide)), c_int32(int(material)), c_double(s_max), c_double(d_max),
        c_double(E_min), _dp(num), _dp(den))
    return num, den


def resolve_select(slot):
    """Make library slot 0 (the partner) or 1 (the proposal bands) current."""
    _dll.openmc_rmc_resolve_select(c_int(int(slot)))


def resolve_set_source(region, tag, g, c):
    """Set the band (lane) coefficients of one source (region, tag, group) in
    the current library slot."""
    c = np.ascontiguousarray(c, dtype=np.float64)
    _dll.openmc_rmc_resolve_set_source(c_int64(int(region)), c_int(int(tag)), c_int(int(g)),
                                       c_int(c.size), _dp(c))


def band_sweep(n_rays, dead=20.0, active=60.0, seed=1, slot=1, n_sample=0, tags=3, source=None):
    """Region-integrated uncollided flux of the field's emission in every band
    of the band library in slot: (Phi [regions, bands], offset [groups + 1]).
    n_sample > 0: each ray carries n_sample bands per group (stratified by
    source mass, weighted), unbiased. tags: 1 the field's tag-s emission, 2
    tag f, 3 both; or source [regions, bands] (per unit volume, integrated
    over each band and over angle) instead of the field."""
    m = c_int64()
    if source is not None:
        q = np.ascontiguousarray(source, dtype=np.float64).ravel()
        _dll.openmc_rmc_band_set_source(c_int64(q.size), _dp(q))
        tags = 0
    _dll.openmc_rmc_band_sweep(c_int(slot), c_int64(int(n_rays)), c_double(dead),
                               c_double(active), c_uint64(int(seed)), c_int(int(n_sample)),
                               c_int(int(tags)), byref(m), None, None)
    R = field_n_regions()
    G = len(field_groups()) - 1
    phi = np.empty(max(R * m.value, 1))
    off = np.empty(G + 1, dtype=np.int32)
    _dll.openmc_rmc_band_sweep(c_int(slot), c_int64(0), c_double(0), c_double(0), c_uint64(0),
                               c_int(0), c_int(3), byref(m), _dp(phi), off.ctypes.data_as(POINTER(c_int32)))
    return phi[:R * m.value].reshape(R, m.value), off


def band_sweep_mg():
    """Region-integrated multigroup flux [R, G] carried by the last
    band_sweep on the same rays (needs long_ray_set_mg), or None."""
    n = c_int64()
    _dll.openmc_rmc_band_sweep_mg(byref(n), None)
    if n.value == 0:
        return None
    out = np.empty(n.value)
    _dll.openmc_rmc_band_sweep_mg(byref(n), _dp(out))
    R = field_n_regions()
    return out.reshape(R, -1)


def resolve_sweep(n_rays, source, dead=40.0, active=200.0, seed=1, slot=2):
    """RESOLVE lane sweep of an external source [regions, lanes] (per unit
    volume, in each region's material lanes, integrated over angle) with the
    library in slot: (Phi [regions, lanes] region-integrated, offset [G+1])."""
    m = c_int64()
    q = np.ascontiguousarray(source, dtype=np.float64).ravel()
    _dll.openmc_rmc_band_set_source(c_int64(q.size), _dp(q))
    err = _dll.openmc_rmc_resolve_sweep(c_int(slot), c_int64(int(n_rays)), c_double(dead),
                                        c_double(active), c_uint64(int(seed)), byref(m), None, None)
    if err:
        raise RuntimeError('resolve_sweep failed')
    R = field_n_regions()
    G = len(field_groups()) - 1
    phi = np.empty(max(R * m.value, 1))
    off = np.empty(G + 1, dtype=np.int32)
    _dll.openmc_rmc_resolve_sweep(c_int(slot), c_int64(0), c_double(0), c_double(0), c_uint64(0),
                                  byref(m), _dp(phi), off.ctypes.data_as(POINTER(c_int32)))
    return phi[:R * m.value].reshape(R, m.value), off


def resolve_sweep_tandem(n_rays, source, adjoint_sources, dead=40.0, active=200.0, seed=1, slot=2):
    """resolve_sweep with adjoint sources swept backwards along the same rays in
    tandem (patch 0098): adjoint_sources [n_adj, regions, lanes]. Returns
    (Phi, Phi_adj [n_adj, regions, lanes], offset). The rays are dead + active +
    dead long; the forward result equals resolve_sweep's."""
    qa = np.ascontiguousarray(adjoint_sources, dtype=np.float64)
    if qa.ndim == 2:
        qa = qa[None]
    _dll.openmc_rmc_resolve_set_adjoint(c_int(qa.shape[0]), c_int64(qa.size), _dp(qa.ravel()))
    try:
        Phi, off = resolve_sweep(n_rays, source, dead=dead, active=active, seed=seed, slot=slot)
        out = np.empty(qa.size)
        _dll.openmc_rmc_resolve_get_adjoint(_dp(out))
    finally:
        _dll.openmc_rmc_resolve_set_adjoint(c_int(0), c_int64(0), None)
    return Phi, out.reshape(qa.shape), off


def set_hybrid_ce(on):
    """Hybrid near sweep with the CE cross section and source at the lane
    energy (exact CE propagation of the depth-d control) instead of the band
    sweep plus its tangent-linear correction (needs the hybrid t1 option)."""
    _dll.openmc_rmc_set_hybrid_ce(c_int(int(bool(on))))


def fast_pin_setup(box, cyl, nxy):
    """Exact fast tracer for an axially invariant single-pin cell: box =
    (x0, x1, y0, y1, z0, z1) with reflective faces, cyl = (cx, cy, R), nxy =
    (nx, ny) source-region mesh over the box. The piece table is read from
    the CSG tracer; every CharacteristicTracer path then steps analytically."""
    _dll.openmc_rmc_fast_pin_setup(*[c_double(v) for v in box], *[c_double(v) for v in cyl],
                                   c_int(int(nxy[0])), c_int(int(nxy[1])))


def fast_lattice_setup(box, radius, nxy, mxy):
    """The same for a lattice of mxy = (mx, my) pins in the box, a cylinder of the radius at the centre of each (any
    material, per pin), nxy mesh cells over the whole box."""
    _dll.openmc_rmc_fast_lattice_setup(*[c_double(v) for v in box], c_double(radius), *[c_int(int(v)) for v in (*nxy, *mxy)])


def fast_pin_set(on):
    """Switch the fast tracer on or off (after fast_pin_setup)."""
    _dll.openmc_rmc_fast_pin_set(c_int(int(bool(on))))


def fast_pin_check(n=2000, L=30.0, seed=1):
    """Both tracers on n random paths of length L: dict of segments
    compared, mismatches, max length and start differences, and times."""
    out = np.zeros(6)
    _dll.openmc_rmc_fast_pin_check(c_int(int(n)), c_double(L), c_uint64(int(seed)), _dp(out))
    return dict(segments=int(out[0]), mismatches=int(out[1]), dlen=out[2], dpos=out[3],
                t_csg=out[4], t_fast=out[5])


def long_ray_set_lhs(mask):
    """Latin hypercube over the long rays: bit 1 the energies (n_rays K
    strata of the proposal), bit 2 the directions (polar and azimuthal
    strata); each ray stays marginally iid, so the residual is unbiased."""
    _dll.openmc_rmc_long_ray_set_lhs(c_int(int(mask)))


def set_hybrid_all_images(on):
    """Hybrid add-back sums, per backward direction, the swept control of
    every elastic image of the material at the state (kernel-weighted), in
    place of one kernel-proportional image label (the conditional mean of
    the one-label estimator, so unbiased for the same integral)."""
    _dll.openmc_rmc_set_hybrid_all_images(c_int(int(bool(on))))


def forward_channels():
    """Channel sums of the last forward_points call, as a dict
    {(nuclide, MT, material index, outgoing group): sum of weights}. CE
    nuclide indices are OpenMC's; nuclide -1 is the multigroup partner with
    MT 990 (elastic share), 991 (remainder) or 992 (fission)."""
    m = c_int64()
    _dll.openmc_rmc_forward_channels(byref(m), None, None)
    n = m.value
    keys = np.empty(max(n, 1), dtype=np.int64)
    sums = np.empty(max(n, 1))
    _dll.openmc_rmc_forward_channels(byref(m), keys.ctypes.data_as(POINTER(c_int64)), _dp(sums))
    out = {}
    for k_, v in zip(keys[:n], sums[:n]):
        k_ = int(k_)
        out[(k_ // 100000 - 2, (k_ // 100) % 1000, (k_ // 10) % 10, k_ % 10)] = float(v)
    return out


def grouped_fission_weights(x, nuclide, E_f, offset, member, records, d_max, k):
    """Grouped cancellation at fission births (rmc::grouped_fission_weight):
    for each candidate (site x[n, 3], fissioning nuclide, emitted energy) and
    its group member[offset[c]:offset[c+1]] of emission records, the weight
    sum J_j / sum m_j q_j. records: dict of r [M, 3], kind, E, u [M, 3],
    nuclide, w, m. Returns (W, ok)."""
    x = np.ascontiguousarray(x, dtype=float)
    n = len(E_f)
    nuclide = np.ascontiguousarray(nuclide, dtype=np.int32)
    E_f = np.ascontiguousarray(E_f, dtype=float)
    offset = np.ascontiguousarray(offset, dtype=np.int64)
    member = np.ascontiguousarray(member, dtype=np.int64)
    rr = np.ascontiguousarray(records['r'], dtype=float)
    rk = np.ascontiguousarray(records['kind'], dtype=np.int32)
    rE = np.ascontiguousarray(records['E'], dtype=float)
    ru = np.ascontiguousarray(records['u'], dtype=float)
    rn = np.ascontiguousarray(records['nuclide'], dtype=np.int32)
    rw = np.ascontiguousarray(records['w'], dtype=float)
    rm = np.ascontiguousarray(records['m'], dtype=float)
    W = np.zeros(n)
    ok = np.zeros(n, dtype=np.int32)
    ip = lambda a: a.ctypes.data_as(POINTER(c_int))
    lp = lambda a: a.ctypes.data_as(POINTER(c_int64))
    _dll.openmc_rmc_grouped_fission_weights(
        c_int64(n), _dp(x), ip(nuclide), _dp(E_f), lp(offset), lp(member),
        c_int64(len(rw)), _dp(rr), ip(rk), _dp(rE), _dp(ru), ip(rn), _dp(rw), _dp(rm),
        c_double(d_max), c_double(k), _dp(W), ip(ok))
    return W, ok.astype(bool)


_path_tally_on = [False]


def set_flight_path_tally(on, rr_tau=4.0, rr_p=0.25):
    """Regional nu-fission of the flights also by track length (to the
    collision) and by expected value along the whole straight path (roulette
    every rr_tau optical depths with survival rr_p): aux['region_nf_tl'],
    aux['region_nf_ev'] of propagate_aux()."""
    _path_tally_on[0] = bool(on)
    _dll.openmc_rmc_set_flight_path_tally(c_int(int(bool(on))), c_double(rr_tau), c_double(rr_p))


def propagate_aux(bank, n, k, seed=1, out=None, children=True, region_tally=True,
                  history=False):
    """Flights as propagate(), also returning a dict with the children's
    parent index, path length, and nuclide (if children), and the collision
    estimates of the fission and nu-fission rates by field region [R]. With
    history, each flight continues through its scatterings until capture,
    fission, or leakage, and only fission children are returned."""
    if out is None:
        out = Bank()
    R = field_n_regions()
    rf, rnf = np.zeros(max(R, 1)), np.zeros(max(R, 1))
    stats = np.zeros(10)
    nc = c_int64()
    _dll.openmc_rmc_propagate_aux(c_int32(bank.handle), c_int64(int(n)), c_double(k),
                                  c_uint64(int(seed)), c_int32(out.handle),
                                  int(bool(children)), int(bool(region_tally)),
                                  int(bool(history)), byref(nc), _dp(rf), _dp(rnf), _dp(stats))
    m = nc.value
    aux = dict(parent=np.empty(m, dtype=np.int64), path=np.empty(m),
               nuclide=np.empty(m, dtype=np.int32))
    if children:
        _dll.openmc_rmc_flight_children(aux['parent'].ctypes.data_as(POINTER(c_int64)),
                                        _dp(aux['path']),
                                        aux['nuclide'].ctypes.data_as(POINTER(c_int)))
        aux['E_in'] = np.empty(m)
        aux['u_in'] = np.empty((m, 3))
        aux['mt'] = np.empty(m, dtype=np.int32)
        _dll.openmc_rmc_flight_children_incident(
            _dp(aux['E_in']), _dp(aux['u_in']), aux['mt'].ctypes.data_as(POINTER(c_int)))
    aux['region_fission'] = rf[:R]
    aux['region_nu_fission'] = rnf[:R]
    comp_ = np.zeros(max(R, 1))
    ncol_ = np.zeros(max(m, 1), dtype=np.int32)
    _dll.openmc_rmc_flight_completion(_dp(comp_), ncol_.ctypes.data_as(POINTER(c_int)))
    aux['region_nf_comp'] = comp_[:R]
    if children:
        aux['ncol'] = ncol_[:m]
    if _path_tally_on[0] and region_tally:
        tl, ev = np.zeros(max(R, 1)), np.zeros(max(R, 1))
        _dll.openmc_rmc_flight_path_tally(_dp(tl), _dp(ev))
        aux['region_nf_tl'] = tl[:R]
        aux['region_nf_ev'] = ev[:R]
        ev0 = np.zeros(max(R, 1))
        _dll.openmc_rmc_flight_path_tally_ev0(_dp(ev0))
        aux['region_nf_ev0'] = ev0[:R]
    names = ('flights', 'leaked', 'captured', 'scattered', 'fissions', 'W_abs',
             'collisions', 'absorption', 'multiplied', 'nu_fission')
    return out, dict(zip(names, stats)), aux


def ev_first_flight(bank, rr_tau=4.0, rr_p=0.25, seed=1):
    """Conditioned first flight (flight.cpp ev_first_flight): the sum over the
    bank's sites of w times the expected-value regional nu-fission of the
    site's first flight along its own direction, [R]."""
    R = field_n_regions()
    out = np.zeros(max(R, 1))
    err = _dll.openmc_rmc_ev_first_flight(c_int32(bank.handle), c_double(rr_tau), c_double(rr_p),
                                          c_uint64(int(seed)), _dp(out))
    if err:
        raise RuntimeError('ev_first_flight: no field or bank')
    return out[:R]


def set_ff_skip(mask=None):
    """Bank entries whose path tally the next propagate() skips (their first
    flight booked by ev_first_flight); None clears."""
    if mask is None or len(mask) == 0:
        _dll.openmc_rmc_set_ff_skip(c_int64(0), None)
        return
    mask = np.ascontiguousarray(mask, dtype=np.int8)
    _dll.openmc_rmc_set_ff_skip(c_int64(len(mask)), mask.ctypes.data_as(POINTER(c_int8)))


def set_ev_rb(M, ru=None, mode=None):
    """Directions per bank entry of the expected-value path tally (mode 1:
    M azimuths about ru, mode 2: M isotropic directions, 0: own direction)."""
    if ru is None or int(M) <= 1:
        _dll.openmc_rmc_set_ev_rb(c_int(1), c_int64(0), None, None)
        return
    ru = np.ascontiguousarray(ru, dtype=float)
    mode = np.ascontiguousarray(mode, dtype=np.int8)
    _dll.openmc_rmc_set_ev_rb(c_int(int(M)), c_int64(len(mode)), _dp(ru),
                              mode.ctypes.data_as(POINTER(c_int8)))


def set_completion(E_c, imp=1.0):
    """Analog completion region below E_c (0: off): flights that start below
    E_c continue through their scatterings while below E_c, are drawn imp
    times more often than their |w| (exact), and their collisions are tallied
    in aux['region_nf_comp'] instead of the expected-value tally."""
    _dll.openmc_rmc_set_completion(c_double(float(E_c)), c_double(float(imp)))


def set_twin(on, mat=-1, nuc=-1, dN=0.0, ratio_r=None, ratio_t=None):
    """Twin composition of the flights (rmc::TwinSpec): dN atoms/b-cm of
    nuclide index nuc in material index mat; ratio_r, ratio_t per bank
    particle (reference and twin weight over the flown weight)."""
    if ratio_r is None:
        _dll.openmc_rmc_set_twin(c_int(int(bool(on))), c_int32(mat), c_int(nuc), c_double(dN), None, None,
                                 c_int64(0))
        return
    rr = np.ascontiguousarray(ratio_r, dtype=np.float64)
    rt = np.ascontiguousarray(ratio_t, dtype=np.float64)
    _dll.openmc_rmc_set_twin(c_int(int(bool(on))), c_int32(mat), c_int(nuc), c_double(dN), _dp(rr), _dp(rt),
                             c_int64(len(rr)))


def twin_records(R):
    """Twin data of the last propagate_aux: per flight dtau, twin nuSigma_f
    and Sigma_a over the reference Sigma_t; the twin's EV regional tally."""
    n = c_int64()
    _dll.openmc_rmc_twin_records(byref(n), None, None, None, None, c_int64(0))
    m = n.value
    out = dict(dt=np.empty(m), pt=np.empty(m), at=np.empty(m), ev_t=np.zeros(max(R, 1)))
    _dll.openmc_rmc_twin_records(byref(n), _dp(out['dt']), _dp(out['pt']), _dp(out['at']), _dp(out['ev_t']),
                                 c_int64(R))
    out['ev_t'] = out['ev_t'][:R]
    return out


def set_twin_nucs(nucs, dNs):
    """Several twin nuclides (nuclide indices, dN atoms/b-cm), replacing the
    single nuclide of set_twin; empty lists clear."""
    nu = np.ascontiguousarray(nucs, dtype=np.int32)
    d = np.ascontiguousarray(dNs, dtype=np.float64)
    _dll.openmc_rmc_set_twin_nucs(c_int(len(nu)), nu.ctypes.data_as(POINTER(c_int)), _dp(d))


def set_responses(mat_index, nucs, kinds):
    """Responses of the regional expected-value and cone tallies: micro cross
    section of kind (0 fission, 1 absorption, 2 unity, 3 nu-fission) of each
    nuclide index, in material index mat_index (empty lists clear)."""
    nu = np.ascontiguousarray(nucs, dtype=np.int32)
    kd = np.ascontiguousarray(kinds, dtype=np.int32)
    _dll.openmc_rmc_set_responses(c_int32(int(mat_index)), c_int(len(nu)), nu.ctypes.data_as(POINTER(c_int)),
                                  kd.ctypes.data_as(POINTER(c_int)))


def set_response_materials(mat_indices):
    """Further materials that the responses set last score in (the other fuels of a lattice). A nuclide that a
    material does not hold scores zero there."""
    m = np.ascontiguousarray(mat_indices, dtype=np.int32)
    _dll.openmc_rmc_set_response_materials(c_int(len(m)), m.ctypes.data_as(POINTER(c_int32)))


def set_response_windows(elo, ehi):
    """Incident-energy windows [elo, ehi) (eV) of the responses set last, one per
    response (None: no windows)."""
    if elo is None:
        _dll.openmc_rmc_set_response_windows(c_int(0), None, None)
        return
    lo = np.ascontiguousarray(elo, dtype=float)
    hi = np.ascontiguousarray(ehi, dtype=float)
    err = _dll.openmc_rmc_set_response_windows(c_int(lo.size), _dp(lo), _dp(hi))
    if err:
        raise RuntimeError('rmc.set_response_windows: one window per response')


def responses_n():
    return int(_dll.openmc_rmc_responses_n())


def response_tallies(R):
    """Expected-value response tallies of the last propagate_aux: (ev, ev_t),
    each [R, NX] (reference and twin)."""
    NX = responses_n()
    ev, evt = np.zeros(R * NX), np.zeros(R * NX)
    _dll.openmc_rmc_response_tallies(c_int64(R * NX), _dp(ev), _dp(evt))
    return ev.reshape(R, NX), evt.reshape(R, NX)


def response_eval(mat_index, E, kT=294.0 * 8.617333262e-5):
    """Responses [n, NX] and the tally records' score cross section [n] of material
    index mat_index at energies E: macroscopic nu-fission, or the capture QOI's
    macroscopic capture when it is set (--qoi-capture)."""
    E = np.ascontiguousarray(E, dtype=float)
    NX = responses_n()
    out, nsf = np.zeros(E.size * NX), np.zeros(E.size)
    _dll.openmc_rmc_response_eval(c_int32(int(mat_index)), c_int64(E.size), _dp(E), c_double(float(np.sqrt(kT))),
                                  _dp(out), _dp(nsf))
    return out.reshape(E.size, NX), nsf


def twin_extra():
    """Twin data of the last propagate_aux: per flight, the loss per unit
    weight of the collision's outcome beyond Sigma_a / Sigma_t (kill weight
    below the cutoff, less factor - 1 of multiplying scatterings) and the
    collision nuclide (-1 if none)."""
    n = c_int64()
    _dll.openmc_rmc_twin_extra(byref(n), None, None)
    m = n.value
    out = dict(x=np.empty(m), nuc=np.empty(m, dtype=np.int32))
    _dll.openmc_rmc_twin_extra(byref(n), _dp(out['x']), out['nuc'].ctypes.data_as(POINTER(c_int)))
    return out


def set_flight_keys(keys):
    """Lineage keys of the next propagate's bank (one uint64 per particle);
    an empty array switches the keyed streams off."""
    k = np.ascontiguousarray(keys, dtype=np.uint64)
    _dll.openmc_rmc_set_flight_keys(k.ctypes.data_as(POINTER(c_uint64)), c_int64(len(k)))


def set_flight_systematic(on):
    """Parent selection of the flights: systematic (True) or multinomial."""
    _dll.openmc_rmc_set_flight_systematic(c_int(int(bool(on))))


def flight_records():
    """Per-flight records of the last propagate_aux call: parent index,
    nu Sigma_f / Sigma_t and Sigma_a / Sigma_t at the first collision (0 if
    leaked), flight energy and field region of the collision."""
    n = c_int64()
    _dll.openmc_rmc_flight_records(byref(n), None, None, None, None, None)
    m = n.value
    out = dict(parent=np.empty(m, dtype=np.int64), p=np.empty(m), a=np.empty(m), E=np.empty(m),
               region=np.empty(m, dtype=np.int64))
    _dll.openmc_rmc_flight_records(byref(n), out['parent'].ctypes.data_as(POINTER(c_int64)),
                                   _dp(out['p']), _dp(out['a']), _dp(out['E']),
                                   out['region'].ctypes.data_as(POINTER(c_int64)))
    return out


_dll.openmc_rmc_long_ray_residual.restype = c_int
_dll.openmc_rmc_long_ray_residual.errcheck = _error_handler
_dll.openmc_rmc_long_ray_get.restype = c_int


def long_ray_residual(n_rays, K, n_sites, e_edges, e_cdf, phi_cv=None, a=(1.0, 1.0), k=1.0,
                      tau_dead=30.0, dead_max=500.0, active=200.0, seed=1, slot=1, merge=1):
    """Terms T1 = K(psi_CE - psi_b) and T2 = K(psi_b - phi/4pi) of the field's
    residual, sampled on long rays (forward.cpp, long_ray_residual): n_rays
    rays, K incident energies per ray drawn stratified from the proposal
    (e_edges, e_cdf: bins and cumulative probabilities), n_sites collision
    sites per energy. phi_cv [regions, lanes]: the control band flux per unit
    volume. Returns (points dict: r, u, E, w, w1, w2, tag, term, ray, region;
    stats dict)."""
    e_edges = np.ascontiguousarray(e_edges, dtype=np.float64)
    e_cdf = np.ascontiguousarray(e_cdf, dtype=np.float64)
    pc = None if phi_cv is None else np.ascontiguousarray(phi_cv, dtype=np.float64)
    n = c_int64()
    st = np.zeros(21)
    _dll.openmc_rmc_long_ray_residual(
        c_int64(int(n_rays)), c_int(int(K)), c_int(int(n_sites)), c_double(tau_dead),
        c_double(dead_max), c_double(active), c_double(a[0]), c_double(a[1]), c_double(k),
        c_uint64(int(seed)), c_int(slot), None if pc is None else _dp(pc), c_int(e_cdf.size),
        _dp(e_edges), _dp(e_cdf), c_int(merge), byref(n), _dp(st))
    m = n.value
    out = dict(r=np.empty((m, 3)), u=np.empty((m, 3)), E=np.empty(m), w=np.empty(m), w1=np.empty(m),
               w2=np.empty(m), tag=np.empty(m, np.int32), term=np.empty(m, np.int32),
               ray=np.empty(m, np.int64), region=np.empty(m, np.int64))
    if m:
        _dll.openmc_rmc_long_ray_get(_dp(out['r']), _dp(out['u']), _dp(out['E']), _dp(out['w']),
                                     _dp(out['w1']), _dp(out['w2']),
                                     out['tag'].ctypes.data_as(POINTER(c_int32)),
                                     out['term'].ctypes.data_as(POINTER(c_int32)),
                                     out['ray'].ctypes.data_as(POINTER(c_int64)),
                                     out['region'].ctypes.data_as(POINTER(c_int64)))
        out['nuc'] = np.empty(m, np.int32)
        out['kind'] = np.empty(m, np.int32)
        out['chunk'] = np.empty(m, np.int64)
        _dll.openmc_rmc_long_ray_get_labels(out['nuc'].ctypes.data_as(POINTER(c_int32)),
                                            out['kind'].ctypes.data_as(POINTER(c_int32)),
                                            out['chunk'].ctypes.data_as(POINTER(c_int64)))
        out['pb'], out['rf'], out['lane'] = np.empty(m), np.empty(m), np.empty(m, np.int32)
        out['ui'] = np.empty((m, 3))
        _dll.openmc_rmc_long_ray_get_debug(_dp(out['pb']), _dp(out['rf']),
                                           out['lane'].ctypes.data_as(POINTER(c_int32)), _dp(out['ui']))
    else:
        out.update(nuc=np.empty(0, np.int32), kind=np.empty(0, np.int32), chunk=np.empty(0, np.int64),
                   pb=np.empty(0), rf=np.empty(0), lane=np.empty(0, np.int32), ui=np.empty((0, 3)))
    names = []
    for t in 'sf':
        names += [f'{t}_T1_sum', f'{t}_T1_abs', f'{t}_T2_sum', f'{t}_T2_abs',
                  f'{t}_sep_sum', f'{t}_sep_abs', f'{t}_shared_sum', f'{t}_shared_abs']
    stats = dict(zip(names, st[:16].tolist()))
    stats['dead_mean'] = float(st[16])
    stats['X'], stats['L'] = float(st[17]), float(st[18])
    stats['sites_drawn'] = float(st[20])
    nt = int(st[19])
    tl = dict(lane=np.empty(nt, np.int32), region=np.empty(nt, np.int64), value=np.empty(nt), pE=np.empty(nt))
    if nt:
        _dll.openmc_rmc_long_ray_get_tallies(tl['lane'].ctypes.data_as(POINTER(c_int32)),
                                             tl['region'].ctypes.data_as(POINTER(c_int64)),
                                             _dp(tl['value']), _dp(tl['pE']))
        tl['fce'], tl['fb'], tl['fr'] = np.empty(nt), np.empty(nt), np.empty(nt)
        _dll.openmc_rmc_long_ray_get_tallies2(_dp(tl['fce']), _dp(tl['fb']), _dp(tl['fr']))
        tl['ck'] = np.empty(nt)
        _dll.openmc_rmc_long_ray_get_tallies3(_dp(tl['ck']))
        for kk_ in ('E', 'm0', 'm1', 'pf'):
            tl[kk_] = np.empty(nt)
        _dll.openmc_rmc_long_ray_get_tallies4(_dp(tl['E']), _dp(tl['m0']), _dp(tl['m1']), _dp(tl['pf']))
    out['tallies'] = tl
    return out, stats


def long_ray_set_mg(sigma_t=None):
    """Multigroup lanes on the long rays: sigma_t [n_mat, G] total cross
    sections by material index and group (None: off). The rays then also sweep
    the frozen field's group emission of each tag at unit amplitude."""
    if sigma_t is None:
        _dll.openmc_rmc_long_ray_set_mg(c_int(0), c_int(0), None)
        return
    st = np.ascontiguousarray(sigma_t, dtype=np.float64)
    _dll.openmc_rmc_long_ray_set_mg(c_int(st.shape[0]), c_int(st.shape[1]), _dp(st))


def long_ray_get_mg(G=None):
    """The last long_ray_residual's per-tag CE constants at unit amplitude
    (X [2], L [2]) and, with multigroup lanes, the track integrals I [2, R, G]
    of the unit-amplitude group fluxes per tag and the scored track length
    len [R]."""
    xl = np.zeros(8)
    dims = np.zeros(2, dtype=np.int64)
    _dll.openmc_rmc_long_ray_get_mg(_dp(xl), None, None, dims.ctypes.data_as(POINTER(c_int64)))
    out = dict(X=xl[:2].copy(), L=xl[2:4].copy(),
               t1_rem_abs=xl[[4, 6]].copy(), t1_lin_abs=xl[[5, 7]].copy())
    if dims[0] > 0:
        I = np.empty(int(dims[0]))
        ln = np.empty(int(dims[1]))
        _dll.openmc_rmc_long_ray_get_mg(_dp(xl), _dp(I), _dp(ln), dims.ctypes.data_as(POINTER(c_int64)))
        R = int(dims[1])
        out['I'] = I.reshape(2, R, -1)
        out['len'] = ln
    return out


# ---------------------------------------------------------------------------
# Shaped control of the long-ray residual (linear in space, P1 in angle)
# ---------------------------------------------------------------------------

def band_set_centroids(centroids=None):
    """Reference points x_R [R, 3] about which band_sweep also tallies the
    first spatial moments and the currents of the band fluxes (None: off)."""
    c = np.ascontiguousarray(np.zeros(0) if centroids is None else centroids, dtype=np.float64).ravel()
    _dll.openmc_rmc_band_set_centroids(c_int64(c.size), _dp(c))


def band_moments():
    """(Mx, J) of the last band_sweep with centroids set: [R, bands, 3]
    each, region-integrated int psi (x - x_R) and int psi Omega (transient
    parts; the local parts' expectations vanish)."""
    n = c_int64()
    _dll.openmc_rmc_band_moments_get(byref(n), None, None)
    mx, mj = np.empty(max(n.value, 1)), np.empty(max(n.value, 1))
    _dll.openmc_rmc_band_moments_get(byref(n), _dp(mx), _dp(mj))
    R = field_n_regions()
    return mx[:n.value].reshape(R, -1, 3), mj[:n.value].reshape(R, -1, 3)


def long_ray_set_fcur(cur=None):
    """First-moment control of the fission tag's T2 on the long rays: the
    control's current density [R, NL, 3] per unit volume, at the control's
    amplitude. None clears it."""
    if cur is None:
        _dll.openmc_rmc_long_ray_set_fcur(c_int64(0), None)
        return
    j = np.ascontiguousarray(cur, dtype=np.float64).ravel()
    _dll.openmc_rmc_long_ray_set_fcur(c_int64(j.size), _dp(j))


def long_ray_set_shape(grad=None, cur=None, centroids=None):
    """Shaped control for long_ray_residual: gradient [R, NL, 3] and current
    density [R, NL, 3] of the band flux per unit volume about centroids
    [R, 3]. None clears it."""
    if grad is None:
        _dll.openmc_rmc_long_ray_set_shape(c_int64(0), None, None, c_int64(0), None)
        return
    keep = []
    g = np.ascontiguousarray(grad, dtype=np.float64).ravel()
    j = np.ascontiguousarray(cur, dtype=np.float64).ravel()
    c = np.ascontiguousarray(centroids, dtype=np.float64).ravel()
    _dll.openmc_rmc_long_ray_set_shape(c_int64(g.size), _dp(g), _dp(j), c_int64(c.size), _dp(c))


def collide_states(x, E, u, tag, k=1.0, seed=1):
    """One collision of each incident state (x [n, 3], E [n], u [n, 3], tag
    [n]: 0 scattering production, 1 fission / k) with OpenMC's routines:
    (production [n], E_out [n], u_out [n, 3]); production 0 marks no
    emission."""
    x = np.ascontiguousarray(x, dtype=np.float64)
    E = np.ascontiguousarray(E, dtype=np.float64)
    u = np.ascontiguousarray(u, dtype=np.float64)
    tag = np.ascontiguousarray(tag, dtype=np.int32)
    n = E.size
    prod, Eo, uo = np.empty(n), np.empty(n), np.empty(3 * n)
    _dll.openmc_rmc_collide_states(c_int64(n), _dp(x), _dp(E), _dp(u),
                                   tag.ctypes.data_as(POINTER(c_int32)), c_double(k),
                                   c_uint64(int(seed)), _dp(prod), _dp(Eo), _dp(uo))
    return prod, Eo, uo.reshape(n, 3)


def two_collision_set_labels(y_image=None):
    """Per-candidate image labels for the next two_collision_sums_g call:
    the unfolded end point [n, 3] of each candidate's own second flight
    (its parent's start plus path times direction). None clears them."""
    if y_image is None:
        _dll.openmc_rmc_two_collision_set_labels(c_int64(0), None)
        return
    y = np.ascontiguousarray(y_image, dtype=np.float64).ravel()
    _dll.openmc_rmc_two_collision_set_labels(c_int64(y.size), _dp(y))


def long_ray_set_lanes(chunk_len=0.0, site_seed=0):
    """Keep the lanes of the next long_ray_residual calls as exact-cancellation
    records, in chunks of about chunk_len cm (0: off); the previous call's
    lanes move to slot 1. site_seed != 0 draws the sites and outgoing states
    from that stream (the lanes stay those of `seed`)."""
    _dll.openmc_rmc_long_ray_set_lanes(c_double(chunk_len), c_uint64(int(site_seed)))


CHANNEL_ELASTIC = 0


def lane_chunks(slot=0):
    """Chunks of the kept lanes: dict E [n], x [n, 3] (start), region [n],
    len [n]."""
    n = c_int64()
    _dll.openmc_rmc_lane_chunks(c_int(slot), byref(n), None, None, None, None)
    m = n.value
    out = dict(E=np.empty(m), x=np.empty((m, 3)), region=np.empty(m, np.int64), len=np.empty(m))
    if m:
        _dll.openmc_rmc_lane_chunks(c_int(slot), byref(n), _dp(out['E']), _dp(out['x']),
                                    out['region'].ctypes.data_as(POINTER(c_int64)), _dp(out['len']))
    return out


def lane_sums(y, E2, u2, nuc1, nuc2, region, offset, member, slot, d_max, E_min=1e-5,
              y_image=None):
    """Grouped lane sums for elastic children of lane points: num, den over
    the chunks member[offset[c]:offset[c+1]] of lane store slot (see
    rmc::lane_group_sums). y_image: per-candidate image labels."""
    f = lambda a, t: np.ascontiguousarray(a, dtype=t)
    y = f(y, np.float64).reshape(-1, 3)
    n = len(y)
    offset = f(offset, np.int64)
    member = f(member, np.int64)
    # candidates ordered by their member list (the kernel keeps one group's
    # chunk paths), results returned in the caller's order
    cnt = np.diff(offset)
    first = np.where(cnt > 0, member[np.minimum(offset[:-1], max(len(member) - 1, 0))], -1) if n else np.zeros(0, np.int64)
    perm = np.lexsort((cnt, first)) if n else np.zeros(0, np.int64)
    if n and not np.all(perm == np.arange(n)):
        cp = cnt[perm]
        new_off = np.concatenate([[0], np.cumsum(cp)]).astype(np.int64)
        idx = np.repeat(offset[:-1][perm], cp) + (np.arange(new_off[-1]) - np.repeat(new_off[:-1], cp))
        member = member[idx]
        offset = new_off
        y, E2, u2 = y[perm], np.asarray(E2)[perm], np.asarray(u2).reshape(-1, 3)[perm]
        nuc1, nuc2, region = np.asarray(nuc1)[perm], np.asarray(nuc2)[perm], np.asarray(region)[perm]
        if y_image is not None:
            y_image = np.asarray(y_image).reshape(-1, 3)[perm]
    num, den = np.zeros(n), np.zeros(n)
    two_collision_set_labels(y_image)
    try:
        _dll.openmc_rmc_lane_sums(
            c_int64(n), _dp(y), _dp(f(E2, np.float64)), _dp(f(u2, np.float64).reshape(-1, 3)),
            f(nuc1, np.int32).ctypes.data_as(POINTER(c_int32)),
            f(nuc2, np.int32).ctypes.data_as(POINTER(c_int32)),
            f(region, np.int64).ctypes.data_as(POINTER(c_int64)),
            f(offset, np.int64).ctypes.data_as(POINTER(c_int64)),
            f(member, np.int64).ctypes.data_as(POINTER(c_int64)),
            c_int(slot), c_double(d_max), c_double(E_min), _dp(num), _dp(den))
    finally:
        two_collision_set_labels(None)
    if n and not np.all(perm == np.arange(n)):
        out_n, out_d = np.empty(n), np.empty(n)
        out_n[perm], out_d[perm] = num, den
        return out_n, out_d
    return num, den


def band_ray_t2(n_rays, n_sites, phi_cv, a=(1.0, 1.0), k=1.0, n_sample=0, tau_dead=30.0,
                dead_max=500.0, active=200.0, seed=1, slot=1):
    """T2 = K(psi_b - phi/4pi) sampled on long rays carrying every band (or
    n_sample per group), and the same rays' band-flux tally (rmc::band_ray_t2).
    Returns (points dict as long_ray_residual's, Phi [R, NL] region-integrated,
    info dict with the dead length and T2 sums)."""
    pc = np.ascontiguousarray(phi_cv, dtype=np.float64)
    n = c_int64()
    st = np.zeros(16)
    dead = c_double()
    _dll.openmc_rmc_band_ray_t2(c_int64(int(n_rays)), c_int(int(n_sites)), c_int(int(n_sample)),
                                c_double(tau_dead), c_double(dead_max), c_double(active),
                                c_double(a[0]), c_double(a[1]), c_double(k), c_uint64(int(seed)),
                                c_int(slot), _dp(pc), byref(n), _dp(st), byref(dead))
    m = n.value
    out = dict(r=np.empty((m, 3)), u=np.empty((m, 3)), E=np.empty(m), w=np.empty(m), w1=np.empty(m),
               w2=np.empty(m), tag=np.empty(m, np.int32), term=np.empty(m, np.int32),
               ray=np.empty(m, np.int64), region=np.empty(m, np.int64))
    if m:
        _dll.openmc_rmc_long_ray_get(_dp(out['r']), _dp(out['u']), _dp(out['E']), _dp(out['w']),
                                     _dp(out['w1']), _dp(out['w2']),
                                     out['tag'].ctypes.data_as(POINTER(c_int32)),
                                     out['term'].ctypes.data_as(POINTER(c_int32)),
                                     out['ray'].ctypes.data_as(POINTER(c_int64)),
                                     out['region'].ctypes.data_as(POINTER(c_int64)))
    nphi = c_int64()
    _dll.openmc_rmc_band_ray_t2_phi(byref(nphi), None)
    phi = np.empty(max(nphi.value, 1))
    _dll.openmc_rmc_band_ray_t2_phi(byref(nphi), _dp(phi))
    R = field_n_regions()
    info = dict(dead=dead.value, s_T2_sum=st[2], s_T2_abs=st[3], f_T2_sum=st[10], f_T2_abs=st[11])
    return out, phi[:nphi.value].reshape(R, -1), info


def band_ray_t2p(n_rays, n_sites, phi_cv, a=(1.0, 1.0), k=1.0, pair=0, h=None, h_order=-1, h_tally=-1,
                 h_coef=None, tau_dead=30.0, dead_max=500.0, active=200.0, seed=1, slot=1):
    """T2 on all-band rays with paired orientations (pair 1: paired at a
    common outgoing state; 2: both orientations unpaired) and a fine
    subcell x spherical-harmonic control (rmc::band_ray_t2p). h: dict
    pitch, ngx, ngy, map [R, ngx, ngy] int64 (subcell or -1), ncell,
    nclass, lane_class [NL] int32. h_coef [ncell, nclass, (h_order+1)^2]:
    control phi_k/4pi sqrt(4pi) sum_a b_a Y_a (b_0 = 1 alone is flat). Returns (points,
    moments [ncell, NL, (h_tally+1)^2] of the scored tracks or None, info)."""
    pc = np.ascontiguousarray(phi_cv, dtype=np.float64)
    hm = np.ascontiguousarray(h['map'], dtype=np.int64) if h else None
    hc = np.ascontiguousarray(h_coef, dtype=np.float64) if h_coef is not None else None
    hcl = np.ascontiguousarray(h['lane_class'], dtype=np.int32) if h else None
    n = c_int64()
    st = np.zeros(16)
    dead = c_double()
    _dll.openmc_rmc_band_ray_t2p(c_int64(int(n_rays)), c_int(int(n_sites)), c_double(tau_dead),
                                 c_double(dead_max), c_double(active), c_double(a[0]), c_double(a[1]),
                                 c_double(k), c_uint64(int(seed)), c_int(slot), _dp(pc), c_int(int(pair)),
                                 c_int(int(h_order)), c_int(int(h_tally)),
                                 c_double(h['pitch'] if h else 0.0), c_int(h['ngx'] if h else 0),
                                 c_int(h['ngy'] if h else 0), c_int64(h['ncell'] if h else 0),
                                 hm.ctypes.data_as(POINTER(c_int64)) if hm is not None else None,
                                 c_int(h['nclass'] if h else 0),
                                 hcl.ctypes.data_as(POINTER(c_int32)) if hcl is not None else None,
                                 _dp(hc) if hc is not None else None, byref(n), _dp(st), byref(dead))
    m = n.value
    out = dict(r=np.empty((m, 3)), u=np.empty((m, 3)), E=np.empty(m), w=np.empty(m), w1=np.empty(m),
               w2=np.empty(m), tag=np.empty(m, np.int32), term=np.empty(m, np.int32),
               ray=np.empty(m, np.int64), region=np.empty(m, np.int64))
    if m:
        _dll.openmc_rmc_long_ray_get(_dp(out['r']), _dp(out['u']), _dp(out['E']), _dp(out['w']),
                                     _dp(out['w1']), _dp(out['w2']),
                                     out['tag'].ctypes.data_as(POINTER(c_int32)),
                                     out['term'].ctypes.data_as(POINTER(c_int32)),
                                     out['ray'].ctypes.data_as(POINTER(c_int64)),
                                     out['region'].ctypes.data_as(POINTER(c_int64)))
    nh = c_int64()
    _dll.openmc_rmc_band_ray_t2p_h(byref(nh), None)
    H = None
    if nh.value:
        H = np.empty(nh.value)
        _dll.openmc_rmc_band_ray_t2p_h(byref(nh), _dp(H))
        nc = h['ncell']
        h['last_track'] = H[-nc:].copy()
        H = H[:-nc].reshape(nc, h['nclass'], (h_tally + 1) ** 2)
    info = dict(dead=dead.value, s_T2_sum=st[2], s_T2_abs=st[3], f_T2_sum=st[10], f_T2_abs=st[11])
    return out, H, info


def transient_diag(mode, n_rays=0, phi_cv=None, n_dir=4, seed=1, reset=False):
    """Transient diagnostic (rmc::band_transient_diag): mode 1 pools entry
    fluxes, mode 2 measures, mode 0 only returns the accumulators [32]."""
    pc = np.ascontiguousarray(phi_cv, dtype=np.float64) if phi_cv is not None else None
    acc = np.zeros(32)
    _dll.openmc_rmc_transient_diag(c_int(int(reset)), c_int(int(mode)), c_int64(int(n_rays)), c_int(int(n_dir)),
                                   c_uint64(int(seed)), _dp(pc) if pc is not None else None, _dp(acc))
    return acc


def band_pair_diag(on=None):
    """Paired-orientation diagnostic of band_ray_t2: on=True/False resets and
    switches it (rays then trace both dead zones and skip sampling); on=None
    returns [n_mat, 4] (sep_s, pair_s, sep_f, pair_f) accumulated so far."""
    n = c_int64()
    flag = -1 if on is None else int(bool(on))
    _dll.openmc_rmc_band_pair_diag(c_int(flag), byref(n), None)
    out = np.zeros(max(n.value, 1))
    _dll.openmc_rmc_band_pair_diag(c_int(-1), byref(n), _dp(out))
    return out[:n.value].reshape(-1, 4)


def long_ray_set_t1_only(on=True):
    """long_ray_residual samples T1 only (w2 = 0): T2 is sampled elsewhere."""
    _dll.openmc_rmc_long_ray_set_t1_only(c_int(1 if on else 0))


def lane_dump(slot=0):
    """Segments [n, 15] (p, u, len, mat, sce, qce, pce, sb, qb, pb, ref) and
    chunks (ints [m, 5]: a, b, ray, k, merge; doubles [m, 4]: E, c, gk, len)
    of the kept lanes."""
    ns, nc = c_int64(), c_int64()
    _dll.openmc_rmc_lane_dump(c_int(slot), byref(ns), byref(nc), None, None, None)
    seg = np.empty((max(ns.value, 1), 15))
    ci = np.empty((max(nc.value, 1), 5), np.int64)
    cd = np.empty((max(nc.value, 1), 4))
    _dll.openmc_rmc_lane_dump(c_int(slot), byref(ns), byref(nc), _dp(seg),
                              ci.ctypes.data_as(POINTER(c_int64)), _dp(cd))
    return seg[:ns.value], ci[:nc.value], cd[:nc.value]


def backward_quadrature_diag(n_z, Ms, depths, phi_cv, e_edges, e_cdf, a=(1.0, 1.0), tau_dead=30.0,
                             dead_max=500.0, seed=1, slot=1, iid=False, fast=False, rr_tau=4.0, rr_p=0.5):
    """Common-outgoing-state diagnostic of the elastic residual terms
    (forward.cpp, backward_quadrature_diag). Returns, per M in Ms, the mean
    over outgoing states of |T1|/p, |T2|/p, |T1 + T2|/p, (T1 + T2)/p and, per
    depth, the remainder |R_d|/p and add-back |A_d|/p of the truncated
    control: a dict of arrays indexed like Ms (and depths)."""
    Ms = np.ascontiguousarray(Ms, dtype=np.int32)
    depths = np.ascontiguousarray(depths, dtype=np.float64)
    e_edges = np.ascontiguousarray(e_edges, dtype=np.float64)
    e_cdf = np.ascontiguousarray(e_cdf, dtype=np.float64)
    pc = np.ascontiguousarray(phi_cv, dtype=np.float64)
    stride = 4 + 2 * depths.size
    acc = np.zeros(Ms.size * stride)
    tt = np.zeros(1)
    _dll.openmc_rmc_backward_quadrature_diag2(
        c_int64(int(n_z)), c_int(Ms.size), Ms.ctypes.data_as(POINTER(c_int32)), c_int(depths.size),
        _dp(depths), c_double(tau_dead), c_double(dead_max), c_double(a[0]), c_double(a[1]), _dp(pc),
        c_int(e_cdf.size), _dp(e_edges), _dp(e_cdf), c_uint64(int(seed)), c_int(slot), c_int(int(iid)),
        c_int(int(fast)), c_double(rr_tau), c_double(rr_p), _dp(acc), _dp(tt))
    A = acc.reshape(Ms.size, stride)
    return dict(M=Ms, T1=A[:, 0], T2=A[:, 1], T12=A[:, 2], T12_net=A[:, 3],
                rem=A[:, 4::2], add=A[:, 5::2], depths=depths, time=float(tt[0]))


_hybrid_state = [0.0, False, 0.0, False]


def set_hybrid(d_ray=0.0, t1_ray=False, d_back=None, t1_back=None):
    """Hybrid forward control: long rays subtract the depth-d band control
    (and, with t1, its tangent-linear CE correction) at scattering sites;
    backward_residual_s with d_back > 0 returns their add-back."""
    _hybrid_state[:] = [float(d_ray), bool(t1_ray),
                        float(d_ray if d_back is None else d_back),
                        bool(t1_ray if t1_back is None else t1_back)]
    _dll.openmc_rmc_set_hybrid(c_double(_hybrid_state[0]), c_int(int(_hybrid_state[1])),
                               c_double(0.0), c_int(0))


def set_mu_is(J):
    """Backward estimators: incident cosines importance-sampled from the
    elastic kernel on J cosine bins (0: stratified uniform)."""
    _dll.openmc_rmc_set_mu_is(c_int(int(J)))


def long_ray_lanes():
    """Energy and total site mass M of every lane of the last long_ray_residual."""
    n = c_int64()
    _dll.openmc_rmc_long_ray_lanes(byref(n), None, None)
    E, M = np.empty(n.value), np.empty(n.value)
    _dll.openmc_rmc_long_ray_lanes(byref(n), _dp(E), _dp(M))
    return E, M


def set_site_expo(on):
    """Long rays: site positions within a segment from the exponential
    mixture of the site-density integrand (True) or uniform (False)."""
    _dll.openmc_rmc_set_site_expo(c_int(int(bool(on))))


def set_site_res(on, eps=0.05):
    """Long rays: site density proportional to a bound on the residual
    integrand |psi_CE - psi_b| + |psi_b - phi| (plus eps times the flux
    bound) instead of to the flux."""
    _dll.openmc_rmc_set_site_res(c_int(int(bool(on))), c_double(float(eps)))


def set_site_wref(w, nmax=16):
    """Long rays: lanes whose site-weight bound C0 M / (p_E n_sites) exceeds
    w get ceil(bound / w) times the sites (at most nmax times); 0: off."""
    _dll.openmc_rmc_set_site_wref(c_double(float(w)), c_int(int(nmax)))


def set_split_w(w):
    """Long rays: a site point of |weight| above w emits ceil(|w_point| / w)
    independent outgoing draws, each of weight w_point / n (0: one draw)."""
    _dll.openmc_rmc_set_split_w(c_double(float(w)))


def set_carve(on):
    """Carve-out backward mode for the long rays' scattering sites."""
    _dll.openmc_rmc_set_carve(c_int(int(bool(on))))


def set_hybrid_skip(material=-1, E_lo=0.0, E_hi=0.0):
    """No hybrid control at sites of this material with lane energy in
    [E_lo, E_hi) (rays and add-back alike)."""
    _dll.openmc_rmc_set_hybrid_skip(c_int(int(material)), c_double(E_lo), c_double(E_hi))


def incident_nearpart(x, u, E, phi_cv, M=8, reflect=False, a=(1.0, 1.0), seed=1, slot=1, chord_alpha=-1.0):
    """Incident-first near part of the hybrid control (see forward.h):
    per state 14 values (E', Omega', S, A, mean A over M rotations, kappa,
    kappa_R, E2, Sigma_el(E), Sigma_el(E2), mean A over the reflected
    rotations, valid). The depth and tangent-linear switch come from
    set_hybrid."""
    x = np.ascontiguousarray(x, dtype=np.float64)
    u = np.ascontiguousarray(u, dtype=np.float64)
    E = np.ascontiguousarray(E, dtype=np.float64)
    n = len(E)
    phi = np.ascontiguousarray(phi_cv, dtype=np.float64)
    out = np.zeros(19 * max(n, 1))
    h = _hybrid_state
    _dll.openmc_rmc_set_hybrid(c_double(h[0]), c_int(int(h[1])), c_double(h[2]), c_int(int(h[3])))
    _dll.openmc_rmc_incident_nearpart(c_int64(n), _dp(x), _dp(u), _dp(E), c_int(int(M)), c_int(int(bool(reflect))),
                                      c_double(a[0]), c_double(a[1]), _dp(phi), c_uint64(int(seed)), c_int(slot),
                                      c_double(float(chord_alpha)), _dp(out))
    _dll.openmc_rmc_set_hybrid(c_double(h[0]), c_int(int(h[1])), c_double(0.0), c_int(0))
    return out[:19 * n].reshape(n, 19)


_line_opts = [None]


def set_line_options(n=-1, count=None, rot=None, want_var=False):
    """Per-state options of the next backward_residual_s call with n states
    (n = -1 clears them): line counts count [n] (int), rotation uniforms of
    the stratified line set rot [n, 3], and, with want_var, an array that
    receives the per-state estimate of the line mean's variance (returned)."""
    if n < 0:
        _line_opts[0] = None
        _dll.openmc_rmc_set_line_options(c_int64(-1), None, None, None)
        return None
    cnt = None if count is None else np.ascontiguousarray(count, dtype=np.int32)
    rt = None if rot is None else np.ascontiguousarray(rot, dtype=np.float64).reshape(-1)
    var = np.zeros(n) if want_var else None
    _line_opts[0] = (cnt, rt, var)    # kept alive for the C++ pointers
    _dll.openmc_rmc_set_line_options(c_int64(n), None if cnt is None else cnt.ctypes.data_as(POINTER(c_int)),
                                     None if rt is None else _dp(rt), None if var is None else _dp(var))
    return var


def backward_residual_s(x, u, E, phi_cv, M=16, J=64, a=(1.0, 1.0), b_s=1.0, rr_tau=2.0, rr_p=0.5,
                        seed=1, slot=1, hybrid=False):
    """Backward estimate of the scattering residual at outgoing states
    (forward.cpp, backward_residual_s). Returns [n, 4]: r_s, the traced
    part, the control's add-back, and -b_s Q_s."""
    x = np.ascontiguousarray(x, dtype=np.float64)
    u = np.ascontiguousarray(u, dtype=np.float64)
    E = np.ascontiguousarray(E, dtype=np.float64)
    pc = np.ascontiguousarray(phi_cv, dtype=np.float64)
    n = E.size
    out = np.zeros(4 * n)
    h = _hybrid_state
    _dll.openmc_rmc_set_hybrid(c_double(h[0]), c_int(int(h[1])), c_double(h[2] if hybrid else 0.0),
                               c_int(int(h[3]) if hybrid else 0))
    _dll.openmc_rmc_backward_residual_s(c_int64(n), _dp(x), _dp(u), _dp(E), c_int(M), c_int(J),
                                        c_double(a[0]), c_double(a[1]), c_double(b_s), _dp(pc),
                                        c_double(rr_tau), c_double(rr_p), c_uint64(int(seed)),
                                        c_int(slot), _dp(out))
    _dll.openmc_rmc_set_hybrid(c_double(h[0]), c_int(int(h[1])), c_double(0.0), c_int(0))
    return out.reshape(n, 4)


def path_table_build(nx, ny, nphi, dmax2, box, z=0.0):
    """Tabulate the ordered paths of an axially invariant geometry on nx x ny
    position bins over box = (x0, x1, y0, y1) and nphi azimuth bins, each to
    the projected length dmax2 (path_table.h). Returns path_table_info()."""
    _dll.openmc_rmc_path_table_build(c_int(nx), c_int(ny), c_int(nphi), c_double(dmax2),
                                     c_double(box[0]), c_double(box[1]), c_double(box[2]),
                                     c_double(box[3]), c_double(z))
    return path_table_info()


def path_table_set(on):
    """Use the tabulated paths for the hybrid control (rays and add-back)."""
    _dll.openmc_rmc_path_table_set(c_int(int(bool(on))))


def path_table_info():
    out = np.zeros(5)
    _dll.openmc_rmc_path_table_info(out.ctypes.data_as(POINTER(c_double)))
    return dict(n_paths=int(out[0]), n_segments=int(out[1]), build_time=float(out[2]),
                on=bool(out[3]), dmax2=float(out[4]))


for _name in ('openmc_rmc_path_table_build', 'openmc_rmc_path_table_set', 'openmc_rmc_path_table_info'):
    _fn = getattr(_dll, _name)
    _fn.restype, _fn.errcheck = c_int, _error_handler


def flight_expect(bank, k, h, edges, J=4, rr_tau=2.0, rr_p=0.6, seed=1):
    """Expected-value pass of the importance control (FlightPropagator::expect):
    per site of bank (unit weight) the expected collision-estimated production
    P and absorption A of one flight, unbiased estimates of the expected
    importance of its scattering (Ks) and fission (Kf) children under
    h[region, group], and h at the site. Returns an (n, 5) array."""
    h = np.ascontiguousarray(h, dtype=np.float64)
    edges = np.ascontiguousarray(edges, dtype=np.float64)
    G = h.shape[1]
    out = np.zeros((len(bank), 5))
    _dll.openmc_rmc_flight_expect(c_int32(bank.handle), c_double(k), _dp(h), c_int(G), _dp(edges),
                                  c_int(int(J)), c_double(rr_tau), c_double(rr_p), c_uint64(int(seed)),
                                  _dp(out))
    return out


_dll.openmc_rmc_flight_expect.restype = c_int
_dll.openmc_rmc_flight_expect.errcheck = _error_handler


def vr_trace_set(qdag, st, H, edges, tau_max=12.0):
    """Traced trial importance data (patch 0097): qdag [R, G], st [n_model_materials, G],
    H [R, G], edges [G + 1] ascending."""
    q = np.ascontiguousarray(qdag, dtype=np.float64)
    t = np.ascontiguousarray(st, dtype=np.float64)
    h = np.ascontiguousarray(H, dtype=np.float64)
    e = np.ascontiguousarray(edges, dtype=np.float64)
    _dll.openmc_rmc_vr_trace_set(c_int64(q.shape[0]), c_int(q.shape[1]), _dp(q), c_int(t.shape[0]), _dp(t),
                                 _dp(h), _dp(e), c_double(float(tau_max)))


def vr_trace_u(r, u, E):
    """Traced trial importance u(z) at states (r [n, 3], u [n, 3], E [n])."""
    r = np.ascontiguousarray(r, dtype=np.float64)
    u = np.ascontiguousarray(u, dtype=np.float64)
    E = np.ascontiguousarray(E, dtype=np.float64)
    out = np.zeros(len(E))
    _dll.openmc_rmc_vr_trace_u(c_int64(len(E)), _dp(r), _dp(u), _dp(E), _dp(out))
    return out


def flight_expect_trace(bank, k, M=2, J=2, seed=1):
    """(u(z), estimate of the children's expected traced importance) per site of bank."""
    n = len(bank)
    ou, oe = np.zeros(n), np.zeros(n)
    _dll.openmc_rmc_flight_expect_trace(c_int32(bank.handle), c_double(k), c_int(int(M)), c_int(int(J)),
                                        c_uint64(int(seed)), _dp(ou), _dp(oe))
    return ou, oe


def set_expect_mode(p1=False, tally='nu_fission'):
    """Mode of flight_expect_multi: p1 reads the table's columns in blocks of
    four (u0, u1x, u1y, u1z) evaluated on each child's direction; tally
    'nu_fission' or 'capture' (absorption less fission) for the flight tally."""
    _dll.openmc_rmc_set_expect_mode(c_int(int(bool(p1))),
                                    c_int({'nu_fission': 0, 'capture': 1, 'both': 2}[tally]))


_dll.openmc_rmc_set_expect_mode.restype = c_int


def flight_expect_multi(bank, k, h, edges, J=4, rr_tau=2.0, rr_p=0.6, seed=1, qmap=None, p1=False, tally='nu_fission'):
    """Expected importance of the children of one flight per site of bank (unit
    weight) under a C-column table h[region, group, C] (FlightPropagator::
    expect_multi). Returns an (n, C) array; with qmap (fuel index per field
    region, -1 elsewhere), also the (n, Q) expected collision-estimated
    nu-fission of the flight per fuel region."""
    h = np.ascontiguousarray(h, dtype=np.float64)
    edges = np.ascontiguousarray(edges, dtype=np.float64)
    G, C = h.shape[1], h.shape[2]
    set_expect_mode(p1, tally)
    out = np.zeros((len(bank), C // 4 if p1 else C))
    if qmap is not None:
        qm = np.ascontiguousarray(qmap, dtype=np.int32)
        Q = int(qm.max()) + 1
        ot = np.zeros((len(bank), 2 * Q if tally == 'both' else Q))
        qp, op = qm.ctypes.data_as(POINTER(c_int32)), _dp(ot)
    else:
        Q, ot, qp, op = 0, None, None, None
    _dll.openmc_rmc_flight_expect_multi(c_int32(bank.handle), c_double(k), _dp(h), c_int(G), c_int(C), _dp(edges),
                                        c_int(int(J)), c_double(rr_tau), c_double(rr_p), c_uint64(int(seed)),
                                        _dp(out), qp, c_int(Q), op)
    return out if ot is None else (out, ot)


_dll.openmc_rmc_flight_expect_multi.restype = c_int
_dll.openmc_rmc_flight_expect_multi.errcheck = _error_handler


def long_ray_set_mg_stride(stride=1):
    """Carry the multigroup lanes on every stride-th long ray only (their
    track integrals are normalized by the scored length, so any stride is
    consistent)."""
    _dll.openmc_rmc_long_ray_set_mg_stride(c_int(max(1, int(stride))))


def long_ray_set_pair(on=True):
    """Paired long rays: trace dead + active + dead once and sweep the shared
    active section in both directions (each direction at half weight)."""
    _dll.openmc_rmc_long_ray_set_pair(c_int(int(bool(on))))


def prof_get():
    """Coarse kernel profile (RMC_PROF=1): seconds and call counts per slot."""
    out = np.zeros(32)
    _dll.openmc_rmc_prof_get(out.ctypes.data_as(POINTER(c_double)))
    return out[:16], out[16:]


def prof_reset():
    _dll.openmc_rmc_prof_reset()


def long_ray_set_qoi_k(k):
    """Tally-only energies per long ray for the pins' difference term."""
    _dll.openmc_rmc_long_ray_set_qoi_k(c_int(int(k)))


def resolve_current_on(on, moment2=False):
    """Tally the current (first angular moment) in resolve_sweep, and with
    moment2 also the traceless second moment (components xx, yy, xy, xz, yz
    of int (Omega Omega - I/3) psi)."""
    _dll.openmc_rmc_resolve_current_on(c_int(2 if (on and moment2) else int(bool(on))))


def resolve_current(moment2_components=None):
    """Current of the last resolve_sweep with resolve_current_on(True):
    array [3, R * NL] (components x, y, z; same scale as Phi); with
    moment2_components=8 the current and the traceless second moment."""
    _dll.openmc_rmc_resolve_current_size.restype = c_int64
    n = int(_dll.openmc_rmc_resolve_current_size())
    a = np.zeros(n)
    if n:
        _dll.openmc_rmc_resolve_current_get(a.ctypes.data_as(POINTER(c_double)))
    return a.reshape(3, -1) if moment2_components is None else a.reshape(moment2_components, -1)


def long_ray_set_qoi_cdf(cdf):
    """Cumulative proposal of the tally-only energies over the rays' fine bins
    (len = number of fine bins); None or empty restores the rays' proposal."""
    a = np.ascontiguousarray(np.asarray(cdf if cdf is not None else [], float))
    _dll.openmc_rmc_long_ray_set_qoi_cdf(a.ctypes.data_as(POINTER(c_double)), c_int(a.size))


def long_ray_set_qoi_fissile(on):
    """Tally-only records only in regions with nu-fission (the others
    contribute zero to the difference term; saves their memory)."""
    _dll.openmc_rmc_long_ray_set_qoi_fissile(c_int(int(bool(on))))


_dll.openmc_rmc_bellman.restype = c_int
_dll.openmc_rmc_bellman.errcheck = _error_handler


def bellman(bank, n, k, seed, out, edges, region_q, Q, Vf=None, U=None, tau_max=6.0,
            m_extra=4, control=True, learn=True):
    """Analog histories with the martingale control (see flight.h). Returns
    dict raw, ctl [Q], kst [5], stats [7], and with learn the return sums
    sum_f, sum_u [R, NE, Q] and counts cnt_f, cnt_u [R, NE]."""
    edges = np.ascontiguousarray(edges, float)
    rq = np.ascontiguousarray(region_q, np.int32)
    R, NE = rq.size, edges.size - 1
    C = R * NE * Q
    if control:
        Vf = np.ascontiguousarray(Vf, float).ravel()
        U = np.ascontiguousarray(U, float).ravel()
        assert Vf.size == C and U.size == C
    else:
        Vf = U = np.zeros(1)
    raw, ctl, kst, stats = np.zeros(Q), np.zeros(Q), np.zeros(7), np.zeros(7)
    if learn:
        sf, su, cf, cu = np.zeros(C), np.zeros(C), np.zeros(R * NE), np.zeros(R * NE)
    else:
        sf = su = cf = cu = np.zeros(1)
    _dll.openmc_rmc_bellman(c_int32(bank.handle), c_int64(int(n)), c_double(k), c_uint64(int(seed)),
                            c_int32(out.handle), c_int(Q), c_int(R), c_int(NE), _dp(edges),
                            rq.ctypes.data_as(POINTER(c_int32)), _dp(Vf), _dp(U), c_double(tau_max),
                            c_int(m_extra), c_int(int(control)), c_int(int(learn)), _dp(raw), _dp(ctl),
                            _dp(kst), _dp(sf), _dp(su), _dp(cf), _dp(cu), _dp(stats))
    res = dict(raw=raw, ctl=ctl, kst=kst, stats=stats)
    if learn:
        res.update(sum_f=sf.reshape(R, NE, Q), sum_u=su.reshape(R, NE, Q),
                   cnt_f=cf.reshape(R, NE), cnt_u=cu.reshape(R, NE))
    return res


def bellman_gate(lo=0.0, hi=1e300, dir_mode=False):
    """Collisions controlled by bellman() only for incident E in [lo, hi);
    dir_mode: pre-flight values are the exact (direction-resolved) flight
    expectations, by one trace per extra scattering outcome."""
    _dll.openmc_rmc_bellman_gate(c_double(lo), c_double(hi), c_int(int(bool(dir_mode))))


def bellman_dump(h_raw=None, h_ctl=None):
    """Per-history score arrays [n, Q] filled by the next bellman() calls
    (None to stop). The arrays must stay alive while set."""
    _dll.openmc_rmc_bellman_dump(None if h_raw is None else _dp(h_raw), None if h_ctl is None else _dp(h_ctl))


# ---------------------------------------------------------------------------
# cone correction of the control (cone.h)

def cone_build(fuel_mat, R, lam, E_lo, E_hi, NE, nr, nz, nps, nphi, nwin_heavy, nwin_light,
               fine_edges, qf, pb, reg_fuel, region_w, sqrtkT, density_mult=1.0):
    fe = np.ascontiguousarray(fine_edges, float)
    qf = np.ascontiguousarray(qf, float)
    pb = np.ascontiguousarray(pb, float)
    rf = np.ascontiguousarray(reg_fuel, np.int32)
    rw = np.ascontiguousarray(region_w, float)
    _dll.openmc_rmc_cone_build(c_int32(int(fuel_mat)), c_double(R), c_double(lam), c_double(E_lo), c_double(E_hi),
                               c_int(NE), c_int(nr), c_int(nz), c_int(nps), c_int(nphi), c_int(nwin_heavy),
                               c_int(nwin_light), _dp(fe), c_int(fe.size - 1), _dp(qf), _dp(pb),
                               rf.ctypes.data_as(POINTER(c_int32)), c_int64(rf.size), _dp(rw),
                               c_int(rw.shape[0]), c_double(sqrtkT), c_double(density_mult))


def cone_set(on, lam=1.0):
    _dll.openmc_rmc_cone_set(c_int(int(bool(on))), c_double(lam))


def cone_eval(x, u, E):
    x = np.ascontiguousarray(x, float); u = np.ascontiguousarray(u, float); E = np.ascontiguousarray(E, float)
    out = np.zeros(E.size)
    _dll.openmc_rmc_cone_eval(c_int64(E.size), _dp(x), _dp(u), _dp(E), _dp(out))
    return out


def cone_first_flight(n, seed=1, zh=1.0, tau_max=12.0):
    """First-flight CE rates of the cone correction per unit a_s:
    (X nu-fission, L absorption, R_r nu-fission by field region)."""
    R = field_n_regions()
    NX = int(_dll.openmc_rmc_responses_n())
    out = np.zeros(2 + R + R * NX)
    _dll.openmc_rmc_cone_first_flight(c_int64(int(n)), c_uint64(int(seed)), c_double(zh), c_double(tau_max), _dp(out))
    if NX > 0:
        # responses set: the regional response rates [R, NX] are cone_first_flight.last_rx
        cone_first_flight.last_rx = out[2 + R:].reshape(R, NX)
    return out[0], out[1], out[2:2 + R]

def cone_p1_set(q1=None, edges=None, V=None, lam=1.0, q2=None):
    """Set (or clear, q1=None) the first-moment part of the control's
    correction: q1 [3, R, nb] region-integrated first-moment emission per
    bin of edges [nb + 1], V [R] region volumes, scale lam; q2 [5, R, nb]
    (xx, yy, xy, xz, yz of the traceless second-moment emission) adds the
    second-moment part."""
    if q1 is None:
        _dll.openmc_rmc_cone_p1_set(c_int(0), c_int64(0), c_int(0), None, None, None, c_double(1.0), None)
        return
    q1 = np.ascontiguousarray(q1, float)
    edges = np.ascontiguousarray(edges, float)
    V = np.ascontiguousarray(V, float)
    assert q1.shape[0] == 3 and q1.shape[2] == edges.size - 1 and V.size == q1.shape[1]
    q2p = None
    if q2 is not None:
        q2 = np.ascontiguousarray(q2, float)
        assert q2.shape == (5,) + q1.shape[1:]
        q2p = _dp(q2)
    _dll.openmc_rmc_cone_p1_set(c_int(1), c_int64(q1.shape[1]), c_int(q1.shape[2]), _dp(q1), _dp(edges), _dp(V),
                                c_double(lam), q2p)


def p1_fission_births(n, seed=1, k=1.0, tau_max=12.0):
    """Fission births (per unit a_s) of the first-moment part's first flight:
    dict r [m, 3], E [m], u [m, 3], w [m]."""
    _dll.openmc_rmc_p1_fission_births.restype = c_int64
    m = int(_dll.openmc_rmc_p1_fission_births(c_int64(int(n)), c_uint64(int(seed)), c_double(k),
                                                c_double(tau_max)))
    if m < 0:
        raise RuntimeError('p1_fission_births failed')
    x, E, u, w = np.zeros(3 * m), np.zeros(m), np.zeros(3 * m), np.zeros(m)
    if m:
        _dll.openmc_rmc_p1_births_get(_dp(x), _dp(E), _dp(u), _dp(w))
    return dict(r=x.reshape(m, 3), E=E, u=u.reshape(m, 3), w=w)


def p1_first_flight(n, seed=1, tau_max=12.0):
    """First-flight CE rates of the first-moment part per unit a_s:
    (X nu-fission, L net loss, R_r nu-fission by field region). With responses
    set, the regional response rates [R, NX] are p1_first_flight.last_rx."""
    R = field_n_regions()
    NX = int(_dll.openmc_rmc_responses_n())
    out = np.zeros(2 + R + R * NX)
    _dll.openmc_rmc_p1_first_flight(c_int64(int(n)), c_uint64(int(seed)), c_double(tau_max), _dp(out))
    if NX > 0:
        p1_first_flight.last_rx = out[2 + R:].reshape(R, NX)
    return out[0], out[1], out[2:2 + R]

for _nm in ('openmc_rmc_cone_build', 'openmc_rmc_cone_set', 'openmc_rmc_cone_eval', 'openmc_rmc_cone_first_flight',
            'openmc_rmc_cone_p1_set', 'openmc_rmc_p1_first_flight'):
    getattr(_dll, _nm).restype = c_int
    getattr(_dll, _nm).errcheck = _error_handler


def cone_tables(T=None, S=None):
    """Get (no arguments) or set the cone table arrays (float32)."""
    dims = (c_int * 5)()
    _dll.openmc_rmc_cone_shape(dims)
    NE, nr, nz, nps, nf = list(dims)
    if T is None:
        T = np.zeros(NE * nr * nz * nps, np.float32)
        S = np.zeros(NE * nf, np.float32)
        _dll.openmc_rmc_cone_tables(c_int(1), T.ctypes.data_as(POINTER(c_float)), S.ctypes.data_as(POINTER(c_float)))
        return T, S
    T = np.ascontiguousarray(T, np.float32)
    S = np.ascontiguousarray(S, np.float32)
    assert T.size == NE * nr * nz * nps and S.size == NE * nf
    _dll.openmc_rmc_cone_tables(c_int(0), T.ctypes.data_as(POINTER(c_float)), S.ctypes.data_as(POINTER(c_float)))


def lmodel_build(P, R, tau_cut, Mg, fuel_mat, mod_mat, fine_edges, qf, qg, pb, Ex, stf, stg, nuc_idx, sel):
    fe = np.ascontiguousarray(fine_edges, float)
    Ex = np.ascontiguousarray(Ex, float)
    nuc_idx = np.ascontiguousarray(nuc_idx, np.int32)
    sel = np.ascontiguousarray(sel, float)
    _dll.openmc_rmc_lmodel_build(c_double(P), c_double(R), c_double(tau_cut), c_int(Mg), c_int32(int(fuel_mat)),
                                 c_int32(int(mod_mat)), _dp(fe), c_int(fe.size - 1),
                                 _dp(np.ascontiguousarray(qf, float)), _dp(np.ascontiguousarray(qg, float)),
                                 _dp(np.ascontiguousarray(pb, float)), _dp(Ex), c_int64(Ex.size),
                                 _dp(np.ascontiguousarray(stf, float)), _dp(np.ascontiguousarray(stg, float)),
                                 c_int(nuc_idx.size), nuc_idx.ctypes.data_as(POINTER(c_int32)), _dp(sel))


def lmodel_set(on, Mg=0, tau_cut=0.0):
    _dll.openmc_rmc_lmodel_set(c_int(int(bool(on))), c_int(int(Mg)), c_double(tau_cut))


def lmodel_psi(x, u, E):
    x = np.ascontiguousarray(x, float); u = np.ascontiguousarray(u, float); E = np.ascontiguousarray(E, float)
    out = np.zeros(E.size)
    _dll.openmc_rmc_lmodel_psi(c_int64(E.size), _dp(x), _dp(u), _dp(E), _dp(out))
    return out

for _nm in ('openmc_rmc_lmodel_build', 'openmc_rmc_lmodel_set', 'openmc_rmc_lmodel_psi'):
    getattr(_dll, _nm).restype = c_int
    getattr(_dll, _nm).errcheck = _error_handler


def lmodel_kpsi(x, u, E, Mg=256, seed=1):
    x = np.ascontiguousarray(x, float); u = np.ascontiguousarray(u, float); E = np.ascontiguousarray(E, float)
    out = np.zeros(E.size)
    _dll.openmc_rmc_lmodel_kpsi(c_int64(E.size), _dp(x), _dp(u), _dp(E), c_int(int(Mg)), c_uint64(int(seed)), _dp(out))
    return out

_dll.openmc_rmc_lmodel_kpsi.restype = c_int
_dll.openmc_rmc_lmodel_kpsi.errcheck = _error_handler


def long_ray_set_qoi_capture(nuclide):
    """Long-ray tally-only QOI records score the capture (absorption minus
    fission) of one nuclide instead of nu-fission; None or '' restores
    nu-fission."""
    _dll.openmc_rmc_long_ray_set_qoi_capture.argtypes = [c_char_p]
    _dll.openmc_rmc_long_ray_set_qoi_capture.restype = c_int
    rc = _dll.openmc_rmc_long_ray_set_qoi_capture((nuclide or '').encode())
    if rc != 0:
        raise ValueError(f'nuclide {nuclide} not loaded')


def long_ray_qoi_seconds(reset=True):
    """Thread-seconds spent in the long rays' tally-only QOI records since the
    last reset (summed over threads)."""
    _dll.openmc_rmc_long_ray_qoi_seconds.argtypes = [c_int]
    _dll.openmc_rmc_long_ray_qoi_seconds.restype = c_double
    return float(_dll.openmc_rmc_long_ray_qoi_seconds(int(bool(reset))))


def lane_line_set(slot, phid, off, fine, gof, P, scale=1.0, tau_rr=4.0, rr_p=0.5):
    """The lane adjoint along a line (patch 0099): vr_trace_u and
    flight_expect_trace then evaluate I_LO(x, u, E), the RESOLVE lanes of
    library slot `slot` (crossing matrices, lane cross sections), the lane
    adjoint source phid [R, NL] (offsets off [G + 1]) and the projection rows
    P [n_mat, nF, Lmax] of the fine bins (edges fine, group gof [nF]). None
    switches it off."""
    if phid is None:
        _dll.openmc_rmc_lane_line_set(c_int(0), c_int64(0), c_int(0), None, c_int(0), None, c_int(0), None,
                                      None, c_int(0), c_int(0), None, c_double(1.0), c_double(4.0),
                                      c_double(0.5))
        return
    phid = np.ascontiguousarray(phid, float)
    off = np.ascontiguousarray(off, np.int32)
    fine = np.ascontiguousarray(fine, float)
    gof = np.ascontiguousarray(gof, np.int32)
    P = np.ascontiguousarray(P, float)
    ip = POINTER(c_int)
    _dll.openmc_rmc_lane_line_set(c_int(slot), c_int64(phid.shape[0]), c_int(phid.shape[1]),
                                  off.ctypes.data_as(ip), c_int(off.size - 1), _dp(phid), c_int(fine.size - 1),
                                  _dp(fine), gof.ctypes.data_as(ip), c_int(P.shape[0]), c_int(P.shape[2]),
                                  _dp(P), c_double(scale), c_double(tau_rr), c_double(rr_p))


def lane_flat_set(u):
    """Flat control of expect_trace's children (patch 0099): u [R, nF] on the lane
    line's fine bins; each traced child then scores u_t(child) - u(region, bin),
    whose sum with flight_expect_multi's flat children is unbiased for the traced
    children. None switches it off."""
    if u is None:
        _dll.openmc_rmc_lane_flat_set(None, c_int64(0))
        return
    global _lane_flat_keep
    _lane_flat_keep = np.ascontiguousarray(u, float)
    _dll.openmc_rmc_lane_flat_set(_dp(_lane_flat_keep), c_int64(_lane_flat_keep.size))


def long_ray_set_qoi_lanes(slot, q, off):
    """RESOLVE lanes of the QOI's low part on the long rays (patch 0099): q [2, R, NL]
    the frozen field's lane source per tag per unit solid angle, off [G + 1] the lane
    offsets of library slot `slot` (whose blocks must carry their basis U). None
    switches it off."""
    if q is None:
        _dll.openmc_rmc_long_ray_set_qoi_lanes(c_int(0), c_int64(0), c_int(0), None, c_int(0), None)
        return
    q = np.ascontiguousarray(q, float)
    off = np.ascontiguousarray(off, np.int32)
    _dll.openmc_rmc_long_ray_set_qoi_lanes(c_int(slot), c_int64(q.shape[1]), c_int(q.shape[2]),
                                           off.ctypes.data_as(POINTER(c_int)), c_int(off.size - 1), _dp(q))


def long_ray_get_qoi_lanes():
    """(I [2 * R * NL] of the last long-ray call, ml0, ml1 per tally-only record)."""
    dims = (c_int64 * 2)()
    _dll.openmc_rmc_long_ray_get_qoi_lanes(None, None, None, dims)
    I = np.zeros(dims[0])
    m0, m1 = np.zeros(dims[1]), np.zeros(dims[1])
    _dll.openmc_rmc_long_ray_get_qoi_lanes(_dp(I), _dp(m0), _dp(m1), dims)
    return I, m0, m1


def long_ray_set_gcl(sig, q):
    """Geometric control lanes (round 15): sig, q [NC, R] one-group Sigma_t and isotropic source
    per unit solid angle per field region of NC proxy channels swept on the long rays' segments.
    None switches them off."""
    if sig is None:
        _dll.openmc_rmc_long_ray_set_gcl(c_int(0), c_int64(0), None, None)
        return
    sig = np.ascontiguousarray(sig, float)
    q = np.ascontiguousarray(q, float)
    assert sig.shape == q.shape and sig.ndim == 2
    _dll.openmc_rmc_long_ray_set_gcl(c_int(sig.shape[0]), c_int64(sig.shape[1]), _dp(sig), _dp(q))


def long_ray_gcl_only(only):
    """Proxy-only long rays (the geometry file of the geometric control lanes): the
    field's MG and QOI lanes are skipped and the scored length per region is kept."""
    _dll.openmc_rmc_long_ray_gcl_only(c_int(1 if only else 0))


def long_ray_get_gcl_len():
    """Scored track length per field region of the last proxy-only long-ray call."""
    dims = (c_int64 * 1)()
    _dll.openmc_rmc_long_ray_get_gcl_len(None, dims)
    L = np.zeros(dims[0])
    if dims[0]:
        _dll.openmc_rmc_long_ray_get_gcl_len(_dp(L), dims)
    return L


def long_ray_get_gcl():
    """Scored track integrals [NC * R] of the geometric control lanes in the last long-ray call."""
    dims = (c_int64 * 1)()
    _dll.openmc_rmc_long_ray_get_gcl(None, dims)
    I = np.zeros(dims[0])
    if dims[0]:
        _dll.openmc_rmc_long_ray_get_gcl(_dp(I), dims)
    return I


def atlas_set(names, kinds, rr_tau=2.0, rr_p=0.5):
    """Response atlas (patch 0101): history-mode propagations (propagate_aux with
    history=True) also score, along every flight, the expected-value reaction rate of
    each (nuclide, kind) by field region: kind 0 fission, 1 capture (absorption minus
    fission), 2 macroscopic nu-fission (name '-'). An empty list switches it off."""
    n = len(kinds)
    k = np.ascontiguousarray(kinds, dtype=np.int32)
    _dll.openmc_rmc_atlas_set.argtypes = [c_int, c_char_p, POINTER(c_int), c_double, c_double]
    _dll.openmc_rmc_atlas_set.restype = c_int
    rc = _dll.openmc_rmc_atlas_set(n, ','.join(names).encode(), k.ctypes.data_as(POINTER(c_int)),
                                   float(rr_tau), float(rr_p))
    if rc != 0:
        raise ValueError(f'atlas_set failed ({rc}): a nuclide is not loaded or no field is loaded')
    _atlas_n[0] = n


_atlas_n = [0]


def atlas_get(reset=True):
    """The atlas accumulator [response, region] since the last reset."""
    n = _atlas_n[0]
    out = np.zeros((n, field_n_regions()))
    if n:
        _dll.openmc_rmc_atlas_get.argtypes = [POINTER(c_double), c_int]
        _dll.openmc_rmc_atlas_get(_dp(out), int(bool(reset)))
    return out


def atlas_mode(mode):
    """Atlas estimator: 0 expected value along every flight (default), 1 collision estimator."""
    _dll.openmc_rmc_atlas_mode.argtypes = [c_int]
    _dll.openmc_rmc_atlas_mode(int(mode))


def atlas_per_site(fpos, Qf):
    """Atlas per site: scores of each flown site are kept apart over the fuel regions
    (fpos maps a field region to its fuel index or -1); None switches it off."""
    _dll.openmc_rmc_atlas_per_site.argtypes = [c_int, POINTER(c_int), c_int64, c_int]
    if fpos is None:
        _dll.openmc_rmc_atlas_per_site(0, None, c_int64(0), 0)
        return
    f = np.ascontiguousarray(fpos, dtype=np.int32)
    _dll.openmc_rmc_atlas_per_site(1, f.ctypes.data_as(POINTER(c_int)), c_int64(len(f)), int(Qf))


def atlas_get_sites(m, Qf):
    """Per-site atlas scores [m, K, Qf] of the last propagation."""
    _dll.openmc_rmc_atlas_sites_size.restype = c_int64
    sz = _dll.openmc_rmc_atlas_sites_size()
    out = np.zeros(sz)
    if sz:
        _dll.openmc_rmc_atlas_get_sites(_dp(out))
    return out.reshape(m, -1, Qf)


def set_row(n, pitch, x0):
    """Row of n identical copies of the fast pin cell along x (lattice scaling,
    rmc::Row): pin p spans [x0 + p pitch, x0 + (p + 1) pitch], pin 0 being the
    local cell, and only the row's two ends reflect. Bank sites then carry row
    positions; the bank flights, their expected-value paths and the exact
    cancellation's paths cross the cell's x faces into the neighbouring pins,
    and field_locate folds row positions. n = 1 turns the row off. The fast pin
    path must be on (set_fast_pin) with x0 and pitch equal to its cell."""
    err = _dll.openmc_rmc_set_row(c_int(int(n)), c_double(float(pitch)), c_double(float(x0)))
    if err:
        raise RuntimeError('rmc.set_row: the row needs the fast pin path with x0 and pitch equal to its cell')


def row_n():
    """Pins in the row (1: off)."""
    return int(_dll.openmc_rmc_row_n())


def pin_tallies(R, NX=0):
    """The last propagate_aux() call's expected-value tallies per pin of the
    row: ev [n_pin, R] (the QOI) and, with NX responses, x [n_pin, R, NX]."""
    n = row_n()
    ev = np.zeros(n * R)
    x = np.zeros(n * R * NX) if NX > 0 else None
    _dll.openmc_rmc_pin_tallies(_dp(ev), _dp(x) if x is not None else None)
    return ev.reshape(n, R), (x.reshape(n, R, NX) if x is not None else None)


def set_flight_once(on):
    """Flights of a bank of unequal weights: as many flights as particles is one of each with its own weight (otherwise they are chosen by
    their weights and all carry the same)."""
    _dll.openmc_rmc_set_flight_once(c_int(int(bool(on))))


def set_child_cells(edges=None, mclass=None):
    """Coarse cells of the children's expected nets (exact balancing, ChildCells):
    ascending energy edges [eV] and the class of each model material. The
    expected-value path tally must be on. Call without arguments to turn off."""
    if edges is None:
        _dll.openmc_rmc_set_child_cells(c_int(0), None, c_int(0), None)
        return
    e = np.ascontiguousarray(edges, dtype=np.float64)
    m = np.ascontiguousarray(mclass, dtype=np.int32)
    _child_cells_shape[:] = [int(m.max()) + 1, len(e)]
    _dll.openmc_rmc_set_child_cells(c_int(len(e) - 1), _dp(e), c_int(len(m)), m.ctypes.data_as(POINTER(c_int)))


def set_child_regions(rclass):
    """After set_child_cells: the class of every field region in place of the materials' (the pins of a lattice)."""
    c = np.ascontiguousarray(rclass, dtype=np.int32)
    if _dll.openmc_rmc_set_child_regions(c_int64(len(c)), c.ctypes.data_as(POINTER(c_int))) != 0:
        raise ValueError('set_child_regions: child cells off, or not one class per field region')
    _child_cells_shape[0] = int(c.max()) + 1


_child_cells_shape = [0, 0]
_dll.openmc_rmc_set_child_cells.restype = c_int
_dll.openmc_rmc_set_child_cells.errcheck = _error_handler
_dll.openmc_rmc_get_child_cells.restype = c_int


def cone_cells():
    """The last cone_first_flight call's coarse cells while set_child_cells is on, [2, class, NE + 1]: the expected
    children (births at k = 1), then the correction's own emission by energy bin."""
    M, Q = _child_cells_shape
    out = np.zeros(2 * M * Q)
    n = _dll.openmc_rmc_get_cone_cells(c_int(len(out)), _dp(out))
    if n != len(out):
        raise RuntimeError(f'cone cells: {n} entries, expected {len(out)}')
    return out.reshape(2, M, Q)


def child_cells():
    """The last propagate_aux call's expected child cells [pin, class, NE + 1]:
    scattering children by energy bin, then all fission children."""
    M, Q = _child_cells_shape
    out = np.zeros(max(row_n(), 1) * M * Q)
    n = _dll.openmc_rmc_get_child_cells(c_int(len(out)), _dp(out))
    if n != len(out):
        raise RuntimeError(f'child cells: {n} entries, expected {len(out)}')
    return out.reshape(-1, M, Q)
