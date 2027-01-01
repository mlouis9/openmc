"""Verification problems for residual Monte Carlo (RMC).

Two problems are defined, both 2 cm thick in z with reflective boundaries on
every face, so that random ray, mesh tallies, and mesh sources all see a
bounded box:

infinite_medium
    The graphite pincell's materials homogenized by volume fraction. The
    solution has no spatial structure, so any residual is purely in energy
    and angle.
graphite_pincell
    A UO2 pin in graphite. Adds spatial structure.
slab_box
    Three planar slabs (fuel, graphite, fuel) between vacuum faces in x,
    reflective in y and z, with a source-region mesh in x whose planes do
    not coincide with the slab planes. Every straight path through it has a
    closed form, which tests the backward tracer exactly.
graphite_pincell_split_meshes
    The graphite pincell with the moderator split by a cylinder into an
    inner ring and an outer region, and a different source-region treatment
    in each cell: a fine mesh on the fuel, none on the ring, and a coarse mesh
    on the outer moderator. Exercises fields with several meshes.

Graphite is used without S(alpha,beta) data, and matched_physics() makes
OpenMC treat every target nucleus as stationary. These are consistent CE
physics models, applied identically by RMC and by the reference
Monte Carlo runs, under which stationary-target elastic kinematics are exact.

Every geometry, material, and mesh ID is explicit, because files exchanged
between the multigroup and continuous-energy runs identify objects by ID.
"""
import math
import os

import openmc

# Explicit IDs, in separate ranges per object type.
MAT_FUEL, MAT_MOD = 1, 2
CELL_FUEL, CELL_MOD, CELL_RING = 11, 12, 13
SURF_PIN, SURF_RING = 31, 32
UNIV_ROOT = 1
MESH_SR, MESH_FUEL, MESH_OUTER, MESH_SLAB = 21, 22, 23, 24
CELL_SLABS = (41, 42, 43)
SURF_SLABS = (51, 52, 53, 54)
SLAB_HALF_X = 2.0                # cm, vacuum faces at x = +/-2
SLAB_PLANES = (-0.7, 0.3)        # interior slab planes
SLAB_MESH_NX = 4                 # mesh planes at -1, 0, 1

# pitch and source-region mesh: RMC_PITCH and RMC_MESH_N select a lattice
# other than the benchmark's (1.26 cm, 12 x 12); the pin is unchanged
PITCH = float(os.environ.get('RMC_PITCH', '1.26'))     # cm
MESH_N = int(os.environ.get('RMC_MESH_N', '12'))
R_FUEL = 0.4096  # cm
R_RING = 0.5     # cm, outer radius of the moderator ring (split-mesh problem)
HEIGHT = 2.0     # cm, reflective in z


def matched_physics(settings):
    """Apply the physics settings shared by every run of these problems.

    OpenMC treats the target as stationary when E >= free_gas_threshold * kT
    and A > 1. With kT ~ 0.025 eV and a data floor of 1e-5 eV, any threshold
    below ~4e-4 makes that true at every tabulated energy; the Python API
    requires a positive value. Unresolved-resonance probability tables are
    disabled so that cross sections are deterministic functions of energy.

    Stationary targets keep slowing neutrons below the data floor, and below
    free_gas_threshold * kT (2.5e-8 eV) OpenMC returns to the free-gas model,
    which scatters them back to thermal energies. The RMC field and its
    tabulated terms end at the floor, so every problem kills neutrons below
    1e-5 eV, as OpenMC does after a collision, in the analog and the RMC
    alike (water: about 1% of the nu-fission falls below the floor; graphite
    at 3.0 cm pitch: the region below the floor is worth 2400 pcm in k). RMC_CUTOFF overrides
    the cutoff energy (0 restores OpenMC's default of no cutoff).
    """
    if real_physics():
        # RMC_PHYSICS=real (round 23 physics ladder): OpenMC's defaults for target motion (free gas below
        # 400 kT, S(alpha,beta) where the moderator has it, see materials()) and the unresolved-resonance
        # probability tables; the energy cutoff stays (with thermal motion it loses almost nothing)
        settings.ptables = True
    else:
        settings.free_gas_threshold = 1e-6
        settings.ptables = False
    E_cut = float(os.environ.get('RMC_CUTOFF', '1e-5'))
    if E_cut > 0.0:
        settings.cutoff = {'energy_neutron': E_cut}
    settings.temperature = {'default': 294.0, 'method': 'nearest'}


def real_physics():
    """RMC_PHYSICS=real: thermal scattering laws, free-gas target motion and probability tables
    (with a library that has inelastic scattering, RMC_XS); anything else: the simplified physics of
    every earlier benchmark."""
    return os.environ.get('RMC_PHYSICS', 'simple') == 'real'


def _library_has(nuc):
    import xml.etree.ElementTree as ET
    xml = os.environ.get('OPENMC_CROSS_SECTIONS')
    if not xml or not os.path.exists(xml):
        return True
    return any(lib.get('materials') == nuc for lib in ET.parse(xml).getroot().findall('library'))


def materials():
    """UO2 fuel (3.1 wt%) and graphite without S(alpha,beta), or the water
    and fast variants selected by RMC_MODERATOR."""
    fuel = openmc.Material(material_id=MAT_FUEL, name='fuel')
    moderator = os.environ.get('RMC_MODERATOR', 'graphite')
    # the fast benchmark raises the enrichment (RMC_ENRICH overrides either)
    enrich = float(os.environ.get('RMC_ENRICH', '20.0' if moderator == 'fast' else '3.1'))
    fuel.add_element('U', 1.0, enrichment=enrich)
    fuel.add_element('O', 2.0)
    fuel.set_density('g/cm3', 10.4)
    # RMC_NUC_SCALE="U235:1.02[,NUC:f...]" scales single fuel nuclides' atom densities
    # (composition perturbations for correlated-statepoint tests), keeping every other
    # nuclide's atom density: the fuel's density is then given as a sum of atom densities
    fc = os.environ.get('RMC_FUEL_COMP')
    if fc:
        # RMC_FUEL_COMP=file.json: the fuel's atom densities {nuclide: atoms/b-cm}
        # (depletion states: a burned node or a burnable-poison pin)
        import json
        comp = json.load(open(fc))
        fuel = openmc.Material(material_id=MAT_FUEL, name='fuel')
        for nuc, n in sorted(comp.items()):
            if n > 0.0:
                fuel.add_nuclide(nuc, float(n))
        fuel.set_density('sum')
    ns = os.environ.get('RMC_NUC_SCALE')
    if ns:
        fac = {k: float(v) for k, v in (t.split(':') for t in ns.split(','))}
        dens = fuel.get_nuclide_atom_densities()
        pert = openmc.Material(material_id=MAT_FUEL, name='fuel')
        for nuc, n in dens.items():
            pert.add_nuclide(nuc, n * fac.get(nuc, 1.0))
        pert.set_density('sum')
        fuel = pert

    # RMC_TRACE="Pu239:1e-9,Xe135:1e-12" adds nuclides at trace atom fractions (relative to
    # U + 2 O = 3) so that their reaction rates can be scored (response atlas, patch 0101)
    tr = os.environ.get('RMC_TRACE')
    if tr and not ns:
        for t in tr.split(','):
            nuc_, frac_ = t.split(':')
            fuel.add_nuclide(nuc_, float(frac_))
    if moderator == 'fast':
        # fast-spectrum benchmark from the nuclides already in the library:
        # an oxygen coolant at the atom density of liquid sodium (0.0227
        # atoms/b-cm, 0.60 g/cm3) stands in for sodium, whose slowing-down
        # power it nearly matches (xi = 0.12 against 0.085), around 20 wt%
        # UO2, so that almost no flux reaches thermal energies
        mod = openmc.Material(material_id=MAT_MOD, name='oxygen coolant')
        mod.add_nuclide('O16', 1.0)
        mod.set_density('atom/b-cm', 0.0227)
        return fuel, mod
    if moderator == 'water':
        # light water without S(alpha,beta) (stationary targets, as for
        # graphite), hot-zero-power density; the water-moderated benchmark
        # keeps the same pin, pitch and mesh, so only the moderator changes
        mod = openmc.Material(material_id=MAT_MOD, name='water')
        mod.add_nuclide('H1', 2.0)
        mod.add_nuclide('O16', 1.0)
        mod.set_density('g/cm3', 0.74)
        if real_physics():
            mod.add_s_alpha_beta('c_H_in_H2O')
        return fuel, mod
    mod = openmc.Material(material_id=MAT_MOD, name='graphite')
    if _library_has('C0'):
        mod.add_nuclide('C0', 1.0)  # ENDF/B-VII.1 name; C12/C13 in later libraries
    else:
        mod.add_element('C', 1.0)
    mod.set_density('g/cm3', 1.7)
    if real_physics():
        mod.add_s_alpha_beta('c_Graphite')
    return fuel, mod


# ---------------------------------------------------------------- a lattice of different pins
CELL_LAT_FUEL, CELL_LAT_MOD = 1000, 3000          # + pin, counted along x first


def lattice_spec():
    """RMC_LATTICE=file.json: {"pins": rows of fuel numbers from the lowest y up (-1: no fuel), "fuels": [...]}; a fuel is "fresh"
    (materials()), a number (its enrichment in per cent, UO2 at 10.4 g/cm3), the path of a json file of atom densities {nuclide:
    1 / (b cm)}, relative to this one, or those densities themselves. Returns (pins [my, mx], fuels) or None."""
    import json
    import numpy as np
    f = os.environ.get('RMC_LATTICE')
    if not f:
        return None
    d = json.load(open(f))
    base = os.path.dirname(os.path.abspath(f))
    fuels = [json.load(open(x if os.path.isabs(x) else os.path.join(base, x))) if isinstance(x, str) and x != 'fresh' else x for x in d['fuels']]
    return np.asarray(d['pins'], int), fuels


def lattice_materials():
    """[moderator, fuel, ...]; the first fuel has the pin cell's id, the others 101, 102, ..."""
    _, fuels = lattice_spec()
    first, mod = materials()
    out = [mod]
    for i, x in enumerate(fuels):
        mid = MAT_FUEL if i == 0 else 100 + i
        if x == 'fresh':
            m = first.clone()
            m.id = mid
        else:
            m = openmc.Material(material_id=mid)
            if isinstance(x, dict):
                for nuc, n in sorted(x.items()):
                    if n > 0.0:
                        m.add_nuclide(nuc, float(n))
                m.set_density('sum')
            else:
                m.add_element('U', 1.0, enrichment=float(x))
                m.add_element('O', 2.0)
                m.set_density('g/cm3', 10.4)
        m.name = f'fuel {i}'
        out.append(m)
    return out


def lattice(particles=10_000, batches=110, inactive=10, seed=1):
    """The lattice of RMC_LATTICE in the box 0 .. mx PITCH, 0 .. my PITCH, reflective on every face: (model, mesh)."""
    pins, _ = lattice_spec()
    my, mx = pins.shape
    mats = lattice_materials()
    openmc.reset_auto_ids()
    pl = [openmc.XPlane(0.0), openmc.XPlane(mx * PITCH), openmc.YPlane(0.0), openmc.YPlane(my * PITCH), openmc.ZPlane(-HEIGHT / 2), openmc.ZPlane(HEIGHT / 2)]
    for q in pl:
        q.boundary_type = 'reflective'
    box = +pl[0] & -pl[1] & +pl[2] & -pl[3] & +pl[4] & -pl[5]
    cyl = openmc.ZCylinder(surface_id=SURF_PIN, r=R_FUEL)
    univ = []
    for j in range(my):
        for i in range(mx):
            p, t = j * mx + i, int(pins[j, i])
            if t < 0:
                c = [openmc.Cell(cell_id=CELL_LAT_MOD + p, fill=mats[0])]
            else:
                c = [openmc.Cell(cell_id=CELL_LAT_FUEL + p, fill=mats[1 + t], region=-cyl), openmc.Cell(cell_id=CELL_LAT_MOD + p, fill=mats[0], region=+cyl)]
            univ.append(openmc.Universe(universe_id=100 + p, cells=c))
    lat = openmc.RectLattice(lattice_id=50)
    lat.lower_left, lat.pitch = (0.0, 0.0), (PITCH, PITCH)
    lat.universes = [[univ[j * mx + i] for i in range(mx)] for j in reversed(range(my))]        # rows from the top
    geom = openmc.Geometry(openmc.Universe(universe_id=UNIV_ROOT, cells=[openmc.Cell(cell_id=10, fill=lat, region=box)]))
    s = openmc.Settings()
    s.run_mode, s.particles, s.batches, s.inactive, s.seed = 'eigenvalue', particles, batches, inactive, seed
    s.source = openmc.IndependentSource(space=openmc.stats.Box((0, 0, -HEIGHT / 2), (mx * PITCH, my * PITCH, HEIGHT / 2)), constraints={'fissionable': True})
    matched_physics(s)
    mesh = openmc.RegularMesh(mesh_id=MESH_SR)
    mesh.lower_left, mesh.upper_right = (0.0, 0.0, -HEIGHT / 2), (mx * PITCH, my * PITCH, HEIGHT / 2)
    mesh.dimension = (mx * MESH_N, my * MESH_N, 1)
    used = [m for i, m in enumerate(mats) if i == 0 or (pins == i - 1).any()]
    return openmc.Model(geometry=geom, materials=openmc.Materials(used), settings=s), mesh


def box_region(half_x, half_y, half_z):
    """Region inside a box centred at the origin, reflective on every face."""
    # The planes take automatic IDs; restart them so that they cannot reach
    # the fixed surface IDs above, however many models this process built
    openmc.reset_auto_ids()
    planes = [
        openmc.XPlane(-half_x, boundary_type='reflective'),
        openmc.XPlane(+half_x, boundary_type='reflective'),
        openmc.YPlane(-half_y, boundary_type='reflective'),
        openmc.YPlane(+half_y, boundary_type='reflective'),
        openmc.ZPlane(-half_z, boundary_type='reflective'),
        openmc.ZPlane(+half_z, boundary_type='reflective'),
    ]
    return +planes[0] & -planes[1] & +planes[2] & -planes[3] & +planes[4] & -planes[5]


def source_region_mesh(n_per_side, mesh_id=MESH_SR):
    """Regular mesh over the box, n_per_side x n_per_side x 1 voxels."""
    mesh = openmc.RegularMesh(mesh_id=mesh_id)
    mesh.lower_left = (-PITCH / 2, -PITCH / 2, -HEIGHT / 2)
    mesh.upper_right = (+PITCH / 2, +PITCH / 2, +HEIGHT / 2)
    mesh.dimension = (n_per_side, n_per_side, 1)
    return mesh


def _settings(particles, batches, inactive, fissionable_only):
    s = openmc.Settings()
    s.run_mode = 'eigenvalue'
    s.particles, s.batches, s.inactive = particles, batches, inactive
    kwargs = {'constraints': {'fissionable': True}} if fissionable_only else {}
    s.source = openmc.IndependentSource(
        space=openmc.stats.Box((-PITCH / 2, -PITCH / 2, -HEIGHT / 2),
                               (PITCH / 2, PITCH / 2, HEIGHT / 2)),
        **kwargs)
    matched_physics(s)
    return s


def graphite_pincell(n_per_side=None, particles=10_000, batches=110, inactive=10):
    """UO2 pin in graphite, all faces reflective.

    Returns the CE model and the source-region mesh.
    """
    fuel, mod = materials()
    box = box_region(PITCH / 2, PITCH / 2, HEIGHT / 2)
    pin = openmc.ZCylinder(surface_id=SURF_PIN, r=R_FUEL)
    c_fuel = openmc.Cell(cell_id=CELL_FUEL, fill=fuel, region=-pin & box)
    c_mod = openmc.Cell(cell_id=CELL_MOD, fill=mod, region=+pin & box)
    geom = openmc.Geometry(openmc.Universe(universe_id=UNIV_ROOT, cells=[c_fuel, c_mod]))
    model = openmc.Model(geometry=geom, materials=openmc.Materials([fuel, mod]),
                         settings=_settings(particles, batches, inactive, True))
    return model, source_region_mesh(MESH_N if n_per_side is None else n_per_side)


def graphite_pincell_split_meshes(n_fuel=4, n_outer=3, particles=10_000,
                                  batches=110, inactive=10):
    """The graphite pincell with three cells and two source-region meshes.

    Cells: fuel (r < R_FUEL), a graphite ring (R_FUEL < r < R_RING), and the
    outer graphite. The fuel gets an n_fuel x n_fuel mesh over the pin's
    bounding square, the outer graphite an n_outer x n_outer mesh over the
    whole box, and the ring no mesh, so it is a single source region.

    Returns the CE model and the (mesh, domains) pairs for random ray.
    """
    fuel, mod = materials()
    box = box_region(PITCH / 2, PITCH / 2, HEIGHT / 2)
    pin = openmc.ZCylinder(surface_id=SURF_PIN, r=R_FUEL)
    ring = openmc.ZCylinder(surface_id=SURF_RING, r=R_RING)
    c_fuel = openmc.Cell(cell_id=CELL_FUEL, fill=fuel, region=-pin & box)
    c_ring = openmc.Cell(cell_id=CELL_RING, fill=mod, region=+pin & -ring & box)
    c_mod = openmc.Cell(cell_id=CELL_MOD, fill=mod, region=+ring & box)
    geom = openmc.Geometry(openmc.Universe(universe_id=UNIV_ROOT,
                                           cells=[c_fuel, c_ring, c_mod]))
    model = openmc.Model(geometry=geom, materials=openmc.Materials([fuel, mod]),
                         settings=_settings(particles, batches, inactive, True))

    m_fuel = openmc.RegularMesh(mesh_id=MESH_FUEL)
    m_fuel.lower_left = (-R_FUEL, -R_FUEL, -HEIGHT / 2)
    m_fuel.upper_right = (R_FUEL, R_FUEL, HEIGHT / 2)
    m_fuel.dimension = (n_fuel, n_fuel, 1)
    m_outer = source_region_mesh(n_outer, MESH_OUTER)
    return model, [(m_fuel, [c_fuel]), (m_outer, [c_mod])]


def slab_box(particles=10_000, batches=110, inactive=10):
    """Fuel | graphite | fuel slabs in x, vacuum at x = +/-SLAB_HALF_X,
    reflective in y and z.

    Returns the CE model and a mesh of SLAB_MESH_NX bins in x over the box.
    """
    fuel, mod = materials()
    xs = [openmc.XPlane(-SLAB_HALF_X, boundary_type='vacuum', surface_id=SURF_SLABS[0]),
          openmc.XPlane(SLAB_PLANES[0], surface_id=SURF_SLABS[1]),
          openmc.XPlane(SLAB_PLANES[1], surface_id=SURF_SLABS[2]),
          openmc.XPlane(SLAB_HALF_X, boundary_type='vacuum', surface_id=SURF_SLABS[3])]
    yz = (+openmc.YPlane(-PITCH / 2, boundary_type='reflective')
          & -openmc.YPlane(PITCH / 2, boundary_type='reflective')
          & +openmc.ZPlane(-HEIGHT / 2, boundary_type='reflective')
          & -openmc.ZPlane(HEIGHT / 2, boundary_type='reflective'))
    fills = (fuel, mod, fuel)
    cells = [openmc.Cell(cell_id=CELL_SLABS[i], fill=fills[i],
                         region=+xs[i] & -xs[i + 1] & yz) for i in range(3)]
    geom = openmc.Geometry(openmc.Universe(universe_id=UNIV_ROOT, cells=cells))
    s = _settings(particles, batches, inactive, True)
    s.source = openmc.IndependentSource(
        space=openmc.stats.Box((-SLAB_HALF_X, -PITCH / 2, -HEIGHT / 2),
                               (SLAB_HALF_X, PITCH / 2, HEIGHT / 2)),
        constraints={'fissionable': True})
    model = openmc.Model(geometry=geom, materials=openmc.Materials([fuel, mod]),
                         settings=s)
    mesh = openmc.RegularMesh(mesh_id=MESH_SLAB)
    mesh.lower_left = (-SLAB_HALF_X, -PITCH / 2, -HEIGHT / 2)
    mesh.upper_right = (SLAB_HALF_X, PITCH / 2, HEIGHT / 2)
    mesh.dimension = (SLAB_MESH_NX, 1, 1)
    return model, mesh


def infinite_medium(particles=10_000, batches=110, inactive=10):
    """Graphite-pincell materials homogenized by volume fraction, in a reflective box.

    Returns the CE model and a one-voxel source-region mesh.
    """
    fuel, mod = materials()
    f_fuel = math.pi * R_FUEL**2 / PITCH**2
    mix = openmc.Material.mix_materials([fuel, mod], [f_fuel, 1 - f_fuel], 'vo')
    mix.id = MAT_FUEL
    box = box_region(PITCH / 2, PITCH / 2, HEIGHT / 2)
    cell = openmc.Cell(cell_id=CELL_FUEL, fill=mix, region=box)
    geom = openmc.Geometry(openmc.Universe(universe_id=UNIV_ROOT, cells=[cell]))
    model = openmc.Model(geometry=geom, materials=openmc.Materials([mix]),
                         settings=_settings(particles, batches, inactive, False))
    return model, source_region_mesh(1)
