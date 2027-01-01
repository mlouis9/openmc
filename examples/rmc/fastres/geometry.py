"""The pin cell or the lattice of problems.py as the files that the residual code reads: region keys, exact volumes and a starting
fission source (flat in the fuel, the spectrum of its thermal fissions). No random ray or Monte Carlo calculation is needed.

    python3 geometry.py --out DIR        pitch, mesh, moderator and fuel from RMC_PITCH, RMC_MESH_N, RMC_MODERATOR, RMC_FUEL_COMP,
                                         or RMC_LATTICE (problems.lattice_spec)
"""
import argparse
import os
import sys
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parent / 'snapfield')]


def compositions(xs=None):
    """[moderator, fuel] or [moderator, fuels of the lattice ...]: atom densities (1 / b cm) as the OpenMC executable has them. It converts a mass density with the masses
    of the data files, the Python interface with its own table (natural carbon: 8.3e-4 apart)."""
    import problems
    from openmc.data import DataLibrary
    fuel, mod = problems.materials()
    mats = problems.lattice_materials() if problems.lattice_spec() else (mod, fuel)
    lib = DataLibrary.from_xml(xs or os.environ.get('OPENMC_CROSS_SECTIONS'))
    out = []
    for m in mats:
        n = {k: float(v) for k, v in m.get_nuclide_atom_densities().items() if v > 0}
        if m.density_units in ('g/cm3', 'g/cc', 'kg/m3'):
            rho = m.density * (1e-3 if m.density_units == 'kg/m3' else 1.0)
            mass = 0.0
            for k, v in n.items():
                with h5py.File(lib.get_by_material(k)['path']) as f:
                    mass += v * float(f[k].attrs['atomic_weight_ratio']) * 1.00866491595
            s = rho * 0.602214076 / mass
            n = {k: v * s for k, v in n.items()}
        out.append(n)
    return out


def areas(P, n, R):
    """Area of the disc in every mesh cell [iy, ix], by exact integration along x in each cell."""
    h = P / n
    F = lambda x: 0.5 * (x * np.sqrt(np.maximum(R * R - x * x, 0)) + R * R * np.arcsin(np.clip(x / R, -1, 1)))      # int sqrt(R^2 - x^2)
    out = np.zeros((n, n))
    for j in range(n):
        for i in range(n):
            # the quadrant's mirror image; an even mesh has no cell across an axis
            x0, y0 = min(abs(-P / 2 + i * h), abs(-P / 2 + (i + 1) * h)), min(abs(-P / 2 + j * h), abs(-P / 2 + (j + 1) * h))
            if np.hypot(x0, y0) >= R:
                continue
            x1, y1 = x0 + h, y0 + h
            a = min(x1, np.sqrt(max(R * R - y0 * y0, 0)))                 # where the circle leaves the cell's bottom
            b = np.clip(np.sqrt(max(R * R - y1 * y1, 0)), x0, a)          # up to here the cell's top is inside
            out[j, i] = (b - x0) * h + F(a) - F(b) - y0 * (a - b)
    return out


def write(out, xs):
    import chi
    import march
    import problems
    P, n, R, H = problems.PITCH, problems.MESH_N, problems.R_FUEL, problems.HEIGHT
    if n % 2:
        raise SystemExit('an even mesh is needed')
    A = areas(P, n, R).ravel()
    h2 = (P / n) ** 2
    spec = problems.lattice_spec()
    if spec is None:
        reg = [(b, problems.CELL_FUEL, problems.MAT_FUEL, A[b], 1) for b in range(n * n) if A[b] > 1e-10 * h2]
        reg += [(b, problems.CELL_MOD, problems.MAT_MOD, h2 - A[b], 0) for b in range(n * n) if h2 - A[b] > 1e-10 * h2]
        lo, hi, ids, more = (-P / 2, -P / 2), (P / 2, P / 2), [problems.MAT_MOD, problems.MAT_FUEL], {}
    else:
        pins = spec[0]
        my, mx = pins.shape
        ids = [m.id for m in problems.lattice_materials()]
        reg, loc = [], np.arange(n * n)
        for p in range(mx * my):
            t = int(pins[p // mx, p % mx])
            bins = ((p // mx) * n + loc // n) * mx * n + (p % mx) * n + loc % n
            a = A if t >= 0 else 0 * A
            reg += [(int(bins[b]), problems.CELL_LAT_FUEL + p, ids[1 + t], a[b], 1 + t) for b in loc if a[b] > 1e-10 * h2]
            reg += [(int(bins[b]), problems.CELL_LAT_MOD + p, ids[0], h2 - a[b], 0) for b in loc if h2 - a[b] > 1e-10 * h2]
        lo, hi, more = (0.0, 0.0), (mx * P, my * P), dict(pins=pins, moderator=ids[0])
    reg.sort(key=lambda r: (r[0], r[1]))
    V = np.array([r[3] for r in reg]) * H
    mat = np.array([r[4] for r in reg])
    data, mixes = march.library(xs, compositions())
    fe = np.unique(np.r_[1e-5, np.geomspace(1e3, 2e7, 1500)])
    Em = np.sqrt(fe[1:] * fe[:-1])
    # per material: the spectrum of its thermal fissions, and its source in a flat thermal flux
    flat = np.full(Em.size, 1.0 / (fe[-1] - fe[0]))
    rows, size = [flat], [0.0]
    for mix in mixes[1:]:
        s = np.zeros(Em.size)
        for d, N in mix.items:
            if 18 in d.xs:
                s += N * (d.nubar(np.array([0.0253])) * d.fission(np.array([0.0253])))[0] * chi.Chi(d.path, d.name)(np.array([0.0253]), Em)[0]
        size.append(float(s @ np.diff(fe)))
        rows.append(s / size[-1] if size[-1] > 0 else flat)
    Q = np.array(size)[mat]
    Q /= Q @ V
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    R_ = len(reg)
    with h5py.File(out / 'rmc_field.h5', 'w') as f:
        f.attrs.update(n_groups=np.int32(1), n_regions=np.int64(R_), version=np.int32(3), k_mg=1.0, pitch=P, mesh=n, radius=R, height=H, **more)
        f['domain_lower_left'], f['domain_upper_right'] = np.array([*lo, -H / 2]), np.array([*hi, H / 2])
        f['group_edges'] = np.array([fe[0], fe[-1]])
        g = f.create_group('regions')
        g['cell_id'] = np.array([r[1] for r in reg], np.int32)
        g['instance'], g['mesh_id'] = np.zeros(R_, np.int32), np.full(R_, problems.MESH_SR, np.int32)
        g['mesh_bin'] = np.array([r[0] for r in reg], np.int64)
        g['material_id'] = np.array([r[2] for r in reg], np.int32)
        g['Q_s'], g['Q_f'] = np.zeros(R_), Q
    with h5py.File(out / 'rmc_lifts.h5', 'w') as f:
        f.attrs['version'] = np.int64(1)
        f['fine_edges'], f['group_edges'] = fe, np.array([fe[0], fe[-1]])
        f['material_ids'] = np.array(ids, np.int32)
        f['h_s'], f['h_f'] = np.tile(flat, len(ids)), np.concatenate(rows)
        f['region_rows'] = mat.astype(np.int32)
    with h5py.File(out / 'rmc_volumes.h5', 'w') as f:
        f.attrs.update(version=np.int64(2), scale=1.0, n_per_voxel=np.int64(0), n_box=np.int64(0), seeds=np.zeros(2, int))
        f['V_A'] = f['V_B'] = V
        f['counts_A'] = f['counts_B'] = np.ones(R_, np.int64)
    print(f'{out}: pitch {P}, mesh {n}, {R_} regions ({(mat > 0).sum()} of the fuel); moderator {[d.name for d, _ in mixes[0].items]}, fuel {[[d.name for d, _ in m.items] for m in mixes[1:]]}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', required=True)
    ap.add_argument('--xs', default=os.environ.get('OPENMC_CROSS_SECTIONS'))
    a = ap.parse_args()
    write(a.out, a.xs)


if __name__ == '__main__':
    main()
