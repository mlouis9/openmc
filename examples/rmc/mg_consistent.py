"""Self-consistent multigroup field with band-resolved collision.

The multigroup (MG) field of fine_lifts.py stores an emission from an MG
random-ray solve with MGXS collision, and per-material lifts from a CE run.
In the residual iteration its control is the MG sweep of that emission split
into bands by the flux lift, and the booked term T4 = K_low(control) - b Q^F
carries every inconsistency between the MG field and the band collision of
its own swept flux (|T4| ~ 1.15 per generation, net 0.81, against ~0.004 for
the band field). This script rebuilds the MG field as the fixed point of

    phi_g   = MG sweep of Q (MG total cross sections per material),
    phi_b   = phi_g x flux-lift band split (per material lift),
    Q_new   = band collision K_low(phi_b) (fine-bin emission),

with a group rebalance for k, and stores the result as an MG field: group
emission per region and lifts per MATERIAL (the region shapes of Q_new
averaged over each material, so the storage stays regions x groups plus
materials x fine bins). Only the MG transport and material-level band tables
are used, so the construction scales like an MG solve.
"""
import argparse
import json
import shutil
import time
from pathlib import Path

import h5py
import numpy as np

import band_field as bfm
import fine_lifts as fl
import pipeline


def mg_library(rmc, ctx, mgxs):
    """Load into slot 1 a one-band-per-group library with the MG total cross
    sections, and return them [n_mat, G] (field group order)."""
    import openmc
    lib = openmc.MGXSLibrary.from_hdf5(str(mgxs))
    by_name = {x.name: x for x in lib.xsdatas}
    mats = ctx['mats']
    G = len(ctx['edges']) - 1
    st = np.zeros((len(mats), G))
    for i, mid in mats.items():
        for name, x in by_name.items():
            if name.endswith(f'_{mid}') or name == f'mat_{mid}':
                st[i] = np.asarray(x.total[0], float)[::-1]
    edges = ctx['edges']
    blocks, bands = {}, {}
    for i in mats:
        for g in range(G):
            e = np.array([edges[g], edges[g + 1]])
            blocks[(i, g)] = (e, None, np.array([max(st[i, g], 1e-12)]))
            bands[(i, g)] = (np.array([0], np.int32), np.array([np.log(e[1] / e[0])]), np.ones(1))
    cross = {(a, c, g): np.eye(1) for a in mats for c in mats if a != c for g in range(G)}
    rmc.resolve_load(len(mats), G, blocks, cross, {}, slot=1, bands=bands)
    return st


def band_split(tables, ctx, lifts, region_mat, off):
    """split[r, g, lane]: share of a group's flux in each band, from the flux
    lift of the region's material (as long_ray.LongRayResidual._mg_setup)."""
    import openmc.lib
    mats = ctx['mats']
    with h5py.File(lifts) as lf:
        fine = lf['fine_edges'][()]
        hphi = lf['h_phi'][()].reshape(-1, fine.size - 1)
        mids = lf['material_ids'][()]
    id2row = {int(m): j for j, m in enumerate(mids)}
    rows = np.array([id2row.get(int(mats.get(int(mi), -1)), 0) if mi >= 0 else 0 for mi in region_mat])
    dE = np.diff(fine)
    gof = bfm.group_of_fine(fine, ctx['edges'])
    G = len(ctx['edges']) - 1
    R, NL = len(region_mat), int(off[-1])
    split = np.zeros((R, G, NL))
    for r in range(R):
        if region_mat[r] < 0:
            continue
        hb = hphi[rows[r]] * dE
        for g in range(G):
            lane = tables.A[g].T @ np.where(gof == g, hb, 0.0)
            split[r, g, off[g]:off[g] + lane.size] = lane[:off[g + 1] - off[g]]
    return split


def build(work, bins, b, m, out, iterations=40, average=20, rays=400, seed=11, verbose=True):
    w, files, k_mg = fl.fine_lift_files(work, bins)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with pipeline.ce_session(w.model, w.mesh, out / 'session'):
        import openmc.lib.rmc as rmc
        rmc.field_load(files['field'], files['lifts'], files['volumes'])
        ctx = bfm.setup(rmc, files, b, m)
        cache = Path(files['work']) / f'band_field_{b}x{m}' / 'tables.pkl'
        tables = bfm.load_tables(rmc, files, ctx, b, m, cache=cache, verbose=verbose)
        off = bfm.offsets(tables)
        region_mat = ctx['region_mat']
        with h5py.File(files['volumes']) as f:
            V = f['V_A'][()]
        fine = tables.fine
        gof = bfm.group_of_fine(fine, ctx['edges'])
        G = len(ctx['edges']) - 1
        split = band_split(tables, ctx, files['lifts'], region_mat, off)
        st = mg_library(rmc, ctx, files['mgxs'])
        e = bfm.initial_emission(rmc, files, tables, region_mat)
        e *= 1.0 / np.sum(V[:, None] * e)
        k = k_mg
        acc_s = np.zeros_like(e)
        acc_f = np.zeros_like(e)
        acc_phi = np.zeros((len(V), G))
        n_acc, hist = 0, []
        t_setup = time.time() - t0
        for it in range(iterations):
            t1 = time.time()
            q = np.stack([np.bincount(gof, weights=row, minlength=G) for row in e])   # per volume, per group
            Phi, _ = rmc.band_sweep(rays, dead=40.0, active=200.0, seed=seed + it, slot=1, source=q)
            S = np.zeros((G, G))
            F = np.zeros((G, G))
            Tg = np.zeros(G)
            parts_s, parts_f = [], []
            for g in range(G):
                Pb = np.zeros((len(V), int(off[-1])))
                Pb[:, off[g]:off[g + 1]] = Phi[:, g:g + 1] * split[:, g, off[g]:off[g + 1]]
                c = tables.collide(Pb, off, region_mat)
                s = c['el'] + c['ne']
                parts_s.append(s)
                parts_f.append(c['fp'])
                S[g] = np.bincount(gof, weights=s.sum(axis=0), minlength=G)
                F[g] = np.bincount(gof, weights=c['fp'].sum(axis=0), minlength=G)
                # removal by the band total cross sections (collisions)
                for mi in tables.mats:
                    rs = region_mat == mi
                    Dg = tables.Dsig[(mi, g)]
                    Tg[g] += (Pb[rs, off[g]:off[g] + Dg.size] * Dg).sum()
            M = np.linalg.solve(np.diag(Tg) - S.T, F.T)
            ev, vecs = np.linalg.eig(M)
            i = int(np.argmax(ev.real))
            k = float(ev[i].real)
            f = np.abs(vecs[:, i].real)
            f = f / (f @ F.sum(axis=1))
            s = sum(f[g] * parts_s[g] for g in range(G))
            fp = sum(f[g] * parts_f[g] for g in range(G))
            e = (s + fp / k) / V[:, None]
            if it >= iterations - average:
                acc_s += s / V[:, None]
                acc_f += fp / V[:, None]
                acc_phi += Phi * f[None, :]
                n_acc += 1
            hist.append(dict(k=k, t=time.time() - t1))
            if verbose:
                print(f'  iteration {it:3d}  k {k:.5f}  rebalance {np.round(f / f.mean(), 3)}  '
                      f'{time.time() - t1:.1f} s', flush=True)
        s, fp = acc_s / n_acc, acc_f / n_acc
        phi_r = acc_phi / n_acc                                  # region-integrated MG flux
        # balance k of the averaged emission
        new = write_mg_field(files, out, s, fp, k, phi_r, V, region_mat, ctx, fine, gof, G)
        info = dict(k=k, k_mg0=k_mg, hist=hist, t_setup=t_setup, t_total=time.time() - t0,
                    rays=rays, iterations=iterations, average=average)
        (out / 'build.json').write_text(json.dumps(info, indent=1))
        return new, info


def write_mg_field(files, out, s, fp, k, phi_r, V, region_mat, ctx, fine, gof, G):
    """MG field file (Q_s, Q_f = fp / k, phi per region and group, k_mg) and
    per-material lifts (the emission shapes averaged over each material, the
    flux lift kept)."""
    dE = np.diff(fine)
    qf = fp / k
    Qs = np.stack([np.bincount(gof, weights=row, minlength=G) for row in s])
    Qf = np.stack([np.bincount(gof, weights=row, minlength=G) for row in qf])
    with h5py.File(files['lifts']) as lf:
        mids = lf['material_ids'][()]
        base = {key: lf[key][()].reshape(len(mids), -1) for key in ('h_s', 'h_f', 'h_phi')}
        edges = lf['group_edges'][()]
    mats = ctx['mats']
    id2i = {v: i for i, v in mats.items()}

    def lift(x):
        h = np.zeros((len(mids), fine.size - 1))
        for j, mid in enumerate(mids):
            rs = region_mat == id2i.get(int(mid), -2)
            if not rs.any():
                continue
            tot = (V[rs, None] * x[rs]).sum(axis=0)           # material-integrated per fine bin
            for g in range(G):
                sel = gof == g
                mass = tot[sel].sum()
                if mass > 0:
                    hg = tot[sel] / mass / dE[sel]
                    floor = 1e-6 / max(edges[g + 1] - max(edges[g], fine[0]), 1e-300)
                    hg = np.maximum(hg, floor)
                    h[j, sel] = hg / (hg * dE[sel]).sum()
        return h

    hs, hf = lift(s), lift(qf)
    hs = np.where(hs > 0, hs, base['h_s'])
    hf = np.where(hf > 0, hf, base['h_f'])
    field = out / 'rmc_field.h5'
    shutil.copy(files['field'], field)
    with h5py.File(field, 'r+') as ff:
        for key, arr in (('Q_s', Qs), ('Q_f', Qf), ('phi', phi_r / V[:, None])):
            ds = ff['regions'][key]
            ds[...] = arr.reshape(ds.shape)
        ff.attrs['k_mg'] = float(k)
    lifts = out / 'rmc_lifts.h5'
    with h5py.File(lifts, 'w') as lf:
        lf.attrs['version'] = 1
        lf['fine_edges'] = fine
        lf['group_edges'] = edges
        lf['material_ids'] = mids.astype(np.int32)
        lf['h_s'] = hs.ravel()
        lf['h_f'] = hf.ravel()
        lf['h_phi'] = base['h_phi'].ravel()
    vols = out / 'rmc_volumes.h5'
    shutil.copy(files['volumes'], vols)
    with h5py.File(vols, 'r+') as vf:
        vf.attrs['scale'] = (1.0 / k) / float(np.sum(V[:, None] * Qf))
    return dict(files, field=field, lifts=lifts, volumes=vols)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--work', required=True)
    ap.add_argument('--fine-lifts', type=int, nargs='+', default=[200, 200, 200, 200, 200, 4000, 800, 200])
    ap.add_argument('--band-field', default='128x16')
    ap.add_argument('--out', required=True)
    ap.add_argument('--iterations', type=int, default=40)
    ap.add_argument('--average', type=int, default=20)
    ap.add_argument('--rays', type=int, default=400)
    a = ap.parse_args()
    b, m = map(int, a.band_field.split('x'))
    new, info = build(a.work, a.fine_lifts, b, m, a.out, a.iterations, a.average, a.rays)
    print(json.dumps({k: v for k, v in info.items() if k != 'hist'}))


if __name__ == '__main__':
    main()


def relift(work, bins, b, m, out, verbose=True):
    """Per-material emission lifts h_s, h_f taken from the band collision of
    the MG field's own flux split into bands (the group emission Q_g and the
    flux lift are kept). The field's emission then has, within each group,
    the fine shape that its control's band collision produces, so the booked
    term T4 = K_low(control) - Q^F loses its within-group shape mismatch
    except for region-to-region variation inside a material."""
    w, files, k_mg = fl.fine_lift_files(work, bins)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with pipeline.ce_session(w.model, w.mesh, out / 'session'):
        import openmc.lib.rmc as rmc
        rmc.field_load(files['field'], files['lifts'], files['volumes'])
        ctx = bfm.setup(rmc, files, b, m)
        cache = Path(files['work']) / f'band_field_{b}x{m}' / 'tables.pkl'
        tables = bfm.load_tables(rmc, files, ctx, b, m, cache=cache, verbose=verbose)
        off = bfm.offsets(tables)
        rm = ctx['region_mat']
        with h5py.File(files['volumes']) as f:
            V = f['V_A'][()]
        G = len(ctx['edges']) - 1
        split = band_split(tables, ctx, files['lifts'], rm, off)
        with h5py.File(files['field']) as f:
            phi = f['regions/phi'][()].reshape(len(V), G)
        Pb = np.einsum('rg,rgl->rl', phi * V[:, None], split)
        c = tables.collide(Pb, off, rm)
        s = (c['el'] + c['ne']) / V[:, None]
        fp = c['fp'] / V[:, None]
        fine = tables.fine
        gof = bfm.group_of_fine(fine, ctx['edges'])
        dE = np.diff(fine)
        with h5py.File(files['lifts']) as lf:
            mids = lf['material_ids'][()]
            base = {key: lf[key][()].reshape(len(mids), -1) for key in ('h_s', 'h_f', 'h_phi')}
            edges = lf['group_edges'][()]
        id2i = {v: i for i, v in ctx['mats'].items()}
        new = {}
        for key, x in (('h_s', s), ('h_f', fp)):
            h = base[key].copy()
            for j, mid in enumerate(mids):
                rs = rm == id2i.get(int(mid), -2)
                if not rs.any():
                    continue
                tot = (V[rs, None] * x[rs]).sum(axis=0)
                for g in range(G):
                    sel = gof == g
                    mass = tot[sel].sum()
                    if mass > 0:
                        hg = np.maximum(tot[sel] / mass / dE[sel], 1e-6 * h[j, sel].max())
                        h[j, sel] = hg / (hg * dE[sel]).sum()
            new[key] = h
        lifts = out / 'rmc_lifts.h5'
        with h5py.File(lifts, 'w') as lf:
            lf.attrs['version'] = 1
            lf['fine_edges'] = fine
            lf['group_edges'] = edges
            lf['material_ids'] = mids.astype(np.int32)
            lf['h_s'] = new['h_s'].ravel()
            lf['h_f'] = new['h_f'].ravel()
            lf['h_phi'] = base['h_phi'].ravel()
    return lifts, time.time() - t0
