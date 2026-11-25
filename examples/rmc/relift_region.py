"""Per-region emission lifts of the MG field consistent with a per-region
band split of its control (field_lab.py configs 'oracle' and 'nr').

    python relift_region.py WORK MG_LIFTS OUT_DIR

Writes OUT_DIR/lifts_oracle.h5 and OUT_DIR/lifts_nr.h5 (material rows of
MG_LIFTS plus one row per region, region_rows), each with h_s, h_f from the
band collision of the field's MG flux split by that region's split, and
OUT_DIR/splits.npz with both splits and the fitted sigma0.
"""
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / 'gates'))


def main():
    work, mg_lifts, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    import band_field as bfm, fine_lifts as fl, pipeline
    from field_lab import nr_split, mat_split
    w, files, _ = fl.fine_lift_files(work, [200, 200, 200, 200, 200, 4000, 800, 200])
    files['lifts'] = mg_lifts
    t0 = time.time()
    with pipeline.ce_session(w.model, w.mesh, out / 'session'):
        import openmc.lib.rmc as rmc
        rmc.field_load(files['field'], files['lifts'], files['volumes'])
        ctx = bfm.setup(rmc, files, 128, 16)
        bdir = Path(files['work']) / 'band_field_128x16'
        tables = bfm.load_tables(rmc, files, ctx, 128, 16, cache=bdir / 'tables.pkl', verbose=False)
        off = bfm.offsets(tables)
        rm = ctx['region_mat']
        with h5py.File(files['volumes']) as f:
            V = f['V_A'][()]
        G = len(ctx['edges']) - 1
        R = len(V)
        P = np.load(bdir / 'Phi.npy')
        orc = np.zeros((R, G, int(off[-1])))
        for g in range(G):
            tot = P[:, off[g]:off[g + 1]].sum(1, keepdims=True)
            orc[:, g, off[g]:off[g + 1]] = np.where(tot > 0, P[:, off[g]:off[g + 1]] / np.where(tot > 0, tot, 1), 0)
        t1 = time.time()
        base_split = mat_split(tables, off, rm, mg_lifts, ctx['mats'], ctx['edges'])
        nr, s0 = nr_split(SimpleNamespace(off=off, region_mat=rm, tables=tables), ctx, orc, base_split)
        t_nr = time.time() - t1
        with h5py.File(files['field']) as f:
            phi = f['regions/phi'][()].reshape(R, G)
        with h5py.File(mg_lifts) as lf:
            mids = lf['material_ids'][()]
            fine = lf['fine_edges'][()]
            edges = lf['group_edges'][()]
            base = {key: lf[key][()].reshape(len(mids), -1) for key in ('h_s', 'h_f', 'h_phi')}
        gof = bfm.group_of_fine(fine, ctx['edges'])
        dE = np.diff(fine)
        id2i = {v: i for i, v in ctx['mats'].items()}
        i2row = {id2i[int(m)]: j for j, m in enumerate(mids) if int(m) in id2i}
        avg = orc.copy()
        for mi in ctx['mats']:
            rs = rm == mi
            if rs.any():
                vw = V[rs] / V[rs].sum()
                avg[rs] = np.tensordot(vw, orc[rs], axes=1)[None]
        todo = [('oracle', orc), ('nr', nr), ('matavg', avg)]
        # per-material splits from band sweeps of the MG field's own emission
        sweeps = {}
        for n_rays in [int(v) for v in (sys.argv[4].split(',') if len(sys.argv) > 4 else [])]:
            t1 = time.time()
            Ph, _ = rmc.band_sweep(n_rays, dead=40.0, active=200.0, seed=4242, tags=3)
            t_sw = time.time() - t1
            sp = np.zeros_like(orc)
            for mi in ctx['mats']:
                rs = rm == mi
                if not rs.any():
                    continue
                tot = Ph[rs].sum(0)                         # material-integrated band flux [NL]
                for g in range(G):
                    sg = tot[off[g]:off[g + 1]].sum()
                    if sg > 0:
                        sp[rs, g, off[g]:off[g + 1]] = (tot[off[g]:off[g + 1]] / sg)[None]
            todo.append((f'sweep{n_rays}', sp))
            sweeps[f'sweep{n_rays}'] = sp.astype(np.float32)
            l1 = [float(np.abs(sp[rm == 0, g] - avg[rm == 0, g]).sum(1).mean()) for g in range(G)]
            print(f'sweep {n_rays} rays: {t_sw:.1f} s, fuel L1 to the band field matavg split by group', np.round(l1, 4), flush=True)
        for name, split in todo:
            Pb = np.einsum('rg,rgl->rl', phi * V[:, None], split)
            c = tables.collide(Pb, off, rm)
            rows = {'h_s': (c['el'] + c['ne']) / V[:, None], 'h_f': c['fp'] / V[:, None]}
            new = {}
            for key, x in rows.items():
                h = np.zeros((R, fine.size - 1))
                for r in range(R):
                    b = base[key][i2row.get(int(rm[r]), 0)]
                    h[r] = b
                    for g in range(G):
                        sel = gof == g
                        mass = x[r, sel].sum()
                        if mass > 0:
                            hg = np.maximum(x[r, sel] / mass / dE[sel], 1e-6 * b[sel].max())
                            h[r, sel] = hg / (hg * dE[sel]).sum()
                new[key] = h
            hp = np.array([base['h_phi'][i2row.get(int(rm[r]), 0)] for r in range(R)])
            region_ids = np.array([int(ctx['mats'].get(int(rm[r]), mids[0])) if rm[r] >= 0 else int(mids[0])
                                   for r in range(R)])
            with h5py.File(out / f'lifts_{name}.h5', 'w') as lf:
                lf.attrs['version'] = 1
                lf['fine_edges'] = fine
                lf['group_edges'] = edges
                lf['material_ids'] = np.concatenate([mids, region_ids]).astype(np.int32)
                lf['h_s'] = np.concatenate([base['h_s'], new['h_s']]).ravel()
                lf['h_f'] = np.concatenate([base['h_f'], new['h_f']]).ravel()
                lf['h_phi'] = np.concatenate([base['h_phi'], hp]).ravel()
                lf['region_rows'] = (len(mids) + np.arange(R)).astype(np.int32)
        np.savez_compressed(out / 'splits.npz', oracle=orc.astype(np.float32), nr=nr.astype(np.float32), matavg=avg.astype(np.float32), s0=s0, **sweeps)
    print('relift_region: %.1f s (NR fit %.1f s)' % (time.time() - t0, t_nr))


if __name__ == '__main__':
    main()
