"""Band tables and data term of a twin composition on the node's band partition:
python twin_tables.py WORK TWIN_COMP.json OUT_DIR [B M DATA_TERM]

The residual's T3 = (K - K_low) phi and T4 = K_low phi - b F are formed from
tables of the material's kernel (band_field.BandTables and data_term.py), so
the twin's residual needs them evaluated with the twin's composition: on the
node's union grid and band partition (RMC_BAND_PARTITION, written by the
node's first use) so that the field's per-band quantities keep their meaning.
Run with the node's environment (RMC_FUEL_COMP = node composition). Writes
OUT_DIR/twin_tables.pkl and OUT_DIR/twin_data_term_{DATA_TERM}.pkl, which
twin.Twin loads when RMC_TWIN_TABLES=OUT_DIR.
"""
import json
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np


def main():
    work, comp, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    b = int(sys.argv[4]) if len(sys.argv) > 4 else 128
    m = int(sys.argv[5]) if len(sys.argv) > 5 else 16
    tag = sys.argv[6] if len(sys.argv) > 6 else '1_2_8'
    n_sub, n_gauss, n_nodes = (int(x) for x in tag.split('_'))
    out.mkdir(parents=True, exist_ok=True)
    import band_field as bfm
    import data_term as dtm
    import fine_lifts as fl
    import pipeline
    import problems
    import openmc.lib
    import openmc.lib.rmc as rmc
    assert os.environ.get('RMC_BAND_PARTITION'), 'twin tables need the node band partition (RMC_BAND_PARTITION)'
    w, files0, _ = fl.fine_lift_files(work, bfm.FINE)
    files = bfm.band_files(files0, b, m)
    d = bfm.band_work(files0, b, m)
    t0 = time.time()
    with pipeline.ce_session(w.model, w.mesh, out / 'session_twin_tables'):
        rmc.field_load(files['field'], files['lifts'], files['volumes'])
        # node partition (written here if no run wrote it yet)
        ctx_n = bfm.setup(rmc, files, b, m)
        fuel = openmc.lib.materials[problems.MAT_FUEL]
        names = list(fuel.nuclides)
        c = json.load(open(comp))
        miss = [n for n, v in c.items() if v > 0 and n not in names]
        assert not miss, f'twin nuclides absent from the node fuel: {miss}'
        fuel.set_densities(names, [float(c.get(n, 0.0)) for n in names])
        ctx = bfm.setup(rmc, files, b, m)
        for g in ctx['grids']:
            assert np.array_equal(ctx['grids'][g], ctx_n['grids'][g])
        # no full-size cache on disk: only the fuel's entries are kept (below)
        tables = bfm.load_tables(rmc, files0, ctx, b, m, cache=None, verbose=False)
        import twin
        fi = [i for i, mid in tables.mats.items() if int(mid) == problems.MAT_FUEL][0]
        t1 = time.time()
        # group by group, each saved as it completes (restart-safe)
        dk, info, sub = {}, {}, None
        grids = dict(tables.grids)
        try:
            for g in sorted(grids):
                part = out / f'_dk_{tag}_g{g}.pkl'
                if part.exists():
                    with open(part, 'rb') as fh:
                        dk_g, info_g, sub = pickle.load(fh)
                else:
                    tables.grids = {g: grids[g]}
                    dk_g, info_g, sub = dtm.build(rmc, ctx, tables, n_sub, n_gauss, n_nodes, verbose=False)
                    twin.strip_twin_tables(type('T', (), {})(), dk_g, fi)      # fuel entries only
                    with open(part, 'wb') as fh:
                        pickle.dump((dk_g, info_g, sub), fh)
                    print(f'  group {g}: {time.time() - t1:.0f} s', flush=True)
                dk.update(dk_g)
                info.update(info_g)
        finally:
            tables.grids = grids
        res = dict(time=time.time() - t1, time_tables=t1 - t0, n_sub=n_sub, n_gauss=n_gauss, n_nodes=n_nodes)
        # keep the fuel's entries only (twin.share_node_tables restores the rest from the node)
        twin.strip_twin_tables(tables, dk, fi)
        with open(out / 'twin_tables.pkl', 'wb') as fh:
            pickle.dump(tables, fh)
        with open(out / f'twin_data_term_{tag}.pkl', 'wb') as fh:
            pickle.dump(dict(dk=dk, info={str(k): v for k, v in info.items()}, sub=sub, res=res), fh)
        for g in grids:
            (out / f'_dk_{tag}_g{g}.pkl').unlink(missing_ok=True)
    print(json.dumps(res), flush=True)


if __name__ == '__main__':
    main()
