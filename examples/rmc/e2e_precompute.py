"""Every precomputation of the long-ray band method from scratch, timed by
stage, in a fresh work directory (single thread):

  1. MGXS (CE tallies) and the multigroup random-ray field (pincell/rr)
  2. base lifts (200 bins per group; superseded by step 4, kept because the
     work-directory layout builds them)
  3. random ray with prescribed exact volumes, and the volume file
  4. fine lifts (CE tallies on the resolved fine grid)
  5. band tables (subgroup library, elastic/fission/non-elastic tables)
  6. band low-order solve (source iteration with group rebalance, running
     average of the last iterations)
  7. data term (Delta K on sub-bins)
  8. field constants (net loss L and production X by forward rays)

    OMP_NUM_THREADS=1 python e2e_precompute.py WORK [B M] [CALLS]
"""
import json
import sys
import time
from pathlib import Path

import numpy as np


def main():
    work = Path(sys.argv[1]).resolve()
    b, m = (int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 3 else (128, 16)
    calls = int(sys.argv[4]) if len(sys.argv) > 4 else 60
    T = {}
    out = work / 'e2e_times.json'

    def save():
        out.write_text(json.dumps(T, indent=1))

    import visual_checks as vc
    import mg, field as fld, pipeline
    w = vc.Work(work)
    pw = w.root / 'pincell'
    # 1. MGXS + random ray (multigroup field)
    t0 = time.time()
    mg.run_random_ray(w.model, w.mesh, pw / 'rr', **vc.RR, threads=1)
    T['1_mgxs_and_random_ray'] = time.time() - t0
    save()
    # 2. base lifts
    t0 = time.time()
    F = fld.FieldFile.load(pw / 'rr' / 'rmc_field.h5')
    fine = mg.fine_grid(F.edges, vc.LIFT_BINS_PER_GROUP)
    lsp = mg.run_lift_tallies(w.model, fine, pw / 'lift', **vc.LIFTS)
    fld.build_lifts(lsp, fine, F.edges, [mm.id for mm in w.model.materials], pw / 'rmc_lifts.h5')
    T['2_base_lifts'] = time.time() - t0
    save()
    # 3. exact volumes + random ray with prescribed volumes
    import controlled_residual_study as cs
    t0 = time.time()
    _, files, k_mg = cs.exact_volume_files(work)
    T['3_exact_volume_random_ray'] = time.time() - t0
    save()
    # 4. fine lifts
    import fine_lifts as fl
    import band_field as bfm
    t0 = time.time()
    w2, files0, k_mg = fl.fine_lift_files(work, bfm.FINE)
    T['4_fine_lifts'] = time.time() - t0
    save()
    # 5-6. band field
    import openmc.lib.rmc as rmc
    out_dir = bfm.band_work(files0, b, m)
    t0 = time.time()
    with pipeline.ce_session(w2.model, w2.mesh, out_dir / 'session_build'):
        rmc.field_load(files0['field'], files0['lifts'], files0['volumes'])
        _, info = bfm.build(rmc, files0, b, m, out_dir, k_mg)
        rmc.field_free()
    tot = time.time() - t0
    T['5_band_tables'] = info['t_tables']
    T['6_band_low_order'] = tot - info['t_tables']
    T['6_band_low_order_iterations'] = [h['t'] for h in info['hist']]
    T['band_k'] = info['k']
    save()
    # 7. data term
    import subprocess
    t0 = time.time()
    subprocess.run([sys.executable, str(Path(__file__).parent / 'data_term.py'), str(work), str(b), str(m)],
                   check=True)
    T['7_data_term'] = time.time() - t0
    save()
    # 8. field constants
    t0 = time.time()
    cst = work / 'consts.json'
    subprocess.run([sys.executable, str(Path(__file__).parent / 'band_constants.py'), '--work', str(work),
                    '--band', f'{b}x{m}', '--calls', str(calls), '--out', str(cst)], check=True)
    T['8_field_constants'] = time.time() - t0
    T['total'] = sum(v for kk, v in T.items() if kk[0].isdigit() and isinstance(v, float))
    save()
    print(json.dumps(T, indent=1))


if __name__ == '__main__':
    main()
