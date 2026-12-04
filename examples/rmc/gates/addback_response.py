"""Per-state first-flight response of dumped add-back states (RMC_HYB_DUMP with
RMC_HYB_DUMP2): each state is flown alone with the expected-value tally, and
the response-weighted contributions are saved per generation.

    RMC_PITCH=3.0 RMC_MESH_N=28 python gates/addback_response.py FIELD_DIR DUMP_PREFIX GENS
"""
import sys, os, numpy as np, glob, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import pipeline, problems
import openmc.lib.rmc as rmc
FD, PFX = sys.argv[1], sys.argv[2]
gens = [int(x) for x in sys.argv[3].split(',')]
model, mesh = problems.graphite_pincell()
out = {}
with pipeline.ce_session(model, mesh, os.path.abspath('sess2')):
    rmc.field_load(f'{FD}/rmc_field.h5', f'{FD}/rmc_lifts.h5', f'{FD}/rmc_volumes.h5')
    rmc.set_flight_path_tally(True, 2, 0.5)
    R = rmc.field_n_regions()
    for g in gens:
        d = np.load(f'{PFX}_{g:03d}.npz')
        w = np.where(np.isfinite(d['dens']) & (d['dens'] > 0), d['D'] / d['dens'], 0.0)
        n = len(w)
        resp = np.zeros((n, 60))
        for i in range(n):
            if w[i] == 0: continue
            B = rmc.Bank(r=d['r'][i:i+1], u=d['u'][i:i+1], E=d['E'][i:i+1], w=np.ones(1), tag=np.zeros(1, np.int32))
            o, st, aux = rmc.propagate_aux(B, 1, 1.126, seed=1000 + i, children=False, region_tally=True)
            o.free(); B.free()
            resp[i] = aux['region_nf_ev'][:60]
        np.savez(f'{PFX}_resp_{g:03d}.npz', resp=resp, w=w, D=d['D'], D2=(d['D2'] if 'D2' in d else d['D']), dens=d['dens'], E=d['E'], reg=d['reg'], r=d['r'])
        c = w[:, None] * resp
        tot = c.sum(0)
        j = np.argmax(np.abs(c).max(0) / np.maximum(np.abs(c).sum(0), 1e-300))
        print(g, 'states', n, 'max single-state share of region abs contribution %.3f' % (np.abs(c).max(0) / np.maximum(np.abs(c).sum(0), 1e-300)).max(), flush=True)
