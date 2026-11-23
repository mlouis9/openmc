"""Benchmark of the grouped two-collision sums on a fixed input (saved on
first use): python tc2_bench.py GROUP CAND_FRAC [ORDER]"""
import sys, os, time, json
import numpy as np
sys.path.insert(0, __import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), '..'))
import fine_lifts as fl, pipeline, band_field as bfm, cancellation as canc
import openmc.lib.rmc as rmc
GS, CF = int(sys.argv[1]), float(sys.argv[2]); ORD = sys.argv[3] if len(sys.argv) > 3 else 'fine'
DD = float(sys.argv[4]) if len(sys.argv) > 4 else 3.0
SS = float(sys.argv[5]) if len(sys.argv) > 5 else DD
S = __import__('os').getcwd() + '/'
w, files0, _ = fl.fine_lift_files('/home/claude/vwork/pincell', bfm.FINE)
files = bfm.band_files(files0, 128, 16)
z = np.load(S + 'snap_diag0_g60.npz')
bank = dict(r=z['o_r'], u=z['o_u'], E=z['o_E'], w=z['o_w'], tag=z['o_tag'].astype(np.int32))
k = 0.642
with pipeline.ce_session(w.model, w.mesh, S + 'tc2b'):
    rmc.field_load(files['field'], files['lifts'], files['volumes'])
    rep = canc.Representation(rmc, files, w.mesh)
    fn = S + f'tc2_bench_in_{DD:g}.npz' if SS == DD else S + f'tc2_bench_in_{SS:g}_{DD:g}.npz'
    if not os.path.exists(fn):
        def fly(b, seed):
            B = rmc.Bank(r=b['r'], u=b['u'], E=b['E'], w=b['w'], tag=b['tag'].astype(np.int32))
            o, st, aux = rmc.propagate_aux(B, len(b['w']), k, seed=seed, children=True, region_tally=False)
            ch = o.arrays(); o.free(); B.free()
            return ch, aux
        c1, a1 = fly(bank, 1000)
        e1 = (a1['mt'] == 2) & (a1['path'] < SS) & (c1['tag'] == 0)
        kids = {kk: v[e1] for kk, v in c1.items()}
        c2, a2 = fly(kids, 2000)
        e2 = (a2['mt'] == 2) & (a2['path'] < DD) & (c2['tag'] == 0)
        cand = np.flatnonzero(e2)
        np.savez(fn, y=c2['r'][cand], E2=c2['E'][cand], u2=c2['u'][cand], w=c2['w'][cand],
                 n1=a1['nuclide'][e1][a2['parent'][cand]], n2=a2['nuclide'][cand],
                 gp=a1['parent'][e1][a2['parent'][cand]])
    d = np.load(fn)
    rng = np.random.default_rng(5)
    sel = np.flatnonzero(rng.random(len(d['E2'])) < CF)
    reg = np.maximum(rmc.field_locate(bank['r']), 0)
    ek = np.floor(np.log10(bank['E']) * (10 if ORD == 'fine' else 2))
    ek = np.floor(np.log10(bank['E']) * (10 if ORD in ('fine', 'fsr', 'fsr_e') else 2))
    if ORD == 'fsr':      # FSR first, then energy
        order = np.lexsort((np.random.default_rng(3).random(len(bank['E'])), ek, reg))
    elif ORD == 'fsr_e':  # energy, then FSR
        order = np.lexsort((np.random.default_rng(3).random(len(bank['E'])), reg, ek))
    else:
        order = np.lexsort((np.random.default_rng(3).random(len(bank['E'])), np.round(bank['r'][:, 1], 2),
                        np.round(bank['r'][:, 0], 2), rep.zone[reg], ek))
    gid = np.empty(len(order), np.int64); gid[order] = np.arange(len(order)) // GS
    g = gid[d['gp'][sel]]
    off = np.concatenate([[0], np.cumsum(np.minimum((g + 1) * GS, len(order)) - g * GS)]).astype(np.int64)
    mem = np.concatenate([order[q * GS:(q + 1) * GS] for q in g]).astype(np.int64)
    regc = rmc.field_locate(d['y'][sel])
    t0 = time.time()
    num, den = rmc.two_collision_sums_g(d['y'][sel], d['E2'][sel], d['u2'][sel], d['n1'][sel], d['n2'][sel],
                                        regc, off, mem, bank, SS, DD, 1e-5)
    dt = time.time() - t0
    ne = rmc._dll.openmc_rmc_two_collision_evals() if hasattr(rmc._dll, 'openmc_rmc_two_collision_evals') else -1
    import ctypes
    st = (ctypes.c_int64 * 8)(); rmc._dll.openmc_rmc_two_collision_stats(st, 1); print('stats calls segs images segimg_pass roots od', list(st)[:8])
    tt = (ctypes.c_double * 4)(); rmc._dll.openmc_rmc_two_collision_times(tt, 1); print("times first_trace on_path roots od", [round(x,3) for x in tt], "total", round(dt,3), "stats", list(st)[:8])
    ok = den > 0
    wg = np.where(ok, np.abs(d['w'][sel]) * num / np.where(ok, den, 1), d['w'][sel])
    print(json.dumps(dict(cand=int(sel.size), pairs=int(len(mem)), feasible=int(ne), time=dt,
                          us_per_pair=1e6 * dt / len(mem), us_per_feasible=1e6 * dt / max(ne, 1),
                          W_ord=float(np.abs(d['w'][sel]).sum()), W_all_elig=float(np.abs(d['w']).sum()), W_grp=float(np.abs(wg).sum()),
                          checksum=float(num.sum() + 3 * den.sum()))), flush=True)
