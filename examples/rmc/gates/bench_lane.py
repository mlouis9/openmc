"""Gate of the lane kernel with the hybrid far part (d = 4 cm, tangent-linear,
32 x 32 x 64 path table, fuel 1 eV - 10 keV carved out), residual sites and
mass-proportional site counts, as in the iteration: exact grouped cancellation of the elastic children
of long-ray points against the lanes (chunks) that drew them. The lanes are
fixed (seed); every repetition redraws the sites and outgoing states
(site_seed) and the flights. Binned differences (reweighted - original) must
be zero in expectation.

    python lane_gate.py R GROUP CHUNK D_MAX OUT [LABEL]
"""
import sys, os, time, json
import numpy as np
sys.path.insert(0, __import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), '..'))
import h5py
import fine_lifts as fl, pipeline, band_field as bfm, cancellation as canc, long_ray as lrm
import openmc.lib.rmc as rmc

R, GS, CH, DMAX, OUT = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), os.path.abspath(sys.argv[5])
LABEL = len(sys.argv) > 6 and sys.argv[6] == '1'
WORK = '/home/claude/vwork/e2e/noinel'
S = __import__('os').getcwd() + '/'
w, files0, _ = fl.fine_lift_files(WORK, bfm.FINE)
files = bfm.band_files(files0, 128, 16)
with h5py.File(files['field']) as f:
    k = float(f.attrs['k_mg'])
EMIN = 1e-5

with pipeline.ce_session(w.model, w.mesh, S + f'lane_gate_h_{GS}'):
    rmc.field_load(files['field'], files['lifts'], files['volumes'])
    ctx = bfm.setup(rmc, files, 128, 16)
    rep = canc.Representation(rmc, files, w.mesh)
    lr = lrm.LongRayResidual(rmc, rep, files, files0, ctx, 128, 16, n_rays=200)
    phi = lr.Phi_F / lr.V[:, None]
    lr.n_sites = 16
    pt = rmc.path_table_build(32, 32, 64, 4.0, (-0.63, 0.63, -0.63, 0.63))
    rmc.path_table_set(True)
    rmc.set_hybrid(4.0, True)
    rmc.set_hybrid_skip(0, 1.0, 1.0e4)
    rmc.set_site_res(True, 0.05)
    WREF = float(os.environ.get('WREF', '0'))
    rmc.set_site_wref(WREF, 16)
    rmc.long_ray_set_lanes(CH, 0)
    rmc.long_ray_residual(lr.n_rays, lr.K, lr.n_sites, lr.e_edges, lr.e_cdf, phi_cv=phi, k=k, seed=int(os.environ.get('GSEED', '777')))
    if os.environ.get('ALLOC'):
        El, Ml = rmc.long_ray_lanes()
        cdf = lr.e_cdf
        jb = np.clip(np.searchsorted(lr.e_edges, El, side='right') - 1, 0, len(cdf) - 1)
        pj = np.diff(np.concatenate([[0.0], cdf]))[jb] / cdf[-1] / np.diff(lr.e_edges)[jb]
        C0 = 4.0 * np.pi * lr.vbox / (lr.active * lr.n_rays * lr.K)
        rmc.set_site_wref(float(os.environ['ALLOC']) * float(np.mean(C0 * Ml / (pj * lr.n_sites))), 16)
    chunks = rmc.lane_chunks(0)
    nC = len(chunks['E'])
    rng = np.random.default_rng(3)
    ek = np.floor(np.log10(chunks['E']) * float(os.environ.get('EKEY', '10')))
    order = np.lexsort((rng.random(nC), np.maximum(chunks['region'], 0), ek))
    gid = np.empty(nC, np.int64)
    gid[order] = np.arange(nC) // GS
    ng = gid.max() + 1
    members_of = [order[g * GS:(g + 1) * GS] for g in range(ng)]
    print(json.dumps(dict(chunks=nC, mean_len=float(chunks['len'].mean()))), flush=True)
    import ctypes
    T6 = (ctypes.c_double * 6)(); S8 = (ctypes.c_int64 * 8)()
    rmc._dll.openmc_rmc_two_collision_times_n(T6, 6, 1); rmc._dll.openmc_rmc_two_collision_stats(S8, 1)
    i = 0
    rmc.long_ray_set_lanes(CH, 1000 + 7919 * i)
    pts, _ = rmc.long_ray_residual(lr.n_rays, lr.K, lr.n_sites, lr.e_edges, lr.e_cdf, phi_cv=phi, k=k, seed=int(os.environ.get('GSEED', '777')))
    ch2 = rmc.lane_chunks(0)
    assert len(ch2['E']) == nC and np.allclose(ch2['E'], chunks['E'])
    sel = (pts['tag'] == 0) & (pts['kind'] == 0) & (pts['chunk'] >= 0)
    par = {kk: pts[kk][sel] for kk in ('r', 'u', 'E', 'w', 'tag', 'nuc', 'chunk')}
    B = rmc.Bank(r=par['r'], u=par['u'], E=par['E'], w=par['w'], tag=par['tag'].astype(np.int32))
    o, st, aux = rmc.propagate_aux(B, len(par['w']), k, seed=5000 + 31 * i, children=True, region_tally=False)
    ch = o.arrays(); o.free(); B.free()
    p2 = aux['parent']
    e2 = (aux['mt'] == 2) & (aux['path'] < DMAX) & (ch['tag'] == 0) & (aux['E_in'] > EMIN)
    cand = np.flatnonzero(e2)
    cand = cand[:int(os.environ.get('NCAND', '20000'))]
    g_of = gid[par['chunk'][p2[cand]]]
    lens = np.array([len(members_of[g]) for g in g_of], dtype=np.int64)
    off = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
    mem = np.concatenate([members_of[g] for g in g_of]).astype(np.int64)
    regc = rmc.field_locate(ch['r'][cand])
    yl = (par['r'][p2[cand]] + aux['path'][cand][:, None] * par['u'][p2[cand]]) if LABEL else None
    if os.environ.get('CG'): os.system('callgrind_control -i on > /dev/null')
    t0 = time.time()
    num, den = rmc.lane_sums(ch['r'][cand], ch['E'][cand], ch['u'][cand], par['nuc'][p2[cand]],
                             aux['nuclide'][cand], regc, off, mem, 0, DMAX, EMIN, y_image=yl)

    dt = time.time() - t0
    if os.environ.get('CG'): os.system('callgrind_control -i off > /dev/null')
    rmc._dll.openmc_rmc_two_collision_times_n(T6, 6, 1); rmc._dll.openmc_rmc_two_collision_stats(S8, 1)
    print(json.dumps(dict(time=dt, pairs=int(len(mem)), cand=int(cand.size), us_per_pair=1e6 * dt / len(mem),
                          t_trace=T6[0], t_kernel=T6[1], t_roots=T6[2], t_optdepth=T6[3], t_far=T6[4], t_gather=T6[5],
                          calls=S8[0], segs=S8[1], imgs=S8[2], seg_pass=S8[3], roots=S8[4], od=S8[5], Fgrid=S8[6], s7=S8[7])), flush=True)
    ref = os.environ.get('REF')
    if ref and os.path.exists(ref):
        z = np.load(ref)
        print('max rel diff num %.3g den %.3g' % (np.max(np.abs(num - z['num']) / (np.abs(z['den']) + 1e-300)),
                                                  np.max(np.abs(den - z['den']) / (np.abs(z['den']) + 1e-300))), flush=True)
    elif ref:
        np.savez(ref, num=num, den=den)
