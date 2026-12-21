"""Round 15: the geometric control lanes applied offline to production runs (RMC_Amortization_Theory.md, section 4).

Each run logs, per generation g and QOI region j, the S-contracted lane integrals x[g, tag, j], the scored track
length len[g, j] and the integrals J[g, c, j] of NC fixed one-group proxy channels swept on the same segments
(stage8.py --gcl). The run's lane flux per tag is Phi = sum x / sum len and the proxies' K = sum J / sum len.
Per region and tag, the coefficient beta is the least-squares fit over the run's generations of
u_g = x_g - Phi len_g on w_g = J_g - K len_g (the delta-method errors of the two ratios), and the controlled flux
is Phi~ = Phi - beta . (K - Kbar). Kbar, the proxies' means, come from the geometry file given with --kbar FILE
(stage8.py --gcl --gcl-file-build; the production setting), whose error is common to every run that uses it and is
reported as a share of the controlled variance; without --kbar they are the leave-one-out mean of K over every
replica of every pack given, which adds about 1/(n - 1) of the proxies' own variance.

The run's lane term is L_j = sum_n (a_s,n W_s + a_f,n W_f) / sum F with W_tag = 4 pi V_j Phi_tag; the script checks
that this reconstruction matches the pack's Ll_gen, replaces Phi by Phi~ in every generation's Ll_gen, and writes
OUT/hpc_<cfg>GC.npz, which gates/region_compare.py, region_parts.py and hpc_control.py read unchanged.
    python gates/gcl_control.py OUTDIR PACK.npz [PACK.npz ...] [--kbar GEOMETRY_FILE.npz] [--tag SUFFIX]
"""
import os
import sys

import numpy as np

args = sys.argv[1:]
kfile = args.pop(args.index('--kbar') + 1) if '--kbar' in args else None
if '--kbar' in args:
    args.remove('--kbar')
tag = args.pop(args.index('--tag') + 1) if '--tag' in args else ('GF' if kfile else 'GC')
if '--tag' in args:
    args.remove('--tag')
out_dir, paths = args[0], args[1:]
KF = None
if kfile:
    zf = np.load(kfile)
    rgf = np.asarray(zf['ql_reg'])
    KF = zf['J'][:, rgf] / zf['len'][rgf][None]                     # [NC, J]
    Jbf, Lbf = zf['J_b'].astype(float), zf['len_b'].astype(float)   # [b, NC, J], [b, J]
    wf = Jbf - KF[None] * Lbf[:, None, :]
    CovF = np.einsum('bcj,bdj->jcd', wf, wf) / (Lbf.sum(0) ** 2)[:, None, None]   # [J, NC, NC]
    print(f'geometry file {kfile}: {int(zf["blocks"])} blocks x {int(zf["rays_gen"])} rays, '
          f'{float(zf["time"]) / 3600:.2f} process-hours')
packs = [dict(np.load(p)) for p in paths]
for p, d in zip(paths, packs):
    assert 'gcl_I_gen' in d, f'{p}: no gcl_I_gen (run without --gcl?)'

# per replica: lane flux per tag, proxies' flux and the per-generation pieces
def ratios(d):
    x = d['lane_I_gen'].astype(float)              # [n, G, 2, J]
    ln = d['lane_length_gen'].astype(float)        # [n, G, J]
    Jc = d['gcl_I_gen'].astype(float)              # [n, G, NC, J]
    S = np.where(ln.sum(1) > 0, ln.sum(1), np.inf)  # [n, J]
    Phi = x.sum(1) / S[:, None, :]                 # [n, 2, J]
    K = Jc.sum(1) / S[:, None, :]                  # [n, NC, J]
    return x, ln, Jc, Phi, K


R_ = [ratios(d) for d in packs]
Kall = np.concatenate([r[4] for r in R_])          # [N, NC, J]
N = len(Kall)
Ksum = Kall.sum(0)
off = 0
for p, d, (x, ln, Jc, Phi, K) in zip(paths, packs, R_):
    n, G, NC, J = Jc.shape
    Kbar = (Ksum[None] - K) / (N - 1) if KF is None else np.broadcast_to(KF[None], K.shape)
    bsum = np.zeros((2, NC, J))
    Phit = Phi.copy()
    r2 = np.zeros((n, 2, J))
    for i in range(n):
        for j in range(J):
            w = Jc[i, :, :, j] - K[i, :, j][None, :] * ln[i, :, j][:, None]       # [G, NC]
            for t in range(2):
                u = x[i, :, t, j] - Phi[i, t, j] * ln[i, :, j]
                if not np.any(u):
                    continue
                b = np.linalg.lstsq(w, u, rcond=1e-6)[0]     # truncated SVD: nearly collinear proxies
                Phit[i, t, j] = Phi[i, t, j] - b @ (K[i, :, j] - Kbar[i, :, j])
                bsum[t, :, j] += b / n
                r2[i, t, j] = 1 - ((u - w @ b) ** 2).sum() / (u ** 2).sum()
    # reconstruct the lane term per generation from the amplitudes
    F = d['F_gen'].astype(float)
    T = F.shape[1]
    a = np.stack([d['a_s'][:, -T:], d['a_f'][:, -T:]], 1).astype(float)   # [n, 2, T]
    V = d['lane_V'].astype(float) if 'lane_V' in d else None
    Ll = d['Ll_gen'].astype(float)                 # [n, T, J]
    W = 4 * np.pi * V[:, None, :] * Phi            # [n, 2, J]
    rec = np.einsum('nkt,nkj->ntj', a, W) / F[:, :, None]
    ok = np.abs(Ll).sum((0, 1)) > 0
    rel = np.median(np.abs(rec[:, :, ok].sum(1) / Ll[:, :, ok].sum(1) - 1))
    print(f'{os.path.basename(p)}: {n} replicas, {G} generations logged, {NC} proxies, {J} regions; '
          f'lane term reconstruction median |rel. error| {rel:.1e}')
    if rel > 1e-3:
        # fall back: scale each generation's lane term by the tag-weighted flux ratio
        print('  reconstruction failed; scaling Ll_gen by the tag-weighted ratio instead')
        wts = np.einsum('nkt->nk', a)[:, :, None] * Phi
        fac = (np.einsum('nkt->nk', a)[:, :, None] * Phit).sum(1) / np.where(wts.sum(1) != 0, wts.sum(1), 1)
        Llt = Ll * fac[:, None, :]
    else:
        Llt = np.einsum('nkt,nkj->ntj', a, 4 * np.pi * V[:, None, :] * Phit) / F[:, :, None]
    keep = Ll.sum((0, 1)) != 0
    den = F.sum(1)[:, None]
    L0 = (Ll * F[:, :, None]).sum(1) / den
    L1 = (Llt * F[:, :, None]).sum(1) / den
    Rt = sum((d[k].astype(float) * F[:, :, None]).sum(1) / den for k in ('B_gen', 'Dl_gen'))
    v0 = (L0[:, keep]).var(0, ddof=1); v1 = (L1[:, keep]).var(0, ddof=1)
    t0 = (L0 + Rt)[:, keep]; t1 = (L1 + Rt)[:, keep]
    m = t0.mean(0)
    print(f'  in-run fit R^2 of the lane error on the proxies: median {np.median(r2[:, :, keep]):.3f} '
          f'[10% {np.quantile(r2[:, :, keep], 0.1):.3f}]')
    print(f'  per region, replica variance controlled / own: lane term {np.median(v1 / v0):.3f} '
          f'[{np.quantile(v1 / v0, 0.1):.3f}, {np.quantile(v1 / v0, 0.9):.3f}], total '
          f'{np.median(t1.var(0, ddof=1) / t0.var(0, ddof=1)):.3f}; relvar/gen total {np.median(t0.var(0, ddof=1) / m ** 2 * T):.3e}'
          f' -> {np.median(t1.var(0, ddof=1) / m ** 2 * T):.3e}; mean shift of the total '
          f'{np.median((t1.mean(0) - t0.mean(0)) / np.sqrt(t0.var(0, ddof=1) / n)):+.2f} sd (median over regions)')
    if KF is not None:
        # the file's error, common to every run: dL_j = sum_tag c_tag,j beta_tag . dKbar_j
        c = (a.sum(2) / F.sum(1)[:, None]).mean(0)[:, None] * 4 * np.pi * V.mean(0)[None, :]      # [2, J]
        g = (c[:, None, :] * bsum).sum(0)                                                        # [NC, J]
        vf = np.einsum('cj,jcd,dj->j', g, CovF, g)
        print(f'  geometry-file term / controlled per-replica variance of the total: median '
              f'{np.median(vf[keep] / t1.var(0, ddof=1)):.3f} [90% {np.quantile(vf[keep] / t1.var(0, ddof=1), 0.9):.3f}]'
              )
    W0, W1 = t0.sum(1), t1.sum(1)
    print(f'  whole fuel: variance controlled / own {W1.var(ddof=1) / W0.var(ddof=1):.3f}')
    q = dict(d)
    q['Ll_gen'] = Llt.astype(np.float32)
    q['R'] = ((Llt + d['B_gen'] + d['Dl_gen']) * F[:, :, None]).sum((1, 2)) / F.sum(1)
    for k in ('gcl_I_gen',):
        q.pop(k, None)
    name = os.path.basename(p)[:-4] + tag + '.npz'
    np.savez_compressed(os.path.join(out_dir, name), **q)
    print(f'  wrote {name}')
