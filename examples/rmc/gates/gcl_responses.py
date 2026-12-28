"""Depletion responses with the geometric control lanes, against analog (round 19).

The responses of responses.py (RMC_RESPONSES: micro fission / absorption of fuel nuclides and the flux, per fuel
region) have the low part L_x,r = sum_g sigma_x,rg (a_s Phi_s,rg + a_f Phi_f,rg), with Phi the field's multigroup flux
accumulated over the run's rays: a run-level shared error, as the QOI lanes' was before round 15. The runs log the
multigroup lane integrals per generation (gcl_mg_I_gen [G, 2, J, NG]) beside the proxies (gcl_I_gen) and the track
lengths (lane_length_gen). Per region, tag and group, the flux error is regressed on the proxies' errors over the run's
generations and Phi is replaced by Phi - beta . (K - Kbar), Kbar from the geometry file (--kbar) or leave-one-out.

Per response: the per-region replica variance own / controlled, the reconstruction check of L against the logged
resp_L_gen, the mean against analog (analog divides the nuclide rate by its atom density, so both are micro), and the
FOM against analog by share rank (median region) and for the whole fuel.
    python gates/gcl_responses.py ANALOG_DIR ANALOG_GLOB PACK.npz [--kbar GEOMETRY_FILE.npz]
"""
import glob
import json
import os
import sys

import numpy as np

args = sys.argv[1:]
kfile = args.pop(args.index('--kbar') + 1) if '--kbar' in args else None
if '--kbar' in args:
    args.remove('--kbar')
adir, aglob, pack = args[:3]
d = dict(np.load(pack, allow_pickle=True))
labels = [str(x) for x in d['resp_labels'][0]]
if 'resp_rx_I_gen' in d:
    # lanes mode (round 21): per-response lane integrals [n, G, 2, J, NX]; the low part is then
    # sum_t a_t 4 pi V Phi_x, i.e. the multigroup formula with an identity 'group' table
    x = d['resp_rx_I_gen'].astype(float)
else:
    x = d['gcl_mg_I_gen'].astype(float)      # [n, G, 2, J, NG]
ln = d['lane_length_gen'].astype(float)      # [n, G, J]
Jc = d['gcl_I_gen'].astype(float)            # [n, G, NC, J]
V = d['lane_V'].astype(float)                # [n, J]
if 'resp_rx_I_gen' in d:
    NX_ = x.shape[-1]
    sig = np.broadcast_to(np.eye(NX_)[None, None], (x.shape[0], x.shape[3], NX_, NX_)).copy()
    print('responses on the QOI lanes (lanes mode)')
else:
    sig = d['resp_sig'].astype(float)        # [n, J, NG, NX]
n, G, _, J, NG = x.shape
NC = Jc.shape[2]
S = ln.sum(1)                                # [n, J]
Phi = x.sum(1) / S[:, None, :, None]         # [n, 2, J, NG] (ratio, per unit 4 pi V)
K = Jc.sum(1) / S[:, None, :]                # [n, NC, J]
if kfile:
    zf = np.load(kfile)
    rg = np.asarray(zf['ql_reg'])
    Kbar = np.broadcast_to((zf['J'][:, rg] / zf['len'][rg][None])[None], K.shape)
else:
    Kbar = (K.sum(0)[None] - K) / (n - 1)
Phit = Phi.copy()
r2 = []
for i in range(n):
    for j in range(J):
        w = Jc[i, :, :, j] - K[i, :, j][None, :] * ln[i, :, j][:, None]           # [G, NC]
        for t in range(2):
            u = x[i, :, t, j, :] - Phi[i, t, j, :][None, :] * ln[i, :, j][:, None]  # [G, NG]
            b = np.linalg.lstsq(w, u, rcond=1e-6)[0]                                # [NC, NG]
            Phit[i, t, j] = Phi[i, t, j] - (K[i, :, j] - Kbar[i, :, j]) @ b
            ok = (u ** 2).sum(0) > 0
            if ok.any():
                r2.append(np.median(1 - ((u - w @ b) ** 2).sum(0)[ok] / (u ** 2).sum(0)[ok]))
F = d['resp_F'].astype(float)                # [n, T]
T = F.shape[1]
a = np.stack([d['a_s'][:, -T:], d['a_f'][:, -T:]], 1).astype(float)              # [n, 2, T]
fac = 4 * np.pi * V                          # [n, J]


def L_of(P):
    # [n, T, J, NX] = sum_g sig[j,g,x] (a_s P_s + a_f P_f)[j,g] / F
    mix = np.einsum('ntk,nkjg->ntjg', a.transpose(0, 2, 1), P * fac[:, None, :, None])
    return np.einsum('ntjg,njgx->ntjx', mix, sig) / F[:, :, None, None]


L0, L1 = L_of(Phi), L_of(Phit)
Llog = d['resp_L_gen'].astype(float)
rec = np.nanmedian(np.abs(L0.sum(1) / np.where(Llog.sum(1) != 0, Llog.sum(1), np.nan) - 1))
DB = d['resp_D_gen'].astype(float) + d['resp_B_gen'].astype(float)
w = F / F.sum(1, keepdims=True)
R0 = np.einsum('nt,ntjx->njx', w, L0 + DB)
R1 = np.einsum('nt,ntjx->njx', w, L1 + DB)
t_rmc = float(np.nanmean(d['t_gen'][:, -T:]))
print(f'{os.path.basename(pack)}: {n} replicas, {J} regions, {NG} groups, {NC} proxies; L reconstruction median '
      f'|rel. error| {rec:.1e}; in-run R^2 of the multigroup flux error on the proxies, median {np.median(r2):.3f}')
A = sorted(glob.glob(os.path.join(adir, aglob)))
rows = [json.load(open(p)) for p in A]
rows = [r for r in rows if 'resp_mesh' in r]
Ta = rows[0]['batches'] - rows[0]['inactive'] if rows else 1
ta = np.mean([r['time_active'] for r in rows]) / Ta if rows else np.nan
print(f'analog: {len(rows)} replicas with the responses ({ta:.2f} s per active batch)')
print(f'{"response":12s} {"lane var ctl/own":>16s} {"mean vs analog":>15s} {"FOM own":>9s} {"FOM ctl":>9s} '
      f'{"whole own":>10s} {"whole ctl":>10s}   (FOM against analog: median region by share rank; whole fuel)')
for xi, lab in enumerate(labels):
    r0, r1 = R0[:, :, xi], R1[:, :, xi]
    keep = np.abs(r0.mean(0)) > 1e-3 * np.abs(r0.mean(0)).max()
    v0 = r0[:, keep].var(0, ddof=1); v1 = r1[:, keep].var(0, ddof=1)
    lane = np.median((L1[..., xi].mean(1)[:, keep]).var(0, ddof=1) / np.maximum((L0[..., xi].mean(1)[:, keep]).var(0, ddof=1), 1e-300))
    rv0 = v0 / r1[:, keep].mean(0) ** 2 * T; rv1 = v1 / r1[:, keep].mean(0) ** 2 * T
    W0, W1 = r0[:, keep].sum(1), r1[:, keep].sum(1)
    wv0 = W0.var(ddof=1) / W1.mean() ** 2 * T; wv1 = W1.var(ddof=1) / W1.mean() ** 2 * T
    out = f'{lab:12s} {lane:16.3f}'
    if rows and lab in rows[0]['resp_mesh']:
        Ar = np.array([r['resp_mesh'][lab] for r in rows])
        ka = Ar.mean(0) > 1e-3 * Ar.mean(0).max()
        Ar = Ar[:, ka]
        arv = Ar.var(0, ddof=1) / Ar.mean(0) ** 2 * Ta
        Aw = Ar.sum(1); awv = Aw.var(ddof=1) / Aw.mean() ** 2 * Ta
        dm = W1.mean() - Aw.mean(); sd = np.sqrt(W1.var(ddof=1) / n + Aw.var(ddof=1) / len(Aw))
        fa = 1 / (np.sort(arv / 1) * ta)          # analog per region, ordered by share below
        sa = np.argsort(Ar.mean(0)); sr = np.argsort(r1[:, keep].mean(0))
        m = min(len(sa), len(sr))
        ia = sa[np.linspace(0, len(sa) - 1, m).astype(int)]; ir = sr[np.linspace(0, len(sr) - 1, m).astype(int)]
        f0 = np.median((arv[ia] * ta) / (rv0[ir] * t_rmc)); f1 = np.median((arv[ia] * ta) / (rv1[ir] * t_rmc))
        out += (f' {dm / sd:+14.2f}s {f0:9.2f} {f1:9.2f} {awv * ta / (wv0 * t_rmc):10.2f} {awv * ta / (wv1 * t_rmc):10.2f}'
                f'   whole: RMC {W1.mean():.6g} ({int(keep.sum())} regions), analog {Aw.mean():.6g} ({int(ka.sum())}), '
                f'{100 * dm / Aw.mean():+.3f}%')
    else:
        out += f' {"no analog":>15s} relvar/gen median region {np.median(rv0):.2e} -> {np.median(rv1):.2e}'
    print(out)
np.savez_compressed(pack[:-4] + 'RC.npz', R_own=R0, R_ctl=R1, labels=np.array(labels), t=t_rmc)
