"""The control's mean from the field alone (no residual states), and the exactness check.

For a control u_j in the field's span, <u_j, r> = <u_j, K(Pi psi~ - psi_s)>: the u-weighted emission of the
field's own projection error, a deterministic integral of the field's line flux (in production: one more lane
response, <K^+ u_j, psi~> - <u_j, q~>). Computed here by quadrature at two resolutions. Then the controlled
estimate <u_j, r>_det + mean(r (Y - u)/p) must agree with the plain estimate mean(r Y / p), and the
deterministic term alone is the field's first-order (dual-weighted) correction."""
import os, sys, time, json
os.environ.setdefault('OMP_NUM_THREADS', '2')
import numpy as np, lab2d as l2, rmc_vs_analog as rv
import rva_ceiling_lib as cl

NS = 40000; NT = rv.NT
L, B, a, R, vA, F0, cc2, c4, imp, prep, adj = cl.setup()
ns, ne = L.NS, L.grid.n
quads = [tuple(int(v) for v in q.split(',')) for q in os.environ.get('QUADS', '2,3,8,24;2,4,16,32').split(';')]
Qt = L.field_table([cc2])
res = {}
Pis = {}
for (nr, nph, npol, naz) in quads:
    f = f'_pipsi_CC2_{nr}{nph}{npol}{naz}.npy'
    if os.path.exists(f):
        Pis[(nr, nph, npol, naz)] = np.load(f); continue
    S = l2._march_setup(L, 2, nr, nph, npol, naz)
    L._bind(Qt)
    Pi = np.zeros((ns, ne, S['nk']))
    t0 = time.time()
    for e in range(ne):
        vals = L.trace(S['xs'], S['ys'], S['om'], np.full(len(S['xs']), e, np.int32))[:, 0].reshape(S['npnt'], S['nd'])
        Pi[:, e, :] = S['Wsh'] @ (vals @ S['proj'])
        if e % 300 == 0:
            print(f'  quad {nr},{nph},{npol},{naz}: bin {e} {time.time() - t0:.0f} s', flush=True)
    np.save(f, Pi); Pis[(nr, nph, npol, naz)] = Pi
psi = cc2['psi']
# normalization check of the deterministic contraction against the sample: <u, q~>
st, pb, h1, G, r1, r2 = cl.sample(L, B, cc2, 'CC2', NS, imp, adj)
cell = st['cell']; sh = cell // ne; eb = cell % ne
u = adj['imp'][:, sh, eb].T                                         # isotropic adjoint-march control
qloc = L.local_value(cc2['qs'], st)
mc_uq = (qloc[:, None] * u / pb[:, None]).mean(0)
det_uq = np.array([(L.area[:, None] * adj['imp'][j] * cc2['qs'][:, :, 0]).sum() for j in range(NT)])
c = np.median(mc_uq / det_uq)
print('normalization <u,q>: MC/det per ring', np.round(mc_uq / det_uq, 4), ' using', c)
y = np.load('_ytrue_CC2.npz'); Yt = 0.5 * (y['Ya'] + y['Yb'])
rbar = 0.5 * (r1 + r2)
plain = ((rbar / pb)[:, None] * Yt).mean(0)
plain_se = ((rbar / pb)[:, None] * Yt).std(0) / np.sqrt(len(pb))
rem = ((rbar / pb)[:, None] * (Yt - u)).mean(0)
rem_se = ((rbar / pb)[:, None] * (Yt - u)).std(0) / np.sqrt(len(pb))
mc_ur = ((rbar / pb)[:, None] * u).mean(0)
print('plain delta/R     ', np.round(plain / R, 5), '+-', np.round(plain_se / R, 5))
print('MC <u,r>/R        ', np.round(mc_ur / R, 5))
for qd, Pi in Pis.items():
    err = Pi - psi
    rel = np.abs(err[..., 0]).sum() / np.abs(psi[..., 0]).sum()
    em = L.emission(err)[..., 0]                                    # K(Pi psi~ - psi_s), isotropic part
    det_ur = c * np.array([(L.area[:, None] * adj['imp'][j] * em).sum() for j in range(NT)])
    tot = det_ur + rem
    print(f'quad {qd}: |Pi psi~ - psi_s|/|psi_s| (L=0) {rel:.2e}')
    print('   det <u,r>/R    ', np.round(det_ur / R, 5))
    print('   controlled     ', np.round(tot / R, 5), '+-', np.round(rem_se / R, 5))
    print('   (controlled - plain)/se_plain', np.round((tot - plain) / plain_se, 2))
    res[str(qd)] = dict(rel_proj_err=float(rel), det_ur=(det_ur / R).tolist(), controlled=(tot / R).tolist())
res.update(plain=(plain / R).tolist(), plain_se=(plain_se / R).tolist(), rem_se=(rem_se / R).tolist(),
           mc_ur=(mc_ur / R).tolist(), norm=float(c))
json.dump(res, open('_rva_dwr.json', 'w'), indent=1)
