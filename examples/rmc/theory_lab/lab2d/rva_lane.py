"""Lane cost of the control's mean. Random points and directions with exact line flux (one trace each): the
field response <Sigma_c8 1_j, psi~>, the control mean <K^+ u_j, psi~ - psi_s> (pointwise flux defect, the stored
flux as control with known mean <u_j, q~>), and their sum. Per-trace variance -> information per trace against
analog, energies drawn from a density proportional to the estimator's own magnitude (pilot)."""
import os, time, json
os.environ.setdefault('OMP_NUM_THREADS', '2')
import numpy as np, lab2d as l2, rmc_vs_analog as rv
import rva_ceiling_lib as cl

L, B, a, R, vA, F0, cc2, c4, imp, prep, adj = cl.setup()
ns, ne, NT = L.NS, L.grid.n, rv.NT
h = L.P / 2
Su = adj['S']                                          # K^+ u_j per ring, isotropic (NT, ns, ne)
frac = adj['frac']
Qt = L.field_table([cc2])
rng = np.random.default_rng(7)


def draw(n, pe):
    u = rng.random((3 * n, 2)) * h
    x, y = np.maximum(u[:, 0], u[:, 1]), np.minimum(u[:, 0], u[:, 1])
    x, y = x[:n], y[:n]
    mu = rng.random(n); az = 2 * np.pi * rng.random(n); sn = np.sqrt(1 - mu * mu)
    om = np.stack([sn * np.cos(az), sn * np.sin(az), mu], -1)
    e = rng.choice(ne, n, p=pe).astype(np.int32)
    return dict(x=x, y=y, om=om, e=e)


def values(st, pe):
    L._bind(Qt)
    psi_t = L.trace(st['x'], st['y'], st['om'], st['e'])[:, 0]
    psi_s = L.local_value(cc2['psi'], st)
    s = np.searchsorted(L.rs, np.hypot(st['x'], st['y']))
    w = (h * h / 2) * 4 * np.pi / pe[st['e']]          # sector area x 4 pi / p(e)
    fuel = L.mat[s] == 0
    # ring weight of the point: ring by radius
    rr = np.hypot(st['x'], st['y']); ring = np.searchsorted(B.rt, rr)
    lval = np.zeros((len(rr), NT)); m = ring < NT
    lval[np.arange(len(rr))[m], ring[m]] = (L.sigc8[st['e']] * psi_t * w)[m]
    dval = (Su[:, s, st['e']].T * ((psi_t - psi_s) * w)[:, None])
    return lval, dval


# pilot for energy densities
pe0 = np.ones(ne) / ne
st = draw(40000, pe0)
lv, dv = values(st, pe0)
out = {}
for name, f in (('field response L_j', lambda l, d: l), ('control mean <u_j, r>', lambda l, d: d),
                ('sum L_j + <u_j, r>', lambda l, d: l + d)):
    mag = np.bincount(st['e'], np.sqrt((f(lv, dv) ** 2).sum(1)) , minlength=ne) / np.maximum(np.bincount(st['e'], minlength=ne), 1)
    pe = mag / mag.sum() * 0.9 + 0.1 / ne
    t0 = time.time()
    st2 = draw(200000, pe)
    l2v, d2v = values(st2, pe)
    tt = (time.time() - t0) / 200000
    v = f(l2v, d2v)
    mean = v.mean(0) * 8; var1 = v.var(0) * 64          # x 8: full cell from the 1/8 sector
    info = vA / (var1 / R ** 2)
    out[name] = dict(mean_over_R=(mean / R).tolist(), info_per_trace=info.tolist(), us_per_trace=tt * 1e6)
    print(f'{name:28s} mean/R median {np.median(mean / R):+.4f}  info per trace median {np.median(info):8.3f}  '
          f'({tt * 1e6:.1f} us per trace incl. sampling)  rings {np.round(info, 2)}', flush=True)
json.dump(out, open('_rva_lane.json', 'w'), indent=1)
