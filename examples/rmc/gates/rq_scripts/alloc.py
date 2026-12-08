import numpy as np
d = np.load('/home/claude/vwork/rq/lab4_dump.npz')
w, var, fac, G, E, mat = d['w'], d['var'], d['fac'], d['G'], d['E'], d['mat']
n, M0 = int(d['n']), int(d['M'])
ok = np.isfinite(w) & np.isfinite(var)
w, var, fac, G, E, mat = w[ok], var[ok], fac[ok], G[ok], E[ok], mat[ok]
vw = var * fac ** 2                       # line variance of the weight at M0 lines
Y = (w[:, None] * G).sum(0)
scale = np.abs(G).sum(0) / len(w)         # per-region normalization (mean response)
x2 = ((w[:, None] * G) ** 2 / scale ** 2).mean(1)      # per-state second moment, region-averaged
l = (vw[:, None] * G ** 2 / scale ** 2).mean(1)         # its line part at M0 lines
s = x2 - l                                              # structural part (single-state, noisy)
print('total second moment', x2.sum(), 'line share', l.sum() / x2.sum())
c0, cl = 343e-6, 33e-6
T_other = 22.0
Nprod = 16000
def fom(Mi, Nz=None):
    # variance per generation (relative units) and time per generation for a
    # policy Mi (array over the dump's states) at Nz states (scaled)
    V = (s + l * M0 / Mi).sum() / len(s)              # per-state mean second moment
    cost_state = (c0 + cl * Mi).mean()
    best = None
    for Nz_ in ([Nz] if Nz else np.linspace(4000, 64000, 61)):
        T = T_other + Nz_ * cost_state
        f = 1.0 / (V / Nz_ * T)
        if best is None or f > best[0]:
            best = (f, Nz_, T)
    return best
base = fom(np.full(len(s), M0), Nprod)
print('production M=16 Nz=16000: T %.1f s' % base[2])
for M in (4, 8, 12, 16, 24, 32):
    f = fom(np.full(len(s), float(M)))
    print('fixed M=%2d: best Nz %6d  FOM/prod %.3f   (at Nz=16000: %.3f)' % (M, f[1], f[0] / base[0], fom(np.full(len(s), float(M)), Nprod)[0] / base[0]))
# cell policy: M ~ sigma/|D| per (material, energy cell 8/decade)
key = mat.clip(0, 1) * 100 + np.clip(np.floor(8 * (np.log10(np.maximum(E, 1e-5)) + 5)), 0, 99).astype(int)
K = 200
S_c = np.bincount(key, weights=s, minlength=K)
L_c = np.bincount(key, weights=l, minlength=K)
C_c = np.bincount(key, minlength=K)
# cost-optimal per cell: minimize (S + L M0/M)(c0 + cl M) per state -> M* = sqrt(M0 L c0 / (S cl))
Ms = np.sqrt(M0 * np.maximum(L_c, 0) * c0 / (np.maximum(S_c, 1e-30) * cl))
Mi = np.clip(Ms[key], 2, 128)
f = fom(Mi)
print('cell optimum (in-sample): mean M %.1f  best Nz %d  FOM/prod %.3f' % (Mi.mean(), f[1], f[0] / base[0]))
# same shape normalized to mean 16
for mean in (8, 12, 16):
    Mi2 = np.clip(np.round(Ms[key] * mean / Ms[key].mean()), 2, 64)
    f = fom(Mi2)
    print('cell shape, mean %2d: FOM/prod %.3f (best Nz %d), at Nz=16000 %.3f' % (mean, f[0] / base[0], f[1], fom(Mi2, Nprod)[0] / base[0]))
# sigma/|D| policy as in production (lagged stats), mean 16
sig = np.sqrt(np.bincount(key, weights=vw / fac ** 2 * M0, minlength=K) / np.maximum(C_c, 1))
dd = np.sqrt(np.maximum(np.bincount(key, weights=(w / fac) ** 2 - vw / fac ** 2, minlength=K) / np.maximum(C_c, 1), 1e-30))
fr = np.where(C_c > 20, sig / dd, np.nan); fr = np.where(np.isfinite(fr), fr, np.nanmedian(fr))
for mean in (8, 12, 16):
    Mi3 = np.clip(np.round(M0 * fr[key] / fr[key].mean() * mean / M0), 4, 64)
    f = fom(Mi3)
    print('sigma/|D| policy, mean %2d: FOM/prod %.3f (best Nz %d), at Nz=16000 %.3f' % (mean, f[0] / base[0], f[1], fom(Mi3, Nprod)[0] / base[0]))
print('line share by material: fuel %.2f moderator %.2f' % (l[mat == 0].sum() / x2[mat == 0].sum(), l[mat != 0].sum() / x2[mat != 0].sum()))
print('--- fixed-budget allocations, M ~ sqrt(line contribution), Nz = 16000')
lc_mean = L_c / np.maximum(C_c, 1)
for mean in (12, 16, 24, 32):
    raw = np.sqrt(np.maximum(lc_mean[key], 0))
    Mi4 = np.clip(np.round(raw / raw.mean() * mean), 2, 128)
    print('cell sqrt(l), mean %2d (realized %.1f): FOM/prod %.3f' % (mean, Mi4.mean(), fom(Mi4, Nprod)[0] / base[0]))
    raw5 = np.sqrt(np.maximum(l, 0))
    Mi5 = np.clip(np.round(raw5 / raw5.mean() * mean), 2, 256)
    print('   state oracle sqrt(l_i), mean %2d: FOM/prod %.3f' % (mean, fom(Mi5, Nprod)[0] / base[0]))
print('--- cross-validated (fit on half A, evaluate on half B), mean 16')
rr = np.hypot(d['r'][ok][:, 0], d['r'][ok][:, 1])
redges = np.array([0, 0.2, 0.3, 0.37, 0.4096, 0.5, 0.6, 0.7, 1.0])
rcls = np.clip(np.searchsorted(redges, rr) - 1, 0, len(redges) - 2)
rng = np.random.default_rng(5)
half = rng.random(len(l)) < 0.5
ebin8 = np.clip(np.floor(8 * (np.log10(np.maximum(E, 1e-5)) + 5)), 0, 99).astype(int)
ebin4 = ebin8 // 2
keys = {'mat x E8': mat.clip(0, 1) * 100 + ebin8,
        'mat x E4': mat.clip(0, 1) * 100 + ebin4,
        'radial x E4': rcls * 100 + ebin4,
        'radial x E8': rcls * 100 + ebin8,
        'radial': rcls}
def evalpol(key, fitmask, evalmask, mean=16):
    KK = key.max() + 1
    Lc = np.bincount(key[fitmask], weights=l[fitmask], minlength=KK)
    Cc = np.bincount(key[fitmask], minlength=KK)
    lm = np.where(Cc > 10, Lc / np.maximum(Cc, 1), np.nan)
    lm = np.where(np.isfinite(lm), lm, np.nanmedian(lm))
    raw = np.sqrt(np.maximum(lm[key[evalmask]], 0))
    Mi = np.clip(np.round(raw / raw.mean() * mean), 4, 64)
    ss, ll = s[evalmask], l[evalmask]
    V = (ss + ll * M0 / Mi).mean()
    V0 = (ss + ll).mean()
    C = (c0 + cl * Mi).mean()
    C0_ = c0 + cl * M0
    T = T_other + Nprod * C
    T0 = T_other + Nprod * C0_
    return (V0 * T0) / (V * T), Mi.mean()
for nm, key in keys.items():
    a1, m1 = evalpol(key, half, ~half)
    a2, m2 = evalpol(key, ~half, half)
    print('%-12s cells %4d  FOM/prod  A->B %.3f  B->A %.3f' % (nm, len(np.unique(key)), a1, a2))
print('--- production policy: proxy l = var(w) imp^2 per (material, E4), cross-validated')
imp = d['imp'][ok]
lp = vw * imp ** 2
for keyname in ('mat x E4', 'mat x E8', 'radial x E4'):
    key = keys[keyname]
    for fitm, evm in ((half, ~half), (~half, half)):
        KK = key.max() + 1
        Lc = np.bincount(key[fitm], weights=lp[fitm], minlength=KK); Cc = np.bincount(key[fitm], minlength=KK)
        lm = np.where(Cc > 10, Lc / np.maximum(Cc, 1), np.nan); lm = np.where(np.isfinite(lm), lm, np.nanmedian(lm))
        raw = np.sqrt(lm[key[evm]]); Mi = np.clip(np.round(raw / raw.mean() * 16), 4, 64)
        ss, ll = s[evm], l[evm]
        V = (ss + ll * M0 / Mi).mean(); V0 = (ss + ll).mean()
        T = T_other + Nprod * (c0 + cl * Mi).mean(); T0 = T_other + Nprod * (c0 + cl * M0)
        print('  %-12s FOM/prod %.3f  (mean M %.1f)' % (keyname, (V0 * T0) / (V * T), Mi.mean()))
print('corr(log l, log lp) per state', np.corrcoef(np.log(np.maximum(l,1e-30)), np.log(np.maximum(lp,1e-30)))[0,1])
