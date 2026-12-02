"""Line noise against structure of the add-back defect from RMC_HYB_DUMP + RMC_HYB_DUMP2 dumps:
python addback_line_noise.py PREFIX [SKIP]."""
import glob, sys, numpy as np
fs = sorted(glob.glob(sys.argv[1] + '_*.npz'))[int(sys.argv[2]) if len(sys.argv) > 2 else 2:]
RF = 0.4096
bands = [(1e-5, 1), (1, 1e3), (1e3, 1e5), (1e5, 2e7)]
acc = np.zeros((2, 4, 4))   # mat, band, [E|D|, E|Dbar|, noise var, struct var]
for f in fs:
    g = np.load(f)
    ok = np.isfinite(g['dens']) & (g['dens'] > 0)
    D1, D2, dn, E = g['D'][ok], g['D2'][ok], g['dens'][ok], g['E'][ok]
    fu = np.hypot(g['r'][ok, 0], g['r'][ok, 1]) < RF
    for mi, m in enumerate((fu, ~fu)):
        for bi, (lo, hi) in enumerate(bands):
            s = m & (E >= lo) & (E < hi)
            w1, w2 = D1[s] / dn[s], D2[s] / dn[s]
            acc[mi, bi, 0] += np.abs(w1).sum()
            acc[mi, bi, 1] += np.abs(0.5 * (w1 + w2)).sum()
            acc[mi, bi, 2] += 0.5 * ((w1 - w2) ** 2).sum()      # line-noise second moment
            acc[mi, bi, 3] += (w1 * w2).sum()                   # structure second moment
tot = acc[:, :, 0].sum()
print(f'{len(fs)} generations; injection L1 shares and second moments (noise / total)')
for mi, mn in enumerate(('fuel', 'mod')):
    for bi, (lo, hi) in enumerate(bands):
        a = acc[mi, bi]
        print(f'  {mn:4s} {lo:8.0e}-{hi:8.0e}  L1 share {a[0]/tot:.3f}  L1(avg of 2)/L1 {a[1]/max(a[0],1e-300):.3f}  '
              f'noise share of 2nd moment {a[2]/max(a[2]+a[3],1e-300):.3f}')
a = acc.sum((0, 1))
print(f'  all: L1(avg2)/L1 {a[1]/a[0]:.3f}  noise share of 2nd moment {a[2]/(a[2]+a[3]):.3f}')
