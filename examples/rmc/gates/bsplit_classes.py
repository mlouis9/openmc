"""Pin-noise shares of the bank lineage classes (RMC_B_SPLIT output): python bsplit_classes.py PREFIX SKIP
(PREFIX_bsplit.npz)."""
import numpy as np, sys
tag = sys.argv[1]
d = np.load(f'{tag}_bsplit.npz'); ev = d['ev']; W = d['W']
g0 = int(sys.argv[2]) if len(sys.argv) > 2 else 6
ev, W = ev[g0:], W[g0:]
tot = ev.sum(1)                       # [g, R]
# fuel regions: those with large mean |tot| relative... use the regions with nonzero ev variance
sd_tot = tot.std(0)
names = ['inj-hyb a0', 'inj-rays a0', 'inj-T34 a0', 'age1', 'age2-3', 'age4-7', 'age8+', 'other']
# normalization: physical fission per region unknown here; report variance shares
reg = np.where(sd_tot > 0.05 * sd_tot.max())[0]
V = ev[:, :, reg].var(0)               # [8, R]
Vt = tot[:, reg].var(0)
print(tag, 'gens', len(ev), 'regions', len(reg))
for c in range(8):
    print('  %-12s W %.3f  var share %.3f  mean/sd %.2f' % (names[c], W[:, c].mean(), (V[c] / Vt).mean(),
          np.mean(np.abs(ev[:, c, reg].mean(0)) / np.sqrt(V[c] + 1e-300))))
print('  sum of class var / total var %.3f' % (V.sum(0) / Vt).mean())
