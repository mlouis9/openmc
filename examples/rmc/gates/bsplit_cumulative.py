"""Cumulative variance of the bank lineage classes (RMC_B_SPLIT output): python bsplit_cumulative.py PREFIX SKIP."""
import numpy as np, sys
tag = sys.argv[1]; g0 = int(sys.argv[2])
d = np.load(f'{tag}_bsplit.npz'); ev = d['ev'][g0:]
tot = ev.sum(1); sd = tot.std(0); reg = np.where(sd > 0.05 * sd.max())[0]
Vt = tot[:, reg].var(0)
order = [0, 1, 2, 3, 4, 5, 6]
names = ['hyb0', 'rays0', 'T34', 'a1', 'a2-3', 'a4-7', 'a8+']
acc = np.zeros_like(ev[:, 0, reg])
for c in order:
    acc = acc + ev[:, c, reg]
    print('  cumulative through %-6s var/total %.3f' % (names[c], (acc.var(0) / Vt).mean()))
# without hyb0
rest = tot[:, reg] - ev[:, 0, reg]
print('  all but hyb0 var/total %.3f; corr(hyb0, rest) %.3f' % ((rest.var(0) / Vt).mean(),
      np.mean([np.corrcoef(ev[:, 0, j], rest[:, j])[0, 1] for j in range(len(reg))])))
