"""Figures of reports/RMC_Twenty_Report.tex from the rod-lattice results (tilt.json, cmfd.json, scan_p07.json).

    python3 figures.py OUTDIR
"""
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

out = sys.argv[1] if len(sys.argv) > 1 else '.'
os.makedirs(out, exist_ok=True)
INK, MUTED, GRID = '#1f2328', '#59636e', '#d0d7de'
C1, C2, C3 = '#2563eb', '#d97706', '#0f766e'      # categorical slots in fixed order
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'xtick.color': MUTED,
                     'ytick.color': MUTED, 'axes.spines.top': False, 'axes.spines.right': False})

# --- 1. retention of a slow-mode error: prediction lambda^n averaged over the active window, and data
L, DR = 20.7, 0.972
tau = L / (1 - DR)
lam = 1 - 1 / tau
t = json.load(open('tilt.json'))
c = json.load(open('cmfd.json'))
eps = 0.02
base = t['t0_short']['c1_mean']
fig, ax = plt.subplots(figsize=(5.2, 3.0))
n0 = np.arange(0, 3001)
win = 300
pred = (lam ** n0 - lam ** (n0 + win)) / (win * (1 - lam))
ax.plot(n0, pred, color=C1, lw=2, label=r'predicted, $\tau_s=L/(1-{\rm DR})=740$')
for key, n_start, lab in (('t2_short', 40, None), ('t2_long', 2000, None)):
    r = (t[key]['c1_mean'] - base) / eps
    se = np.hypot(t[key]['c1_se'], t['t0_short']['c1_se']) / eps
    ax.errorbar([n_start], [r], yerr=[se], fmt='o', ms=6, color=INK, ecolor=INK, capsize=3, lw=1.2)
for key, mk in (('cmfd2_tilt64', 's'), ('cmfd_tilt64_e10', 'D')):
    if key in c:
        r = (c[key]['c1_mean'] - base) / eps
        se = np.hypot(c[key]['c1_se'], t['t0_short']['c1_se']) / eps
        ax.errorbar([40], [r], yerr=[se], fmt=mk, ms=6, color=C2, ecolor=C2, capsize=3, lw=1.2)
ax.annotate('plain RMC', (40, 0.73), xytext=(250, 0.82), color=INK, fontsize=8, arrowprops=dict(arrowstyle='-', color=MUTED, lw=0.8))
ax.annotate('with coarse rebalance', (40, 0.0), xytext=(250, -0.11), color=C2, fontsize=8, arrowprops=dict(arrowstyle='-', color=C2, lw=0.8))
ax.axhline(0, color=GRID, lw=0.8, zorder=0)
ax.set_xlabel('first active generation (300 active generations)')
ax.set_ylabel('fraction of the field error kept')
ax.set_xlim(-50, 2600); ax.set_ylim(-0.15, 1.0)
ax.legend(frameon=False, fontsize=8, loc='upper right')
fig.tight_layout(); fig.savefig(os.path.join(out, 'twenty_retention.pdf')); plt.close(fig)

# --- 2. per-pin FOM against plain analog, by size
s = json.load(open('scan_p07.json'))
rows = [('RMC, no rebalance (exact field)', C1, {N: s[str(N)]['fom_pin_median'] for N in (16, 64, 128) if str(N) in s}),
        ('analog with CMFD', C3, {N: c[k]['fom_pin_median'] for N, k in ((16, 'an16_cmfd'), (64, 'an64_cmfd'), (128, 'an128_cmfd')) if k in c}),
        ('RMC with coarse rebalance (fission source)', C2, {N: c[k]['fom_pin_median'] for N, k in ((16, 'rmc16_cmfd2'), (64, 'cmfd2_tilt64'), (128, 'rmc128_cmfd2')) if k in c})]
fig, ax = plt.subplots(figsize=(5.2, 3.0))
Ns = [16, 64, 128]
w = 0.26
for i, (lab, col, d) in enumerate(rows):
    xs = [j + (i - 1) * w for j, N in enumerate(Ns) if N in d]
    ys = [d[N] for N in Ns if N in d]
    ax.bar(xs, ys, width=w - 0.03, color=col, label=lab)
    for x_, y_ in zip(xs, ys):
        ax.text(x_, y_ * 1.08, f'{y_:.0f}' if y_ >= 10 else f'{y_:.1f}', ha='center', va='bottom', fontsize=7, color=INK)
ax.set_yscale('log')
ax.set_xticks(range(len(Ns)), [f'{N} pins\nDR {d}' for N, d in zip(Ns, (0.664, 0.972, 0.993))])
ax.set_ylabel('per-pin FOM / plain analog')
ax.axhline(1, color=MUTED, lw=0.8, ls=':')
ax.legend(frameon=False, fontsize=7, loc='upper left')
fig.tight_layout(); fig.savefig(os.path.join(out, 'twenty_fom.pdf')); plt.close(fig)
print('figures written to', out)
