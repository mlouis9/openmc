"""FOM relative to analog for the iteration runs (summary.json from collect.py)."""
import json, sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
S = json.load(open(sys.argv[1]))
rows = [('band: forward', 'fwd', 0), ('band: backward, carve-out', 'bwc', 0),
        ('band: backward 4000x16', 'bwc_z4k', 0), ('band: hybrid traced, d=8', 'hyb8', 0),
        ('band: hybrid table, d=4', 'hyb_tab4', 0),
        ('MG: forward', 'mg_fwd_cb', 1), ('MG: backward, carve-out', 'mg_bwc_cb', 1),
        ('MG: hybrid table, d=4', 'mg_hyb_tab', 1), ('MG: combined', 'mg_combo', 1)]
col = ['#2a78d6', '#eb6834']
fig, ax = plt.subplots(figsize=(6.4, 3.4), dpi=200)
ys = list(range(len(rows)))[::-1]
for y, (lab, key, grp) in zip(ys, rows):
    v = S[key]['fom']
    ax.barh(y, v, height=0.55, color=col[grp], edgecolor='white', linewidth=1)
    ax.text(v + 0.006, y, f'{v:.2f}', va='center', fontsize=7.5, color='#0b0b0b')
ax.set_yticks(ys)
ax.set_yticklabels([r[0] for r in rows], fontsize=8, color='#0b0b0b')
ax.set_xlabel('FOM of the eigenvalue relative to analog', fontsize=8, color='#52514e')
ax.tick_params(axis='x', labelsize=7.5, colors='#52514e')
for s in ('top', 'right'):
    ax.spines[s].set_visible(False)
ax.spines['left'].set_color('#c3c2b7'); ax.spines['bottom'].set_color('#c3c2b7')
ax.xaxis.grid(True, color='#e6e5e0', linewidth=0.6); ax.set_axisbelow(True)
ax.set_xlim(0, 0.53)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=col[0], label='band field'), Patch(color=col[1], label='MG field')],
          fontsize=7.5, frameon=False, loc='lower right')
fig.tight_layout()
fig.savefig(sys.argv[2])
