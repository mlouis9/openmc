import numpy as np, json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm, LogNorm

C = dict(blue='#2a78d6', orange='#eb6834', aqua='#1baf7a', yellow='#eda100', magenta='#e87ba4',
         green='#008300', violet='#6250d6', red='#e34948', gray='#8c8b86', ink='#0b0b0b', ink2='#52514e')
SER = [C[k] for k in ('blue', 'orange', 'aqua', 'yellow', 'magenta', 'green', 'violet', 'red')]
DIV = LinearSegmentedColormap.from_list('div', ['#1d5aa3', '#2a78d6', '#9cc0ea', '#e9e8e4', '#f2a5a4', '#e34948', '#a8302f'])
SEQ = LinearSegmentedColormap.from_list('seq', ['#f3f7fc', '#9cc0ea', '#2a78d6', '#173f73'])
plt.rcParams.update({'font.size': 8, 'axes.titlesize': 8.5, 'axes.labelsize': 8, 'legend.fontsize': 7,
                     'xtick.labelsize': 7, 'ytick.labelsize': 7, 'axes.edgecolor': '#52514e',
                     'axes.linewidth': 0.6, 'xtick.color': '#52514e', 'ytick.color': '#52514e',
                     'axes.labelcolor': '#0b0b0b', 'grid.color': '#e6e5e0', 'grid.linewidth': 0.5,
                     'axes.grid': True, 'axes.axisbelow': True, 'lines.linewidth': 1.2,
                     'legend.frameon': False, 'savefig.bbox': 'tight', 'savefig.dpi': 200,
                     'pdf.fonttype': 42, 'font.family': 'DejaVu Sans'})
OUT = '/home/claude/vwork/figs/out'
import os; os.makedirs(OUT, exist_ok=True)
R_FUEL, PITCH = 0.4096, 1.26
RD = '/home/claude/vwork/rdata'
R7 = '/home/claude/vwork/r7'

def save(fig, name):
    fig.savefig(f'{OUT}/{name}.pdf'); fig.savefig(f'{OUT}/{name}.png'); plt.close(fig)

def pin_outline(ax, lw=0.6):
    t = np.linspace(0, 2 * np.pi, 200)
    ax.plot(R_FUEL * np.cos(t), R_FUEL * np.sin(t), color=C['ink2'], lw=lw)
    ax.set_xlim(-PITCH / 2, PITCH / 2); ax.set_ylim(-PITCH / 2, PITCH / 2); ax.set_aspect('equal')
    ax.grid(False)

def field():
    return np.load(f'{RD}/field.npz')

def region_geometry(F):
    rm = F['regmap']; g = F['grid']; X, Y = np.meshgrid(g, g)
    R = len(F['V'])
    cnt = np.bincount(rm.ravel()[rm.ravel() >= 0], minlength=R)
    cx = np.bincount(rm.ravel()[rm.ravel() >= 0], weights=X.ravel()[rm.ravel() >= 0], minlength=R) / np.maximum(cnt, 1)
    cy = np.bincount(rm.ravel()[rm.ravel() >= 0], weights=Y.ravel()[rm.ravel() >= 0], minlength=R) / np.maximum(cnt, 1)
    return cx, cy, np.hypot(cx, cy)

def map2d(ax, xy, w, bins=72, lim=PITCH / 2, vmax=None, cmap=DIV, signed=True):
    """Signed weight per unit area (summed over z) on an x-y grid."""
    H, xe, ye = np.histogram2d(xy[:, 0], xy[:, 1], bins=bins, range=[[-lim, lim], [-lim, lim]], weights=w)
    H = H / ((xe[1] - xe[0]) * (ye[1] - ye[0]))
    if vmax is None:
        vmax = np.percentile(np.abs(H[H != 0]), 99) if (H != 0).any() else 1.0
    if signed:
        im = ax.imshow(H.T, origin='lower', extent=[-lim, lim, -lim, lim], cmap=cmap,
                       norm=TwoSlopeNorm(0.0, -vmax, vmax), interpolation='nearest')
    else:
        im = ax.imshow(H.T, origin='lower', extent=[-lim, lim, -lim, lim], cmap=SEQ, vmin=0, vmax=vmax,
                       interpolation='nearest')
    pin_outline(ax)
    ax.set_xticks([-0.6, 0, 0.6]); ax.set_yticks([-0.6, 0, 0.6])
    return im, vmax

def lethargy_hist(E, w, edges):
    h = np.histogram(E, bins=edges, weights=w)[0]
    return h / np.diff(np.log(edges))
