import sys, os, math
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ledger import L, derived, RNORM, CHAIN_G126, CHAIN_WATER, CHAIN_G30, CHAIN_FAST

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'); os.makedirs(OUT, exist_ok=True)
C = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#6250d6', '#e34948', '#e87ba4', '#008300']
INK, MUTED, GRID = '#0b0b0b', '#52514e', '#e6e6e3'
plt.rcParams.update({'font.size': 8.5, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6, 'axes.edgecolor': MUTED,
                     'axes.labelcolor': INK, 'xtick.color': MUTED, 'ytick.color': MUTED,
                     'legend.frameon': False, 'lines.linewidth': 1.6, 'figure.dpi': 150,
                     'font.family': 'serif', 'mathtext.fontset': 'cm'})

CLS = {  # class -> (label, colour, marker)
    'weight': ('lowers bank or injected weight', C[0], 'o'),
    'clustering': ('spreads injection over more states', C[2], 's'),
    'sampling': ('flight or bank sampling', C[3], 'D'),
    'tally': ('tally estimator', C[1], '^'),
    'allocation': ('importance allocation', C[4], 'v'),
    'field': ('low-order field', C[5], 'P'),
    'cost': ('cost per generation', MUTED, 'X'),
    'structure': ('analog completion', C[6], 'h'),
    'exactness': ('exactness fix', C[7], '*'),
    'correlation': ('amplitude persistence', C[7], 'p'),
    'estimator': ('eigenvalue estimators', C[7], '<'),
}

# ---------- Figure 1: predicted against measured ----------
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.9))
for e in L:
    d = derived(e)
    lab, col, mk = CLS[e['cls']]
    # variance ratio (new/old) predicted from W^2, measured incl. tau (cost removed)
    vp = 1.0 / d['FW']; vm = d['Ft'] / d['meas']
    kw = dict(s=30, marker=mk, zorder=3)
    if e['q'] == 'k': kw.update(facecolor='none', edgecolor=col, linewidth=1.0)
    else: kw.update(color=col, edgecolor='white', linewidth=0.4)
    axs[0].scatter(vp, vm, **kw); axs[1].scatter(d['pred'], d['meas'], **kw)
for ax, lo, hi in [(axs[0], 0.02, 12), (axs[1], 0.05, 40)]:
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    xx = np.array([lo, hi]); ax.plot(xx, xx, color=MUTED, lw=0.8)
    ax.plot(xx, 3 * xx, color=MUTED, lw=0.6, ls=':'); ax.plot(xx, xx / 3, color=MUTED, lw=0.6, ls=':')
axs[0].set_xlabel('variance ratio predicted by $(W_i/W_p)^2$'); axs[0].set_ylabel(r'measured ratio of $s^2\tau$')
axs[0].set_title('(a) noise: new over old', fontsize=8.5)
axs[1].set_xlabel('FOM ratio predicted by bank weight and cost'); axs[1].set_ylabel('measured FOM ratio')
axs[1].set_title('(b) figure of merit: new over old', fontsize=8.5)
# annotate a few
ann = {'II9': 'EV tally', 'VI5': 'importance (water)', 'VI1': 'completion (water)', 'I3': 'backward, full range',
       'III1': 'traced hybrid', 'V2': '300k flights', 'II13': 'alternation', 'VI8': 'defensive (fast)', 'V7': 'groups of 32'}
for e in L:
    if e['id'] in ann:
        d = derived(e)
        axs[1].annotate(ann[e['id']], (d['pred'], d['meas']), fontsize=6.3, color=INK,
                        xytext=(4, -2 if e['id'] not in ('I3', 'III1', 'V7') else 4), textcoords='offset points')
handles = []
seen = set()
for e in L:
    if e['cls'] in seen: continue
    seen.add(e['cls']); lab, col, mk = CLS[e['cls']]
    handles.append(plt.Line2D([], [], color=col, marker=mk, ls='', ms=5, label=lab))
handles.append(plt.Line2D([], [], color=MUTED, marker='o', mfc='none', ls='', ms=5, label='open: eigenvalue levers'))
fig.legend(handles=handles, loc='lower center', ncol=4, fontsize=6.6, bbox_to_anchor=(0.5, -0.01))
fig.tight_layout(rect=(0, 0.13, 1, 1)); fig.savefig(OUT + '/pred_vs_meas.pdf'); plt.close(fig)

# ---------- Figure 2: realization factor by class ----------
order = ['weight', 'clustering', 'sampling', 'tally', 'allocation', 'field', 'cost', 'structure', 'exactness', 'correlation', 'estimator']
fig, ax = plt.subplots(figsize=(6.4, 3.4))
ylabels = []
for j, c in enumerate(order):
    pts = [(derived(e)['R'], e) for e in L if e['cls'] == c]
    if not pts: continue
    lab, col, mk = CLS[c]
    y = len(ylabels)
    ylabels.append(f'{lab} ({len(pts)})')
    for k, (r, e) in enumerate(pts):
        ax.scatter(r, y + (k - (len(pts) - 1) / 2) * min(0.06, 0.6 / max(len(pts), 1)), s=20, color=col, marker=mk, edgecolor='white', lw=0.4, zorder=3)
    med = float(np.exp(np.median(np.log([p[0] for p in pts]))))
    ax.plot([med, med], [y - 0.32, y + 0.32], color=INK, lw=1.2)
ax.set_xscale('log'); ax.axvline(1, color=MUTED, lw=0.8)
ax.set_yticks(range(len(ylabels))); ax.set_yticklabels(ylabels, fontsize=7.2)
ax.set_xlabel(r'realization factor $R$ = measured FOM ratio / bank-weight prediction')
ax.text(1.15, -0.75, r'better than the weight predicts $\rightarrow$', fontsize=6.6, color=MUTED, va='center')
ax.text(0.87, -0.75, r'$\leftarrow$ worse', fontsize=6.6, color=MUTED, ha='right', va='center')
ax.set_ylim(len(ylabels) - 0.5, -1.2)
fig.tight_layout(); fig.savefig(OUT + '/realization.pdf'); plt.close(fig)

# ---------- Figure 3: cumulative decomposition along the graphite 1.26 cm chain ----------
lab = [c[1] for c in CHAIN_G126]
W = np.array([c[2] for c in CHAIN_G126]); t = np.array([c[3] for c in CHAIN_G126]); F = np.array([c[4] for c in CHAIN_G126])
fw = (W[0] / W) ** 2; ft = t[0] / t; fm = F / F[0]; fr = fm / (fw * ft)
fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.0), gridspec_kw={'width_ratios': [1.6, 1]})
x = np.arange(len(lab))
axs[0].semilogy(x, fm, 'o-', color=INK, ms=3.5, label='measured pin FOM (relative)')
axs[0].semilogy(x, fr, 's-', color=C[4], ms=3.5, label='noise per unit weight, $R$')
axs[0].semilogy(x, fw, '^-', color=C[0], ms=3.5, label='bank weight, $(W_0/W)^2$')
axs[0].semilogy(x, ft, 'v-', color=MUTED, ms=3.5, label='cost, $t_0/t$')
axs[0].axhline(1, color=MUTED, lw=0.6)
axs[0].set_xticks(x); axs[0].set_xticklabels(lab, rotation=55, fontsize=6.3, ha='right')
axs[0].set_ylabel('cumulative factor since patch 0050'); axs[0].legend(fontsize=6.4, loc='upper left')
axs[0].set_title('(a) graphite 1.26 cm, pin rates', fontsize=8.5)
# k chain
kk = [(c[1], c[2], c[3], c[5]) for c in CHAIN_G126 if c[5] is not None]
lk = [k[0] for k in kk]; Wk = np.array([k[1] for k in kk]); tk = np.array([k[2] for k in kk]); Fk = np.array([k[3] for k in kk])
xk = np.arange(len(lk))
fwk = (Wk[0] / Wk) ** 2; ftk = tk[0] / tk; fmk = Fk / Fk[0]; frk = fmk / (fwk * ftk)
axs[1].semilogy(xk, fmk, 'o-', color=INK, ms=3.5); axs[1].semilogy(xk, frk, 's-', color=C[4], ms=3.5)
axs[1].semilogy(xk, fwk, '^-', color=C[0], ms=3.5); axs[1].semilogy(xk, ftk, 'v-', color=MUTED, ms=3.5)
axs[1].axhline(1, color=MUTED, lw=0.6)
axs[1].set_xticks(xk); axs[1].set_xticklabels(lk, rotation=55, fontsize=6.3, ha='right')
axs[1].set_title('(b) graphite 1.26 cm, eigenvalue', fontsize=8.5)
fig.tight_layout(); fig.savefig(OUT + '/chain_g126.pdf'); plt.close(fig)

# ---------- Figure 4: FOM and bank-weight ceiling per lattice ----------
fig, axs = plt.subplots(2, 2, figsize=(7.0, 4.6))
sets = [('graphite 1.26 cm', 'g126', [(c[1], c[2], c[3], c[4]) for c in CHAIN_G126]),
        ('graphite 3.0 cm', 'g30', CHAIN_G30), ('water 1.26 cm', 'water', CHAIN_WATER), ('fast lattice', 'fast', CHAIN_FAST)]
for ax, (nm, lat, ch), col in zip(axs.flat, sets, [C[0], C[1], C[2], C[3]]):
    if len(ch[0]) == 4:
        labs = [c[0] for c in ch]; Wc = np.array([c[1] for c in ch]); Fc = np.array([c[3] for c in ch])
    else:
        labs = [c[1] for c in ch]; Wc = np.array([c[2] for c in ch]); Fc = np.array([c[4] for c in ch])
    xx = np.arange(len(labs))
    ceil = Fc * (Wc / RNORM[lat]) ** 2
    ax.semilogy(xx, Fc, 'o-', color=col, ms=4, label='measured')
    ax.semilogy(xx, ceil, 's--', color=col, ms=3.5, lw=1.1, alpha=0.8, label=r'ceiling $\mathrm{FOM}\,(W/\Vert r\Vert)^2$')
    ax.axhline(1, color=MUTED, lw=0.8, ls='--'); ax.text(len(labs) - 1, 1.15, 'analog', fontsize=6.5, color=MUTED, ha='right')
    ax.set_xticks(xx); ax.set_xticklabels(labs, rotation=40, fontsize=6.4, ha='right')
    ax.set_title(f'{nm}  ($\\Vert r\\Vert\\approx{RNORM[lat]}$)', fontsize=8.5); ax.set_ylabel('pin FOM / analog')
    ax.set_ylim(3e-4 if lat == 'g126' else 5e-3, 5e3)
axs[0, 0].legend(fontsize=6.6, loc='lower right')
fig.tight_layout(); fig.savefig(OUT + '/fom_ceiling.pdf'); plt.close(fig)

# ---------- Figure 5: where the weight is against where the variance is ----------
lat = ['graphite 1.26 cm', 'water 1.26 cm', 'graphite 3.0 cm']
Wtot = [3.9, 3.2, 3.7]
Wfresh = [0.467, 0.289, 0.371]
vfresh = [0.905, 1.024, 0.965]; vrest = [0.672, 0.291, 0.375]; corr = [-0.34, -0.21, -0.17]
fig, ax = plt.subplots(figsize=(5.6, 3.1))
x = np.arange(3); w = 0.2
ax.bar(x - 1.5 * w, np.array(Wfresh) / np.array(Wtot), w, color=C[0], label='fresh add-back states: share of $|W|$')
ax.bar(x - 0.5 * w, vfresh, w, color=C[1], label='fresh add-back states: share of variance')
ax.bar(x + 0.5 * w, 1 - np.array(Wfresh) / np.array(Wtot), w, color=C[0], alpha=0.45, label='aged bank and rays: share of $|W|$')
ax.bar(x + 1.5 * w, vrest, w, color=C[1], alpha=0.45, label='aged bank and rays: own variance share')
for i in range(3):
    ax.text(x[i] + 1.5 * w, vrest[i] + 0.03, f'$\\rho={corr[i]}$', fontsize=6.4, ha='center', color=INK)
ax.set_xticks(x); ax.set_xticklabels(lat); ax.set_ylabel('share'); ax.set_ylim(0, 1.25)
ax.legend(fontsize=6.4, ncol=2, loc='upper center', bbox_to_anchor=(0.5, 1.33))
fig.tight_layout(rect=(0,0,1,0.97)); fig.savefig(OUT + '/weight_vs_variance.pdf'); plt.close(fig)

# ---------- Figure 6: noise against weight in the scans of the exact iteration (graphite 1.26) ----------
pts = [  # W, bank-part pin noise per generation (%), label
    (4.04, 0.343, 'reference'), (4.22, 0.486, '$N_B$ 20k'), (4.22, 0.363, '$N_B$ 160k'),
    (4.33, 0.412, 'half injection'), (4.69, 0.619, 'quarter injection'), (5.12, 0.521, '8000$\\times$32'),
    (6.00, 0.496, '16000$\\times$16'), (4.51, 0.554, 'phase bit')]
fig, ax = plt.subplots(figsize=(4.6, 2.9))
for i, (Wx, s, lb) in enumerate(pts):
    ax.scatter(Wx, s, s=26, color=C[0] if i else INK, zorder=3)
    ax.annotate(lb, (Wx, s), fontsize=6.4, xytext=(4, 2), textcoords='offset points')
ww = np.linspace(3.8, 6.2, 10); ax.plot(ww, 0.343 * ww / 4.04, color=MUTED, lw=0.9, ls='--', label='noise $\\propto W$ from the reference')
ax.set_xlabel('bank absolute weight $W$'); ax.set_ylabel("pins' bank part per generation (%)")
ax.legend(fontsize=6.6, loc='lower right'); ax.set_ylim(0.3, 0.68)
fig.tight_layout(); fig.savefig(OUT + '/noise_budget_scan.pdf'); plt.close(fig)

# ---------- Figure 7: inflation and injection excess over the phases (graphite 1.26) ----------
st = ['0046', '0050', '0052', '0055', '0056', '0059', '0063', '0070', '0072', '0074', '0082']
W0 = [2.50, 2.50, 1.93, 1.92, 1.77, 1.77, 0.52, 0.50, 0.59, 0.59, 0.57]
Wb = [12.8, 12.8, 10.1, 9.7, 6.56, 10.29, 4.08, 3.32, 5.73, 3.81, 3.9]
r0 = RNORM['g126']
fig, ax = plt.subplots(figsize=(5.4, 2.8))
xx = np.arange(len(st))
ax.semilogy(xx, np.array(W0) / r0, 'o-', color=C[1], ms=4, label=r'injection excess $\varepsilon=W_0/\Vert r\Vert$')
ax.semilogy(xx, np.array(Wb) / np.array(W0), 's-', color=C[0], ms=4, label=r'inflation $\eta=W/W_0$')
ax.semilogy(xx, np.array(Wb) / r0, '^-', color=INK, ms=4, label=r'$W/\Vert r\Vert=\varepsilon\eta$')
ax.set_xticks(xx); ax.set_xticklabels(st, fontsize=7); ax.set_xlabel('patch')
ax.axhline(1, color=MUTED, lw=0.6); ax.legend(fontsize=6.8, loc='center right'); ax.set_ylabel('factor')
fig.tight_layout(); fig.savefig(OUT + '/excess_inflation.pdf'); plt.close(fig)

# ---------- Figure 8: efficiency identity factors ----------
fig, ax = plt.subplots(figsize=(4.8, 2.6))
names = ['baseline\n(0070)', 'cone + CV\n(0070)']
info = [51, 74]; cost = [28, 36]; fom = [1.67, 1.74]
x = np.arange(2); w = 0.25
ax.bar(x - w, info, w, color=C[2], label='$m_A/\\mu_R$: information per state')
ax.bar(x, cost, w, color=C[1], label='$c_R/c_A$: cost per state')
ax.bar(x + w, fom, w, color=INK, label='FOM')
for i in range(2):
    for dx, v in [(-w, info[i]), (0, cost[i]), (w, fom[i])]:
        ax.text(x[i] + dx, v * 1.12, f'{v:g}', ha='center', fontsize=6.6)
ax.set_yscale('log'); ax.set_ylim(1, 200); ax.set_xticks(x); ax.set_xticklabels(names, fontsize=7.5)
ax.set_ylabel('in analog-history units'); ax.legend(fontsize=6.6, loc='upper left', bbox_to_anchor=(1.0, 1.0))
fig.tight_layout(); fig.savefig(OUT + '/identity.pdf'); plt.close(fig)
print('ok')
