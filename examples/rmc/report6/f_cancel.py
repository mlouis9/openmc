from common import *
G = np.load(f'{R7}/fwd_i/groups_gen070.npz')
fig = plt.figure(figsize=(7.4, 4.2))
gs = fig.add_gridspec(2, 5, width_ratios=[1, 1, 1, 0.12, 1.15], wspace=0.35, hspace=0.35)
def col(w):
    return np.where(w > 0, C['red'], C['blue'])
for j in range(3):
    rr, rE, rw = G[f'g{j}_rec_r'], G[f'g{j}_rec_E'], G[f'g{j}_rec_w']
    cr, cE, wb, wa = G[f'g{j}_cand_r'], G[f'g{j}_cand_E'], G[f'g{j}_cand_wb'], G[f'g{j}_cand_wa']
    s0 = 120 / max(np.abs(np.r_[rw, wb]).max(), 1e-30)
    ax = fig.add_subplot(gs[0, j])
    ax.scatter(rr[:, 0], rr[:, 1], s=s0 * np.abs(rw), marker='s', c=col(rw), alpha=0.6, lw=0)
    ax.scatter(cr[:, 0], cr[:, 1], s=s0 * np.abs(wb), facecolors='none', edgecolors=col(wb), lw=0.6)
    ax.scatter(cr[:, 0], cr[:, 1], s=s0 * np.abs(wa), c=col(wa), lw=0, alpha=0.9)
    pin_outline(ax); ax.set_xticks([-0.6, 0, 0.6]); ax.set_yticks([-0.6, 0, 0.6])
    ax.set_title(f'group {j+1}: removed {100*(1-np.abs(wa).sum()/np.abs(wb).sum()):.0f}%', fontsize=7.5)
    ax = fig.add_subplot(gs[1, j])
    ax.scatter(rr[:, 0], np.log10(rE), s=s0 * np.abs(rw), marker='s', c=col(rw), alpha=0.6, lw=0)
    ax.scatter(cr[:, 0], np.log10(cE), s=s0 * np.abs(wb), facecolors='none', edgecolors=col(wb), lw=0.6)
    ax.scatter(cr[:, 0], np.log10(cE), s=s0 * np.abs(wa), c=col(wa), lw=0, alpha=0.9)
    ax.set_xlabel('x (cm)', fontsize=7)
    if j == 0: ax.set_ylabel('log$_{10}$ E (eV)', fontsize=7)
ax = fig.add_subplot(gs[:, 4])
rf = 1 - G['Wa'] / np.maximum(G['Wb'], 1e-300)
ax.scatter(G['minority'], rf, s=3, color=C['blue'], alpha=0.5, lw=0)
ax.set_xlabel('minority-sign share of group |w|'); ax.set_ylabel('removed share of candidate |w|')
ax.set_title(f'all {len(rf)} groups (gen. 70)', fontsize=7.5)
save(fig, 'cancel_groups')
print('ok', rf.mean(), np.corrcoef(G['minority'], rf)[0, 1])
