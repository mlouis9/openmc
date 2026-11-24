from common import *
import os
F = field(); rm = F['region_mat']; fuel = int(F['fuel'])
import sys
sys.path.insert(0, '/home/claude/ommc/build/lib.linux-x86_64-cpython-312') if False else None
uE = np.geomspace(1e-5, 2e7, 141); uc = np.sqrt(uE[1:] * uE[:-1])
def infuel(r):
    return np.hypot(r[:, 0], r[:, 1]) < R_FUEL
def load(name):
    out = []
    for rep in range(4):
        p = f'{RD}/inj_{name}_{rep}.npz'
        if os.path.exists(p):
            out.append(dict(np.load(p)))
    return out

# ---- forward: the four terms by energy, fuel and graphite --------------------------------
fw = load('forward')
def fwd_terms(d):
    """(name, r, E, w) of the forward injection's terms, tag s and f."""
    T = []
    pt = d['pts_tag'] == 0
    T.append(('T1 (CE - band, rays)', d['pts_r'][pt], d['pts_E'][pt], d['pts_w1'][pt]))
    T.append(('T2 (band - control, rays)', d['pts_r'][pt], d['pts_E'][pt], d['pts_w2'][pt]))
    for code, nm in ((2, 'T3 (data term, placed)'), (3, 'T4 (booked, placed)')):
        s = d['s_org'] == code
        T.append((nm, d['s_r'][s], d['s_E'][s], d['s_w'][s]))
    s = d['f_org'] == 6
    T.append(('fission rays (T1+T2, tag f)', d['f_r'][s], d['f_E'][s], d['f_w'][s]))
    s = (d['f_org'] == 7) | (d['f_org'] == 8)
    T.append(('fission T3+T4', d['f_r'][s], d['f_E'][s], d['f_w'][s]))
    return T
fig, axs = plt.subplots(2, 2, figsize=(7.2, 4.6), sharex=True)
for col, (mname, msk) in enumerate((('fuel', True), ('graphite', False))):
    acc = {}
    for d in fw:
        for nm, r, E, w in fwd_terms(d):
            s = infuel(r) == msk
            a = acc.setdefault(nm, [np.zeros(len(uc)), np.zeros(len(uc))])
            a[0] += np.repeat(lethargy_hist(E[s], w[s], uE[::4]), 4)[:len(uc)] / len(fw)
            a[1] += lethargy_hist(E[s], np.abs(w[s]), uE) / len(fw)
    for j, (nm, (net, ab)) in enumerate(acc.items()):
        axs[0, col].plot(uc, ab, color=SER[j], lw=0.9, label=nm)
        axs[1, col].plot(uc, net, color=SER[j], lw=0.9)
    axs[0, col].set_yscale('log'); axs[0, col].set_ylim(1e-4, 3)
    axs[1, col].set_yscale('symlog', linthresh=1e-3); axs[1, col].set_xscale('log')
    axs[0, col].set_title(f'forward injection in {mname}: |w| per lethargy')
    axs[1, col].set_title(f'net (signed) w per lethargy, {mname}')
    axs[1, col].set_xlabel('outgoing E (eV)')
axs[0, 0].legend(fontsize=6, loc='upper left')
save(fig, 'inj_forward_energy')

# ---- forward terms in space ---------------------------------------------------------------
fig, axs = plt.subplots(2, 4, figsize=(7.4, 3.9))
T_all = [fwd_terms(d) for d in fw]
for j in range(4):
    if j == 3:
        nm = 'T1+T2 as drawn'
        r = np.concatenate([d['pts_r'][d['pts_tag'] == 0] for d in fw]); w = np.concatenate([d['pts_w'][d['pts_tag'] == 0] for d in fw]) / len(fw)
    else:
        nm = T_all[0][j][0]
        r = np.concatenate([T[j][1] for T in T_all]); w = np.concatenate([T[j][3] for T in T_all]) / len(fw)
    im, vm = map2d(axs[0, j], r, np.abs(w), bins=40, signed=False)
    axs[0, j].set_title(nm.split(' (')[0] + f': |W| {np.abs(w).sum():.2f}')
    plt.colorbar(im, ax=axs[0, j], fraction=0.046, pad=0.03).ax.tick_params(labelsize=5)
    im, vm = map2d(axs[1, j], r, w, bins=40)
    axs[1, j].set_title(f'net {w.sum():+.3f}')
    plt.colorbar(im, ax=axs[1, j], fraction=0.046, pad=0.03).ax.tick_params(labelsize=5)
    for ax in axs[:, j]:
        ax.set_xticks([]); ax.set_yticks([])
axs[0, 0].set_ylabel('|w| per area'); axs[1, 0].set_ylabel('signed w per area')
save(fig, 'inj_forward_space')

# ---- all methods: |w| spectra by method, fuel/graphite ------------------------------------
methods = [('forward', 'forward'), ('backward', 'backward (full range)'), ('backward_carve', 'backward (carve-out)'),
           ('hybrid_d8_M64', 'hybrid d=8, M=64'), ('hybrid_d8_M64_carve', 'hybrid d=8, M=64, carve-out')]
methods = [m for m in methods if load(m[0])]
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=True)
for j, (key, lab) in enumerate(methods):
    D = load(key)
    for col, msk in enumerate((True, False)):
        h = np.zeros(len(uc))
        for d in D:
            s = infuel(d['s_r']) == msk
            h += lethargy_hist(d['s_E'][s], np.abs(d['s_w'][s]), uE) / len(D)
        Wt = np.mean([np.abs(d['s_w']).sum() for d in D])
        axs[col].plot(uc, h, color=SER[j], lw=0.9, label=f'{lab} ($W_0^s$={Wt:.2f})')
for col, nm in enumerate(('fuel', 'graphite')):
    axs[col].set_xscale('log'); axs[col].set_yscale('log'); axs[col].set_ylim(1e-4, 3)
    axs[col].set_title(f'scattering injection |w| per lethargy, {nm}'); axs[col].set_xlabel('outgoing E (eV)')
axs[0].legend(fontsize=6)
save(fig, 'inj_methods_energy')

# ---- weight distributions: CCDF of |w| / mean ----------------------------------------------
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6))
stats = {}
for j, (key, lab) in enumerate(methods):
    D = load(key)
    w = np.concatenate([np.abs(d['s_w']) for d in D]); w = w[w > 0]
    x = np.sort(w / w.mean())[::-1]
    axs[0].loglog(x, np.arange(1, x.size + 1) / x.size, color=SER[j], label=lab)
    w2 = np.sort(w ** 2)[::-1]
    axs[1].semilogx(np.arange(1, w2.size + 1) / w2.size, np.cumsum(w2) / w2.sum(), color=SER[j], label=lab)
    stats[key] = dict(n=int(w.size / len(D)), W=float(w.sum() / len(D)), ess=float(w.sum() ** 2 / (w ** 2).sum() / w.size),
                      top1=float(w2[:max(1, w2.size // 100)].sum() / w2.sum()), sumw2=float((w ** 2).sum() / len(D)))
axs[0].set_xlabel('|w| / mean |w|'); axs[0].set_ylabel('fraction of particles above'); axs[0].legend(fontsize=6); axs[0].set_xlim(1e-3, 1e4)
axs[0].set_title('tail of the injected weights (tag s)')
axs[1].set_xlabel('fraction of particles (heaviest first)'); axs[1].set_ylabel(r'cumulative share of $\sum w^2$')
axs[1].set_title(r'concentration of $\sum w^2$')
save(fig, 'inj_weight_tails')
json.dump(stats, open(f'{OUT}/inj_stats.json', 'w'), indent=1)

# ---- sum w^2 by material and energy decade -------------------------------------------------
dec = np.arange(-1, 8)
rowsl, Mall = [], []
for key, lab in methods:
    D = load(key)
    M = np.zeros((2, len(dec) - 1))
    for d in D:
        dd = np.clip(np.floor(np.log10(np.maximum(d['s_E'], 1e-5))), -1, 6).astype(int) + 1
        m = (~infuel(d['s_r'])).astype(int)
        np.add.at(M, (m, dd), d['s_w'] ** 2)
    M /= M.sum()
    Mall += [M[0], M[1]]; rowsl += [f'{lab}, fuel', f'{lab}, graphite']
Mall = np.array(Mall)
fig, ax = plt.subplots(1, 1, figsize=(5.6, 3.4))
ax.imshow(Mall, cmap=SEQ, aspect='auto', vmin=0, vmax=0.6)
for (i, k), v in np.ndenumerate(Mall):
    if v >= 0.01:
        ax.text(k, i, f'{v:.2f}', ha='center', va='center', fontsize=6, color='white' if v > 0.35 else C['ink'])
ax.set_yticks(range(len(rowsl))); ax.set_yticklabels(rowsl, fontsize=6.5)
ax.set_xticks(range(len(dec) - 1)); ax.set_xticklabels(['<1'] + [f'$10^{{{x}}}$' for x in dec[1:-1]], fontsize=6.5)
ax.set_xlabel('outgoing energy decade (eV)'); ax.grid(False)
for i in range(2, len(rowsl), 2):
    ax.axhline(i - 0.5, color='white', lw=2)
ax.set_title(r'share of the injection $\sum w^2$ (tag s) by material and outgoing energy')
save(fig, 'inj_w2_table')
print(json.dumps(stats, indent=1))
