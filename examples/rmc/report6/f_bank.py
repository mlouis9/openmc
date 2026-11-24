from common import *
import sys
ORG = ['unknown', 'ray, tag s', 'placed T3, tag s', 'placed T4, tag s', 'backward', 'hybrid add-back',
       'ray, tag f', 'placed T3, tag f', 'placed T4, tag f']
runs = {'forward': 'fwd_i', 'hybrid (d=8, M=64, carve)': 'hyb_i', 'backward (carve)': 'bwc_i'}
runs = {k: v for k, v in runs.items() if __import__('os').path.exists(f'{R7}/{v}/snap_gen098.npz')}
uE = np.geomspace(1e-5, 2e7, 121)

# ---- bank snapshot: spatial map of signed weight, by energy range -------------------------
for label, run in runs.items():
    S = np.load(f'{R7}/{run}/snap_gen098.npz')
    r, w, E, org, age = S['bank_r'], S['bank_w'], S['bank_E'], S['bank_org'], S['bank_age']
    ranges = [('E < 0.625 eV', 0, 0.625), ('0.625 eV-1 keV', 0.625, 1e3), ('1 keV-0.1 MeV', 1e3, 1e5), ('E > 0.1 MeV', 1e5, 3e7)]
    fig, axs = plt.subplots(1, 4, figsize=(7.4, 2.1))
    for ax, (nm, lo, hi) in zip(axs, ranges):
        s = (E >= lo) & (E < hi)
        im, vm = map2d(ax, r[s], w[s], bins=48)
        ax.set_title(f'{nm}\n|W| {np.abs(w[s]).sum():.2f}, net {w[s].sum():+.3f}')
        ax.set_xticks([]); ax.set_yticks([])
        cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03); cb.ax.tick_params(labelsize=6)
    fig.suptitle(f'{label}: signed bank weight per unit area, generation 99', y=1.12)
    save(fig, f'bank_map_{run}')

# ---- bank energy spectrum by lineage, and by age ------------------------------------------
fig, axs = plt.subplots(len(runs), 2, figsize=(7.2, 2.3 * len(runs)), squeeze=False)
for i, (label, run) in enumerate(runs.items()):
    S = np.load(f'{R7}/{run}/snap_gen098.npz')
    w, E, org, age = S['bank_w'], S['bank_E'], S['bank_org'], S['bank_age']
    ax = axs[i, 0]
    for j, o in enumerate(np.unique(org)):
        s = org == o
        ax.plot(np.sqrt(uE[1:] * uE[:-1]), lethargy_hist(E[s], np.abs(w[s]), uE), color=SER[j % 8],
                label=f'{ORG[o]} ({np.abs(w[s]).sum():.2f})', lw=1)
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_ylim(1e-3, None)
    ax.set_ylabel('|w| per unit lethargy'); ax.set_title(f'{label}: by lineage')
    ax.legend(fontsize=6)
    ax = axs[i, 1]
    ae = [0, 1, 3, 10, 30, 32767]
    for j in range(len(ae) - 1):
        s = (age >= ae[j]) & (age < ae[j + 1])
        lab = f'age {ae[j]}' if ae[j + 1] - ae[j] == 1 else f'age {ae[j]}-{ae[j+1]-1}' if ae[j+1] < 1000 else f'age {ae[j]}+'
        ax.plot(np.sqrt(uE[1:] * uE[:-1]), lethargy_hist(E[s], np.abs(w[s]), uE), color=SER[j], lw=1,
                label=f'{lab} ({np.abs(w[s]).sum():.2f})')
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_ylim(1e-3, None)
    ax.set_title(f'{label}: by age'); ax.legend(fontsize=6)
for ax in axs[-1]:
    ax.set_xlabel('E (eV)')
save(fig, 'bank_spectra')

# ---- weight of the bank by age (cumulative) -------------------------------------------------
fig, ax = plt.subplots(1, 1, figsize=(3.4, 2.5))
for j, (label, run) in enumerate(runs.items()):
    W = []
    for g in (45, 70, 98):
        S = np.load(f'{R7}/{run}/snap_gen{g:03d}.npz')
        a = S['bank_age']; w = np.abs(S['bank_w'])
        h = np.bincount(np.minimum(a, 80), weights=w, minlength=81)
        W.append(h / w.sum())
    W = np.mean(W, 0)
    ax.step(np.arange(81), W, where='post', color=SER[j], label=label)
ax.set_yscale('log'); ax.set_xlabel('age (flights since injection)'); ax.set_ylabel('share of bank |W|')
ax.legend(); ax.set_title('age distribution of the bank weight')
save(fig, 'bank_age')
print('ok')
