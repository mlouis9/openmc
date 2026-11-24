from common import *
F = field()
V = F['V']; rm = F['region_mat']; fuel = int(F['fuel'])
cx, cy, rr = region_geometry(F)
fine = F['fine']; ge = F['gedges']; off = F['off']
Em = np.sqrt(fine[:-1] * fine[1:]); dE = np.diff(fine)
gof = np.clip(np.searchsorted(ge, Em, side='right') - 1, 0, len(ge) - 2)
rows = F['rows']; hphi = F['hphi']; phi = F['phi_mg']

# ---- Fig: geometry / regions ------------------------------------------------------
fig, ax = plt.subplots(1, 1, figsize=(3.0, 3.0))
reg = F['regmap']
rng = np.random.default_rng(3); perm = rng.permutation(reg.max() + 1)
col = np.where(rm[np.maximum(reg, 0)] == fuel, 0.25 + 0.5 * (perm[reg] % 7) / 7, 0.0)
modc = np.where(rm[np.maximum(reg, 0)] != fuel, 0.15 + 0.35 * (perm[reg] % 5) / 5, 0)
img = np.ones(reg.shape + (3,))
fc = np.array([0.165, 0.47, 0.84]); mc = np.array([0.55, 0.545, 0.525])
isf = (rm[np.maximum(reg, 0)] == fuel)
shade = 0.55 + 0.45 * (perm[reg] % 6) / 6
img[isf] = 1 - (1 - fc) * shade[isf][:, None]
img[~isf] = 1 - (1 - mc) * (0.35 + 0.4 * (perm[reg] % 4) / 4)[~isf][:, None]
g = F['grid']
ax.imshow(img, origin='lower', extent=[g[0], g[-1], g[0], g[-1]], interpolation='nearest')
pin_outline(ax, lw=0.8)
ax.set_xlabel('x (cm)'); ax.set_ylabel('y (cm)')
nf = int((rm == fuel).sum()); nm = int((rm != fuel).sum())
ax.set_title(f'{nf} fuel and {nm} graphite flat-source regions')
save(fig, 'geometry')

# ---- Fig: fuel total cross section and the bands of one window ----------------------
m0g = {int(k.split('_g')[1].split('_')[0]): k for k in F.files if k.startswith('m0_g') and k.endswith('_grid')}
G5 = F['m0_g5_grid']; B5 = F['m0_g5_band']; M5 = F['m0_g5_mass']
xsE = F['xs_E']; st = F['xs_t_m0']
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.6))
ax = axs[0]
sel = (xsE > 4) & (xsE < 5530)
ax.loglog(xsE[sel], st[sel], color=C['ink2'], lw=0.5)
ax.set_xlabel('E (eV)'); ax.set_ylabel(r'fuel $\Sigma_t$ (cm$^{-1}$)')
ax.set_title('fuel $\\Sigma_t$, resonance group (4 eV-5.53 keV)')
# one window around the 6.67 eV resonance
Emid = np.sqrt(G5[:-1] * G5[1:])
wl = np.diff(np.log(G5)); sgl = np.interp(Emid, xsE, st)
nL5 = B5.max() + 1
lane_sig = np.bincount(B5, weights=wl * sgl, minlength=nL5) / np.maximum(np.bincount(B5, weights=wl, minlength=nL5), 1e-300)
lane_u = np.bincount(B5, weights=wl * np.log(Emid), minlength=nL5) / np.maximum(np.bincount(B5, weights=wl, minlength=nL5), 1e-300)
uu = np.log(Emid); win_of_int = np.minimum((128 * (uu - uu[0]) / (uu[-1] - uu[0])).astype(int), 127)
lane_win = np.zeros(nL5, int); lane_win[B5] = win_of_int
ax = axs[1]
lo, hi = 5.6, 7.6
s2 = (Emid > lo) & (Emid < hi)
lanes = np.unique(B5[s2])
for i, L in enumerate(lanes):
    m = s2 & (B5 == L)
    lev = np.log(lane_sig[L] / 0.3) / np.log(200 / 0.3)
    ax.scatter(Emid[m], np.interp(Emid[m], xsE, st), s=2, color=plt.cm.viridis(lev), lw=0)
wins = win_of_int
chg = np.flatnonzero(np.diff(wins) != 0)
for c_ in chg:
    if lo < G5[c_ + 1] < hi:
        ax.axvline(G5[c_ + 1], color=C['ink2'], lw=0.5, ls='--')
ax.set_yscale('log'); ax.set_xlim(lo, hi)
ax.set_xlabel('E (eV)'); ax.set_ylabel(r'fuel $\Sigma_t$ (cm$^{-1}$)')
ax.set_title('bands near 6.67 eV (dashed: window edges)')
save(fig, 'bands')

# ---- Fig: energy and spatial self-shielding of the low field -------------------------
fuel_r = np.flatnonzero(rm == fuel); mod_r = np.flatnonzero(rm != fuel)
pick = {'fuel centre': fuel_r[np.argmin(rr[fuel_r])], 'fuel rim': fuel_r[np.argmax(rr[fuel_r])],
        'graphite near pin': mod_r[np.argmin(rr[mod_r])], 'graphite corner': mod_r[np.argmax(rr[mod_r])]}
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.7))
for i, (name, r) in enumerate(pick.items()):
    f = phi[r, gof] * hphi[rows[r]] / V[r] * Em     # flux per unit lethargy per unit volume
    for ax in axs:
        ax.plot(Em, f, color=SER[i], lw=0.6 if ax is axs[1] else 0.8, label=name)
axs[0].set_xscale('log'); axs[0].set_yscale('log'); axs[0].set_xlim(1e-3, 2e7)
axs[0].set_xlabel('E (eV)'); axs[0].set_ylabel(r'$E\,\phi(E)$ per unit volume (arb.)')
axs[0].set_title('low-order flux per lethargy (group flux x lift)')
axs[0].legend(loc='lower center')
axs[1].set_xscale('log'); axs[1].set_yscale('log'); axs[1].set_xlim(4, 300)
axs[1].set_xlabel('E (eV)'); axs[1].set_title('4-300 eV: resonance dips (energy self-shielding)')
lo_, hi_ = np.percentile(np.concatenate([phi[r, gof] * hphi[rows[r]] / V[r] * Em for r in pick.values()])[(Em > 4) & (Em < 300).repeat(1)[:Em.size]] if False else [1, 1], [1, 99]) if False else (None, None)
save(fig, 'selfshield_energy')

# ---- Fig: spatial self-shielding of band fluxes ---------------------------------------
Phi = F['Phi']
def lane_at(E):
    j = np.searchsorted(G5, E) - 1
    return int(off[5] + B5[j])
lanes = {'6.67 eV peak band': lane_at(6.674), '6.0 eV (between resonances)': lane_at(6.0),
         '36.7 eV peak band': lane_at(36.68)}
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.5))
X, Y = np.meshgrid(F['grid'], F['grid'])
for ax, (name, L) in zip(axs, list(lanes.items())):
    if L is None:
        v = phi[:, 4] / V           # group 5 (0.625-4 eV), region flux density
    else:
        v = Phi[:, L] / V
    v = v / (v[V > 0] * V[V > 0]).sum() * V.sum()
    img = np.where(reg >= 0, v[np.maximum(reg, 0)], np.nan)
    im = ax.imshow(img, origin='lower', extent=[g[0], g[-1], g[0], g[-1]], cmap=SEQ, interpolation='nearest')
    pin_outline(ax); ax.set_title(name)
    ax.set_xticks([-0.6, 0, 0.6]); ax.set_yticks([-0.6, 0, 0.6])
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
save(fig, 'selfshield_space')

# radial profiles of the band fluxes in several levels of one window
fig, ax = plt.subplots(1, 1, figsize=(3.4, 2.6))
win = lane_win[lane_at(6.674) - off[5]]
inw = np.flatnonzero(lane_win == win)
inw = inw[np.argsort(lane_sig[inw])]
for L5 in inw[np.linspace(0, inw.size - 1, 4).astype(int)]:
    L = off[5] + L5
    v = Phi[:, L] / V; v = v / (v * V).sum() * V.sum()
    ax.scatter(rr, v, s=3, color=plt.cm.viridis(np.log(lane_sig[L5] / 0.3) / np.log(200 / 0.3)),
               label=f'band $\\Sigma_t$ = {lane_sig[L5]:.3g} /cm', lw=0)
ax.axvline(R_FUEL, color=C['ink2'], lw=0.6)
ax.set_xlabel('distance from pin axis (cm)'); ax.set_ylabel('band flux / volume mean')
ax.set_yscale('log'); ax.legend(loc='lower right', markerscale=3)
ax.set_title('bands of the 6.67 eV window')
save(fig, 'selfshield_radial')
print('done')
