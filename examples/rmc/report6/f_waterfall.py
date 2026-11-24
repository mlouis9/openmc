from common import *
steps = [('ceiling', 2200), ('injection excess\n$\\varepsilon_{\\rm inj}^2=50$', 43.6), ('inflation\n$\\eta^2=26$', 1.66),
         ('clustering\n$c=3.75$', 0.444), ('correlation\n$\\tau=3.2$', 0.139), ('constants\n$\\times1.39$', 0.100)]
fig, ax = plt.subplots(1, 1, figsize=(5.6, 2.8))
x = np.arange(len(steps)); v = [s[1] for s in steps]
for i in range(len(steps)):
    top = v[i - 1] if i else v[0]
    ax.bar(i, np.log10(top) - np.log10(v[i]) if i else np.log10(v[0]) + 1, bottom=np.log10(v[i]) if i else -1,
           color=C['blue'] if i == 0 else C['orange'], width=0.6)
    if i == 0:
        ax.text(i, np.log10(v[i]) + 0.06, f'{v[i]:.0f}', ha='center', va='bottom', fontsize=7)
    else:
        ax.text(i, np.log10(v[i]) - 0.12, f'{v[i]:.3g}', ha='center', va='top', fontsize=7)
ax.axhline(0, color=C['ink2'], lw=0.8, ls='--'); ax.text(len(steps) - 0.6, 0.05, 'analog', fontsize=7, color=C['ink2'])
ax.set_xticks(x); ax.set_xticklabels([s[0] for s in steps], fontsize=6.5)
ax.set_ylabel('log$_{10}$ FOM / analog'); ax.set_ylim(-1.2, 3.8)
ax.set_title('forward estimator: from the ceiling to the observed FOM')
save(fig, 'waterfall')
