from common import *
import os
AGE = [0, 1, 2, 5, 10, 20, 40, 80, 32767]
AGEL = ['0', '1', '2-4', '5-9', '10-19', '20-39', '40-79', '80+']
LAB = dict(fwd_i='forward', fwd_sys='forward, systematic\nflights', hyb_i='hybrid, carve-out', bwc_i='backward, carve-out',
           bw_i='backward, full range', fwd_80k='forward, $N_B$=80k', fwd_split='forward, split',
           fwd_combo='forward, split\n+ res. sites', fwd_nox2='forward, no two-collision', fwd_long='forward, long run',
           bwc_sys='backward carve-out, systematic', fwd_r2000='forward, 2000 rays')
runs = [r for r in LAB if os.path.exists(f'{R7}/{r}.json')]
def act(run, lo=40, hi=None):
    R = json.load(open(f'{R7}/{run}.json'))['replicas'][0]['rows']
    return R[lo:hi]
res = {}
for run in runs:
    R = act(run); fd = [r['cancel']['fd'] for r in R]
    D = np.array([x['D'] for x in fd]); L = np.array([r['loss'] for r in R]); kb = np.array([r['k_balance'] for r in R])
    Vi = np.array([x['V_ind'] for x in fd]); Vc = np.array([x['V_clu'] for x in fd]); Vp = np.array([x['V_par'] for x in fd])
    Sa = np.array([x['Sa'] for x in fd]); Qa = np.array([x['Qa'] for x in fd])
    lag = np.corrcoef(kb[:-1], kb[1:])[0, 1]
    T = np.mean([r['time'] for r in R]); W = np.mean([r['W_abs'] for r in R])
    res[run] = dict(sd_k=1e5 * kb.std(ddof=1), sd_D=1e5 * D.std(ddof=1) / L.mean(), ind=1e5 * np.sqrt(Vi.mean()) / L.mean(),
                    par=1e5 * np.sqrt(Vp.mean()) / L.mean(), clu=1e5 * np.sqrt(Vc.mean()) / L.mean(), lag=lag, W=W, T=T,
                    n_states=np.mean([x['n_states'] / x['n'] for x in fd]), kmean=kb.mean(),
                    age_share=[float(np.cov(Sa[:, i], D)[0, 1] / D.var(ddof=1)) for i in range(8)],
                    age_excess=[float(Sa[:, i].var(ddof=1) / max(Qa[:, i].mean(), 1e-300)) for i in range(8)],
                    age_W=None, x2=np.mean([x['x2_mean'] for x in fd]), n=len(R))
json.dump(res, open(f'{OUT}/noise_stats.json', 'w'), indent=1, default=float)

# ---- characteristic vs observed noise ----------------------------------------------------
fig, ax = plt.subplots(1, 1, figsize=(7.4, 2.8))
xs = np.arange(len(runs)); bw = 0.2
for j, (key, nm) in enumerate((('ind', 'independent flights $\\sqrt{V_{\\rm ind}}$'), ('par', 'grouped by bank entry $\\sqrt{V_{\\rm par}}$'),
                               ('clu', 'grouped by identical state $\\sqrt{V_{\\rm clu}}$'), ('sd_D', 'observed sd of $D/L$'))):
    ax.bar(xs + (j - 1.5) * bw, [res[r][key] for r in runs], width=bw * 0.92, color=SER[j], label=nm)
ax.set_xticks(xs); ax.set_xticklabels([LAB[r].replace(', ', ',\n') for r in runs], fontsize=6)
ax.set_ylabel('per-generation pcm'); ax.legend(fontsize=6.5, ncol=4, loc='upper center', bbox_to_anchor=(0.5, -0.22)); ax.set_ylim(0, 720)
ax.set_title('per-generation noise of the balance eigenvalue against the bank\'s characteristic noise')
save(fig, 'noise_vs_characteristic')

# ---- by age ------------------------------------------------------------------------------
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.5)); fig.subplots_adjust(wspace=0.3)
for j, run in enumerate([r for r in runs if r in ('fwd_i', 'fwd_sys', 'hyb_i', 'bw_i', 'fwd_combo', 'fwd_r2000', 'bwc_i')]):
    axs[0].plot(range(7), res[run]['age_share'][:7], marker='o', ms=3, color=SER[j % 8], label=LAB[run])
    axs[1].plot(range(6), res[run]['age_excess'][:6], marker='o', ms=3, color=SER[j % 8])
for ax in axs:
    ax.set_xticks(range(7)); ax.set_xticklabels(AGEL[:7]); ax.set_xlabel('age of the flown particle')
axs[1].set_xticks(range(6)); axs[1].set_xticklabels(AGEL[:6])
axs[0].set_title('share of Var$(D)$ by age'); axs[0].legend(fontsize=6)
axs[1].set_title('Var(age part) / its independent-flight value'); axs[1].axhline(1, color=C['ink2'], lw=0.6)
save(fig, 'noise_by_age')
print(json.dumps({r: {k: (round(v, 3) if isinstance(v, float) else v) for k, v in res[r].items() if k not in ('age_share', 'age_excess')} for r in res}, indent=0, default=float))
