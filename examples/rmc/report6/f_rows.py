from common import *
import os
REF = 0.71134
def rows(run):
    return json.load(open(f'{R7}/{run}.json'))['replicas'][0]['rows']
avail = [r for r in ('fwd_i', 'fwd_sys', 'hyb_i', 'bwc_i', 'bw_i', 'fwd_80k', 'fwd_split', 'fwd_combo', 'fwd_nox2', 'fwd_long')
         if os.path.exists(f'{R7}/{r}.json')]
LAB = dict(fwd_i='forward', fwd_sys='forward, systematic flights', hyb_i='hybrid (carve)', bwc_i='backward (carve)',
           bw_i='backward (full range)', fwd_80k='forward, $N_B$=80000', fwd_split='forward, split',
           fwd_combo='forward, split + residual sites', fwd_nox2='forward, no two-collision cancellation',
           fwd_long='forward (long)')

# ---- k series ---------------------------------------------------------------------------
fig, axs = plt.subplots(3, 1, figsize=(7.0, 5.4), sharex=True)
for j, run in enumerate([r for r in ('fwd_i', 'hyb_i', 'bwc_i', 'bw_i') if r in avail]):
    R = rows(run); n = np.arange(len(R))
    kb = np.array([x['k_balance'] for x in R]); kn = np.array([x['k'] for x in R][1:] + [np.nan])
    axs[0].plot(n, 1e5 * (kb - REF), color=SER[j], lw=0.7, label=LAB[run])
    axs[1].plot(n, 1e5 * (kn - REF), color=SER[j], lw=1.0, label=LAB[run])
    if run == 'fwd_i':
        for key, c_, nm in (('a_s', C['blue'], '$a_s$'), ('a_f', C['orange'], '$a_f$'), ('b_s', C['aqua'], '$b_s$'), ('b_f', C['violet'], '$b_f$')):
            axs[2].plot(n, [x[key] - 1 for x in R], color=c_, lw=0.9, label=nm)
for ax in axs[:2]:
    ax.axhline(0, color=C['ink2'], lw=0.6); ax.axvline(39, color=C['ink2'], lw=0.6, ls='--')
axs[0].set_ylabel(r'$k^{\rm bal}_n - k_{\rm ref}$ (pcm)'); axs[1].set_ylabel(r'$k_{n+1} - k_{\rm ref}$ (pcm)')
axs[2].set_ylabel('amplitude $-$ 1')
axs[0].set_title('per-generation balance estimate $f_n/L_n$')
axs[1].set_title('iteration eigenvalue: cumulative $\\sum f/\\sum L$ (restarted at generation 39)')
axs[2].set_title('amplitudes of the forward run'); axs[2].legend(ncol=4, fontsize=6.5)
axs[1].set_ylim(-600, 600); axs[2].set_xlabel('generation'); axs[0].legend(ncol=4, loc='lower right', fontsize=6)
save(fig, 'k_series')

# ---- bank weight, cancellation ---------------------------------------------------------------
fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.4)); fig.subplots_adjust(wspace=0.35)
for j, run in enumerate([r for r in ('fwd_i', 'hyb_i', 'bwc_i') if r in avail]):
    R = rows(run); n = np.arange(len(R))
    W = np.array([x['W_abs'] for x in R])
    e2 = [x['cancel'].get('exact2', {}) for x in R]
    Wb = np.array([e.get('W_cand_before', np.nan) for e in e2]); Wa = np.array([e.get('W_cand_after', np.nan) for e in e2])
    Wch = np.array([e.get('W_children', np.nan) for e in e2])
    lr = [x['cancel'].get('long_ray', {}) for x in R]
    W0 = np.array([l.get('s_rays_abs', 0) + l.get('s_T3_abs', 0) + l.get('s_T4_abs', 0) + l.get('f_rays_abs', 0)
                   + l.get('f_T3_abs', 0) + l.get('f_T4_abs', 0) + l.get('s_bw_abs', 0) + l.get('s_hyb_abs', 0) for l in lr])
    axs[0].plot(n, W, color=SER[j], label=LAB[run]); axs[0].plot(n, W0, color=SER[j], ls=':', lw=1)
    axs[1].plot(n, 1 - Wa / Wb, color=SER[j], lw=0.8)
    axs[2].plot(n, Wb / Wch, color=SER[j], lw=0.8)
axs[0].set_title('bank $W$ (solid), injection $W_0$ (dots)'); axs[0].set_xlabel('generation'); axs[0].legend(fontsize=6)
axs[1].set_title('removed share of candidate |w|'); axs[1].set_xlabel('generation')
axs[2].set_title('candidate share of children |w|'); axs[2].set_xlabel('generation')
save(fig, 'weights_evolution')

# ---- running constants -----------------------------------------------------------------------
cst = json.load(open(f'{R7}/fwd_i/const_rep0.json'))
fig, axs = plt.subplots(1, 4, figsize=(7.6, 2.2)); fig.subplots_adjust(wspace=0.45)
for kind, tag, ax in (('X', 0, axs[0]), ('X', 1, axs[1]), ('L', 0, axs[2]), ('L', 1, axs[3])):
    c = [x for x in cst if x['kind'] == kind]
    last = np.array([x['last'][tag] for x in c]); run = np.array([x['run'][tag] for x in c])
    n = np.arange(1, len(c) + 1)
    ax.scatter(n, last, s=2, color=C['gray'], lw=0, label='generation estimate')
    ax.plot(n, run, color=C['blue'], lw=1.2, label='running mean')
    sd = last.std(ddof=1)
    ax.fill_between(n, run[-1] - sd / np.sqrt(n), run[-1] + sd / np.sqrt(n), color=C['blue'], alpha=0.12, lw=0)
    ax.set_title(f'${kind}_{{{"sf"[tag]}}}$')
    ax.text(0.97, 0.04, f'per gen. {100*sd/abs(run[-1]):.2f}%\nmean of {len(c)}: {100*sd/np.sqrt(len(c))/abs(run[-1]):.3f}%',
            transform=ax.transAxes, ha='right', va='bottom', fontsize=6.5, color=C['ink2'])
    ax.set_xlabel('generation')
axs[0].legend(fontsize=6)
save(fig, 'running_constants')
print('ok', avail)

# ---- MG-mode running sweeps (earlier runs, multigroup field with band-resolved lifts) --------
BR = '/home/claude/vwork/bandruns/r3'
fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.3)); fig.subplots_adjust(wspace=0.4)
for j, (f, lab) in enumerate((('mg_exact_0.json', 'forward, MG field'), ('mg_bwA_0.json', 'backward, MG field'))):
    d = json.load(open(f'{BR}/{f}')); R = d['replicas'][0]['rows']; n = np.arange(len(R))
    mu = [x['cancel']['long_ray']['mg_unit'] for x in R]
    axs[0].plot(n, 1e5 * (np.array([m['k_sweep'] for m in mu]) - d['k_mg']), color=SER[j], label=lab)
    X = np.array([x['cancel']['long_ray']['rays']['X'] for x in R]); L = np.array([x['cancel']['long_ray']['rays']['L'] for x in R])
    axs[1].plot(n, X, color=SER[j], lw=0.5, alpha=0.6); axs[1].plot(n, np.cumsum(X) / (n + 1), color=SER[j], lw=1.3)
    axs[2].plot(n, L, color=SER[j], lw=0.5, alpha=0.6); axs[2].plot(n, np.cumsum(L) / (n + 1), color=SER[j], lw=1.3)
axs[0].set_title('MG sweep eigenvalue minus $k_{\\rm MG}$ (pcm)'); axs[0].set_xlabel('generation'); axs[0].legend(fontsize=6)
axs[1].set_title('lane CE production $X$'); axs[1].set_xlabel('generation')
axs[2].set_title('lane CE net loss $L$'); axs[2].set_xlabel('generation')
save(fig, 'mg_running')
