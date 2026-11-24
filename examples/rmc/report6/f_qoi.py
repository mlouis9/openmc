from common import *
import os
run = 'fwd_long'
d = json.load(open(f'{R7}/{run}.json')); rows = d['replicas'][0]['rows']
fuel_idx = np.array(d['fuel_regions'])
act = rows[40:]
N = len(act)
T = np.array([r['tally'] for r in act])                 # (X + bank) / f per region
f = np.array([r['f'] for r in act])
bank = None
p = f'{R7}/{run}/region_nu_fission_rep0.npy'
if os.path.exists(p):
    B = np.load(p)
    B = B[-N:] if len(B) >= N else None
    if B is not None:
        B = B.reshape(N, -1)[:, :T.shape[1]]
        bank = B / f[:, None]
T = T[:, fuel_idx]
if bank is not None:
    bank = bank[:, fuel_idx]; field_ = T - bank
kb = np.array([r['k_balance'] for r in act])
# normalized pin distribution per generation (shape QOI) and absolute
mean = T.mean(0)
def batch_sd(x, nb=13):
    m = x[: (len(x) // nb) * nb].reshape(nb, -1, *x.shape[1:]).mean(1)
    return m.std(0, ddof=1) / np.sqrt(nb)
sd_iid = T.std(0, ddof=1) / np.sqrt(N)
sd_b = batch_sd(T)
rel_b = sd_b / mean
res = dict(N=N, rel_sd_mean_rms=float(np.sqrt((rel_b ** 2).mean())), rel_sd_iid_rms=float(np.sqrt(((sd_iid / mean) ** 2).mean())),
           k_sd_mean_batch=float(batch_sd(kb)), k_sd_iid=float(kb.std(ddof=1) / np.sqrt(N)),
           rel_pergen_rms=float(np.sqrt(((T.std(0, ddof=1) / mean) ** 2).mean())))
if bank is not None:
    res['rel_pergen_field_rms'] = float(np.sqrt(((field_.std(0, ddof=1) / mean) ** 2).mean()))
    res['rel_pergen_bank_rms'] = float(np.sqrt(((bank.std(0, ddof=1) / mean) ** 2).mean()))
    res['rel_mean_field_rms'] = float(np.sqrt(((batch_sd(field_) / mean) ** 2).mean()))
    res['rel_mean_bank_rms'] = float(np.sqrt(((batch_sd(bank) / mean) ** 2).mean()))
    res['corr_field_bank'] = float(np.mean([np.corrcoef(field_[:, i], bank[:, i])[0, 1] for i in range(len(fuel_idx))]))
# autocorrelation of D and of a pin rate
def acf(x, L=15):
    x = x - x.mean(); v = (x * x).mean()
    return [float((x[:-j] * x[j:]).mean() / v) for j in range(1, L + 1)]
res['acf_k'] = acf(kb)
res['acf_pin'] = list(np.mean([acf(T[:, i]) for i in range(len(fuel_idx))], axis=0))
# analog reference
ref = json.load(open('/home/claude/vwork/bandruns/ref_e2e.json'))
nr = np.array([r['nu_rates'] for r in ref['replicas']])        # 3 x 60 normalized
ks = np.array([r['k'] for r in ref['replicas']])
rel_an = np.sqrt((nr.var(0, ddof=1) / nr.mean(0) ** 2).mean())
res['analog_rel_sd_replica_rms'] = float(rel_an)
res['analog_k_sd_replica'] = float(np.mean([r['k_sd'] for r in ref['replicas']]))
res['analog_time'] = float(np.mean([r['time'] for r in ref['replicas']]))
# shape QOI for RMC: normalized per generation
Tn = T / T.sum(1, keepdims=True)
res['rel_sd_mean_norm_rms'] = float(np.sqrt(((batch_sd(Tn) / Tn.mean(0)) ** 2).mean()))
# compare means with the analog
an_mean = nr.mean(0)
rm_mean = Tn.mean(0)
res['max_rel_diff_vs_analog'] = float(np.max(np.abs(rm_mean / an_mean - 1)))
res['chi2_per_dof'] = float(np.mean((rm_mean - an_mean) ** 2 / ((batch_sd(Tn)) ** 2 + nr.var(0, ddof=1) / 3)))
json.dump(res, open(f'{OUT}/qoi_stats.json', 'w'), indent=1)
print(json.dumps({k: v for k, v in res.items() if not k.startswith('acf')}, indent=1))
# figure: acf and per-pin relative sd
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.5)); fig.subplots_adjust(wspace=0.3)
axs[0].plot(range(1, 16), res['acf_k'], color=C['blue'], marker='o', ms=3, label='$k^{\\rm bal}_n$')
axs[0].plot(range(1, 16), res['acf_pin'], color=C['orange'], marker='o', ms=3, label='pin $\\nu$-fission (mean over pins)')
axs[0].axhline(0, color=C['ink2'], lw=0.6); axs[0].set_xlabel('lag (generations)'); axs[0].set_title('autocorrelation'); axs[0].legend(fontsize=6.5)
cx, cy, rr = region_geometry(field())
r_f = rr[fuel_idx]
axs[1].scatter(r_f, 100 * rel_b, s=8, color=C['blue'], label='residual MC, mean of %d generations' % N)
if bank is not None:
    axs[1].scatter(r_f, 100 * batch_sd(bank) / mean, s=8, color=C['aqua'], label='residual MC, bank part only')
axs[1].scatter(r_f, 100 * np.sqrt(nr.var(0, ddof=1)) / nr.mean(0), s=8, color=C['orange'], label='analog, one replica (398 s)')
axs[1].set_xlabel('distance of the fuel region from the axis (cm)'); axs[1].set_ylabel('relative sd (%)')
axs[1].set_title('pin-region $\\nu$-fission rate'); axs[1].legend(fontsize=6.5)
save(fig, 'qoi')
