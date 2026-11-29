"""Per-generation noise, autocorrelation and FOM against analog for stage8 runs
(water benchmark, RMC_MODERATOR=water, neutron cutoff 1e-5 eV).

FOM_rel = sigma_an^2 T_an / (sigma_RMC^2 T_RMC), with T_RMC = (n_act + n_inact) t_gen
and sigma_RMC = sd_gen sqrt(tau / n_act) for the pins (RMS over fuel regions of the
relative error) and for k_bal. Analog (timed alone): pins 0.0743% (3 replicas) and k 43 pcm in 344 s.
Usage: python ana6.py NAME [NAME ...] [--act 200 --inact 40]
"""
import json, sys, glob
import numpy as np

AN_PIN, T_PIN, AN_K, T_K = 0.315, 101.5, 61.0, 101.5   # water (cutoff 1e-5 eV) analog alone, 4 replicas


def tau_int(X):
    """Integrated autocorrelation time of the columns of X (initial positive
    sequence on the column-averaged autocorrelation)."""
    X = X - X.mean(0)
    n = X.shape[0]
    v = (X ** 2).mean(0)
    v = np.where(v > 0, v, 1.0)
    t = 1.0
    for l in range(1, n // 3):
        r = np.mean((X[:-l] * X[l:]).mean(0) / v)
        if r <= 0:
            break
        t += 2 * r
    return t


def batch_err(Y, nb):
    m = Y[: (len(Y) // nb) * nb].reshape(nb, -1, Y.shape[1]).mean(1)
    return m.std(0, ddof=1) / np.sqrt(nb)


def analyse(f, n_act, n_in):
    r = json.load(open(f))['replicas'][0]
    q = r['ray_qoi']
    na = q['n_active']
    rows = r['rows'][-na:]
    t = float(np.mean([x['time'] for x in rows]))
    kb = np.array([x['k_balance'] for x in rows])
    F = np.array(q['F_gen'])
    out = dict(name=f.split('/')[-1][:-5], n=na, t=t, W=float(np.mean([x['W_abs'] for x in rows])))
    B, D, L = np.array(q['B_gen']), np.array(q['D_gen']), np.array(q['L_gen'])
    sets = {'mg': L + D + B}
    if 'Lp_gen' in q:
        sets['band'] = np.array(q['Lp_gen']) + np.array(q['Db_gen']) + B
        out['paired_noise'] = 100 * q.get('paired_noise_rms', np.nan)
    for key, Y in sets.items():
        R = Y.mean(0)
        pos = R > 0
        Yr = Y[:, pos] / R[pos]
        sd = 100 * np.sqrt(np.mean(Yr.var(0, ddof=1)))
        ta = tau_int(Yr)
        nb = 10 if na >= 50 else max(3, na // 6)
        be = 100 * np.sqrt(np.mean(batch_err(Yr, nb) ** 2))
        sig = sd * np.sqrt(max(ta, 1.0) / n_act)
        T = (n_act + n_in) * t
        out[key] = dict(sd=sd, tau=ta, run_err=be, fom=AN_PIN ** 2 * T_PIN / (sig ** 2 * T),
                        fom_bm=AN_PIN ** 2 * T_PIN / ((be * np.sqrt(na / n_act)) ** 2 * T))
    sdk = 1e5 * kb.std(ddof=1)
    tk = tau_int(kb[:, None])
    sigk = sdk * np.sqrt(max(tk, 1.0) / n_act)
    out['k'] = dict(sd=sdk, tau=tk, fom=AN_K ** 2 * T_K / (sigk ** 2 * (n_act + n_in) * t),
                    k=r['const_balance']['k_final'])
    return out


if __name__ == '__main__':
    args = sys.argv[1:]
    n_act, n_in = 200, 40
    if '--act' in args:
        i = args.index('--act'); n_act = int(args[i + 1]); del args[i:i + 2]
    if '--inact' in args:
        i = args.index('--inact'); n_in = int(args[i + 1]); del args[i:i + 2]
    files = []
    for a in args:
        files += sorted(glob.glob('tq/%s.json' % a))
    for f in files:
        o = analyse(f, n_act, n_in)
        s = '%-18s n %3d t %5.1f W %.2f |' % (o['name'], o['n'], o['t'], o['W'])
        for key in ('mg', 'band'):
            if key in o:
                d = o[key]
                s += ' %s sd %.3f tau %.1f err %.4f FOM %.2f (bm %.2f) |' % (key, d['sd'], d['tau'], d['run_err'],
                                                                           d['fom'], d['fom_bm'])
        if 'paired_noise' in o:
            s += ' Lb err %.4f |' % o['paired_noise']
        s += ' k sd %.0f tau %.1f FOM %.2f k %.5f' % (o['k']['sd'], o['k']['tau'], o['k']['fom'], o['k']['k'])
        print(s)
