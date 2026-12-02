"""Exactness check of RMC runs against analog replicas: eigenvalue and
normalized pin nu-fission shapes (60 fuel regions).

Analog: replicas aref_*.json (and any extra reference files given with --ref);
mean and standard error from the replica spread.
RMC: stage8 runs; per run the eigenvalue and its error from kan.kerr (bank
autocorrelation plus constants), the pins from the per-generation normalized
shape with the integrated autocorrelation time; across runs the inverse-
variance mean and, for k, also the spread of the runs.
usage: python check.py --rmc A.json B.json ... --ref aref_*.json
"""
import argparse, json, sys
import numpy as np
from scipy import stats
sys.path.insert(0, '/home/claude/vwork/r9')
import kan
from noise import tau_int


def analog(files):
    K, S, T, TA = [], [], [], []
    for f in files:
        d = json.load(open(f))
        for r in d['replicas']:
            K.append(r['k'])
            s = np.array(r['nu_rates'])
            S.append(s / s.sum())
            T.append(r['time'])
            TA.append(r['time_active'])
    K, S = np.array(K), np.array(S)
    n = len(K)
    # pooled analog variance: counting statistics give var_r proportional to
    # S_r, so one constant fitted over the regions (n_reg (n - 1) degrees of
    # freedom) replaces the per-region estimates with n - 1 each
    Sm = S.mean(0)
    var_r = S.var(0, ddof=1)
    # fit log var_r = log c + p log S_r (each log sample variance with nu =
    # n - 1 is biased by psi(nu/2) - log(nu/2)), so that the per-region
    # variance comes from all regions' degrees of freedom
    from scipy.special import digamma
    nu = n - 1
    yv = np.log(var_r) - (digamma(nu / 2) - np.log(nu / 2))
    Xf = np.c_[np.ones(len(Sm)), np.log(Sm)]
    coef = np.linalg.lstsq(Xf, yv, rcond=None)[0]
    S_sd_pooled = np.sqrt(np.exp(Xf @ coef))
    c = coef
    return dict(n=n, k=K.mean(), k_se=K.std(ddof=1) / np.sqrt(n), k_sd=K.std(ddof=1),
                S=Sm, S_se=S_sd_pooled / np.sqrt(n), S_sd=S_sd_pooled, S_se_raw=S.std(0, ddof=1) / np.sqrt(n),
                pool_ratio=float(np.mean(var_r / S_sd_pooled ** 2)), pool_p=float(coef[1]),
                t=np.mean(T), t_active=np.mean(TA), t_all=T)


def rmc_run(f):
    r = json.load(open(f))['replicas'][0]
    q = r['ray_qoi']
    Y = np.array(q['L_gen']) + np.array(q['D_gen']) + np.array(q['B_gen'])
    # the run's shape: ratio of sums (as the code reports it), per-generation
    # shapes for the error with the integrated autocorrelation time
    S_run = Y.sum(0) / Y.sum()
    Sg = Y / Y.sum(1, keepdims=True)
    n = len(Y)
    tau = np.array([max(1.0, tau_int(Sg[:, j] / Sg[:, j].mean())) for j in range(Sg.shape[1])])
    se = Sg.std(0, ddof=1) * np.sqrt(tau.mean() / n)
    e = kan.kerr(f)
    rows = r['rows'][-n:]
    return dict(name=f.split('/')[-1][:-5], n=n, k=e['k'], k_se=e['sd_total_pcm'] * 1e-5,
                S=S_run, S_se=se, tau=tau.mean(), t_gen=np.mean([x['time'] for x in rows]),
                W=np.mean([x['W_abs'] for x in rows]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rmc', nargs='+', required=True)
    ap.add_argument('--ref', nargs='+', required=True)
    a = ap.parse_args()
    A = analog(a.ref)
    print('analog: %d replicas, k = %.5f +/- %.1f pcm (sd %.1f pcm), time %.1f s (active %.1f s); '
          'pin rel sd per replica %.4f%% (fitted, exponent %.2f, ratio %.2f), %.4f%% (raw)' %
          (A['n'], A['k'], 1e5 * A['k_se'], 1e5 * A['k_sd'], A['t'], A['t_active'],
           100 * np.sqrt(np.mean((A['S_sd'] / A['S']) ** 2)), A['pool_p'], A['pool_ratio'],
           100 * np.sqrt(np.mean((A['S_se_raw'] * np.sqrt(A['n']) / A['S']) ** 2))))
    R = [rmc_run(f) for f in a.rmc]
    for r in R:
        z = (r['S'] - A['S']) / np.sqrt(r['S_se'] ** 2 + A['S_se'] ** 2)
        dk = r['k'] - A['k']
        print('%-14s n %3d k %.5f +/- %4.1f pcm  dk %+6.1f +/- %4.1f pcm (z %+.2f)  pins: chi2/dof %.2f  '
              'mean z %+.2f  max|z| %.2f  W %.2f  t %.1f s' %
              (r['name'], r['n'], r['k'], 1e5 * r['k_se'], 1e5 * dk, 1e5 * np.hypot(r['k_se'], A['k_se']),
               dk / np.hypot(r['k_se'], A['k_se']), np.mean(z ** 2), z.mean(), np.abs(z).max(), r['W'], r['t_gen']))
    if len(R) > 1:
        wk = np.array([1 / r['k_se'] ** 2 for r in R])
        km = np.sum(wk * [r['k'] for r in R]) / wk.sum()
        kse = 1 / np.sqrt(wk.sum())
        ks = np.array([r['k'] for r in R])
        spread_se = ks.std(ddof=1) / np.sqrt(len(ks))
        chi_k = np.sum(wk * (ks - km) ** 2) / (len(ks) - 1)
        dk = km - A['k']
        se_c = np.hypot(max(kse, spread_se), A['k_se'])
        print('combined RMC k %.5f +/- %.1f pcm (run spread %.1f pcm, run-to-run chi2/dof %.2f)' %
              (km, 1e5 * kse, 1e5 * spread_se, chi_k))
        print('  dk = %+.1f +/- %.1f pcm (z %+.2f, two-sided p %.2f)' %
              (1e5 * dk, 1e5 * se_c, dk / se_c, 2 * stats.norm.sf(abs(dk / se_c))))
        wS = np.array([1 / r['S_se'] ** 2 for r in R])
        Sm = (wS * np.array([r['S'] for r in R])).sum(0) / wS.sum(0)
        Sse = 1 / np.sqrt(wS.sum(0))
        z = (Sm - A['S']) / np.sqrt(Sse ** 2 + A['S_se'] ** 2)
        dof = len(z) - 1
        chi2 = np.sum(z ** 2)
        print('  pins (%d regions): chi2 %.1f on %d dof (p %.2f), mean z %+.2f, rms z %.2f, max |z| %.2f, '
              'rms rel diff %.3f%%' % (len(z), chi2, dof, stats.chi2.sf(chi2, dof), z.mean(), np.sqrt(np.mean(z ** 2)),
                                       np.abs(z).max(), 100 * np.sqrt(np.mean(((Sm - A['S']) / A['S']) ** 2))))
        # consistency of the runs' own pin errors with their spread
        Sr = np.array([r['S'] for r in R])
        zr = (Sr - Sm) / np.array([r['S_se'] for r in R])
        print('  run-to-run pin chi2/dof %.2f (1 if the per-run pin errors are right)' %
              (np.sum(zr ** 2) / ((len(R) - 1) * len(z))))


if __name__ == '__main__':
    main()
