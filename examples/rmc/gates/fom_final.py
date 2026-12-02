"""Figure of merit of the RMC iteration against analog with solo, interleaved
timings (times.txt from timed.sh).

Analog: per-replica pin noise (RMS over the 60 fuel regions of the relative
standard deviation of the normalized nu-fission shape across replicas) and k
standard deviation, from all graphite replicas; time per replica from the solo
timed replicas (wall, including OpenMC initialization; 20 inactive + 100
active batches of 20 000).
RMC: per run the per-generation shape noise s and the integrated
autocorrelation time tau, the active time per generation, and the solo wall
time of the whole run (setup, 10 inactive, n active); k error from kan.kerr.

FOM variants (all sigma^2 T ratios, analog over RMC):
  run      : each run against one analog replica, both as run (whole wall times)
  asymp    : steady state in analog proportions (100 active + 20 inactive
             generations at the active time per generation, no setup)
  seeds    : as run, with the RMC pin noise from the spread of the run means
             across seeds instead of the per-run tau estimate
"""
import glob, json, re, sys
import numpy as np
sys.path.insert(0, '/home/claude/vwork/r9')
import kan
from noise import tau_int

EX = '/home/claude/vwork/exact'
REFS = sorted(glob.glob(EX + '/aref_6*.json')) + sorted(glob.glob(EX + '/tref_6*.json')) + \
    ['/home/claude/vwork/r8/tq/ref_alone.json', '/home/claude/vwork/bandruns/ref_e2e.json']


def times():
    t = {}
    for l in open(EX + '/times.txt'):
        m = re.match(r'TIME (\w+) (\S+) wall ([\d.]+) user ([\d.]+) sys ([\d.]+)', l)
        if m:
            t[(m.group(1), m.group(2))] = dict(wall=float(m.group(3)), cpu=float(m.group(4)) + float(m.group(5)))
    return t


def analog():
    S, K = [], []
    for f in REFS:
        for r in json.load(open(f))['replicas']:
            s = np.array(r['nu_rates'])
            S.append(s / s.sum())
            K.append(r['k'])
    S, K = np.array(S), np.array(K)
    rel = S.std(0, ddof=1) / S.mean(0)
    return dict(n=len(K), pin=float(np.sqrt(np.mean(rel ** 2))), k=float(K.std(ddof=1)), S=S.mean(0))


def rmc(f):
    r = json.load(open(f))['replicas'][0]
    q = r['ray_qoi']
    Y = np.array(q['L_gen']) + np.array(q['D_gen']) + np.array(q['B_gen'])
    Sg = Y / Y.sum(1, keepdims=True)
    Sn = Sg / Sg.mean(0)
    s = float(np.sqrt(np.mean(Sn.var(0, ddof=1))))
    tau = float(np.mean([max(1.0, tau_int(Sn[:, j])) for j in range(Sn.shape[1])]))
    n = len(Y)
    rows = r['rows'][-n:]
    e = kan.kerr(f)
    return dict(n=n, s=s, tau=tau, t_gen=float(np.mean([x['time'] for x in rows])),
                t_all=float(np.sum([x['time'] for x in r['rows']])), S=Y.sum(0) / Y.sum(),
                k_err=e['sd_total_pcm'] * 1e-5, n_gen_all=len(r['rows']))


def main():
    T = times()
    A = analog()
    an_t = [v for (kind, key), v in T.items() if kind == 'analog']
    ta_w = float(np.mean([v['wall'] for v in an_t]))
    ta_c = float(np.mean([v['cpu'] for v in an_t]))
    print('analog: %d replicas, pin noise per replica %.4f%%, k sd %.1f pcm; solo time per replica: wall %.1f s '
          '(%s), cpu %.1f s' % (A['n'], 100 * A['pin'], 1e5 * A['k'], ta_w,
                                ', '.join('%.0f' % v['wall'] for v in an_t), ta_c))
    runs = sorted(key for (kind, key) in T if kind == 'rmc')
    R = {}
    for key in runs:
        R[key] = rmc('/home/claude/vwork/r9/tq/%s.json' % key)
        R[key].update(wall=T[('rmc', key)]['wall'], cpu=T[('rmc', key)]['cpu'])
    print('%-8s %4s %7s %5s %7s %8s %8s %8s | %8s %8s %8s | %7s %7s' % (
        'run', 'n', 's(%)', 'tau', 't_gen', 'wall', 'setup', 'cpu', 'pin run', 'pin asy', 'pin seed', 'k run', 'k asy'))
    if len(R) > 1:
        Sm = np.array([v['S'] for v in R.values()])
        rel = Sm.std(0, ddof=1) / Sm.mean(0)
        seed_sig = float(np.sqrt(np.mean(rel ** 2)))
    else:
        seed_sig = np.nan
    out = {}
    for key, v in R.items():
        sig_run = v['s'] * np.sqrt(v['tau'] / v['n'])
        setup = v['wall'] - v['t_all']
        fom_run = A['pin'] ** 2 * ta_w / (sig_run ** 2 * v['wall'])
        fom_asy = A['pin'] ** 2 * ta_w / (v['s'] ** 2 * v['tau'] / 100 * 120 * v['t_gen'])
        fom_seed = A['pin'] ** 2 * ta_w / (seed_sig ** 2 * v['wall'])
        k_run = A['k'] ** 2 * ta_w / (v['k_err'] ** 2 * v['wall'])
        k_asy = A['k'] ** 2 * ta_w / (v['k_err'] ** 2 * v['n'] / 100 * 120 * v['t_gen'])
        out[key] = (fom_run, fom_asy, fom_seed, k_run, k_asy)
        print('%-8s %4d %7.3f %5.2f %7.1f %8.0f %8.0f %8.0f | %8.2f %8.2f %8.2f | %7.2f %7.2f' % (
            key, v['n'], 100 * v['s'], v['tau'], v['t_gen'], v['wall'], setup, v['cpu'],
            fom_run, fom_asy, fom_seed, k_run, k_asy))
    F = np.array(list(out.values()))
    print('mean     ' + ' ' * 56 + '| %8.2f %8.2f %8.2f | %7.2f %7.2f' % tuple(F.mean(0)))
    print('seed-spread pin noise of a run: %.4f%% (per-run tau estimates: %s)' % (
        100 * seed_sig, ', '.join('%.4f%%' % (100 * v['s'] * np.sqrt(v['tau'] / v['n'])) for v in R.values())))


if __name__ == '__main__':
    main()
