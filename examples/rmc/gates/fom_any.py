"""FOM of RMC runs against analog replicas: python fom.py 'ANALOG_GLOB' TIMES.txt RMC.json [RMC.json ...]
Asymptotic (steady state in analog proportions: 120 generations at the active time per generation,
pin variance s^2 tau / n) and as-run (whole solo wall time, per-run tau estimate)."""
import glob, json, re, sys
import numpy as np
sys.path.insert(0, '/home/claude/vwork/r9'); sys.path.insert(0, '/home/claude/vwork/exact')
import kan
from noise import tau_int
from fom_final import rmc as rmcstat

A = sorted(glob.glob(sys.argv[1]))
S, K, T = [], [], []
for f in A:
    for r in json.load(open(f))['replicas']:
        s = np.array(r['nu_rates']); S.append(s / s.sum()); K.append(r['k']); T.append(r['time'])
S = np.array(S); rel = S.std(0, ddof=1) / S.mean(0)
pinA, kA = float(np.sqrt(np.mean(rel ** 2))), float(np.std(K, ddof=1))
times = {}
for l in open(sys.argv[2]):
    m = re.match(r'TIME (\w+) (\S+) wall ([\d.]+)', l)
    if m: times[(m.group(1), m.group(2))] = float(m.group(3))
ta = np.mean([v for (k_, _), v in times.items() if k_ == 'analog']) if any(k_ == 'analog' for k_, _ in times) else np.mean(T)
print(f'analog: {len(K)} replicas, pin {100*pinA:.4f}%, k sd {1e5*kA:.1f} pcm, mean k {np.mean(K):.5f}, time {ta:.0f} s')
for f in sys.argv[3:]:
    v = rmcstat(f)
    name = f.split('/')[-1][:-5]
    wall = times.get(('rmc', name), v['t_all'])
    sig_run = v['s'] * np.sqrt(v['tau'] / v['n'])
    fa = pinA ** 2 * ta / (v['s'] ** 2 * v['tau'] / 100 * 120 * v['t_gen'])
    fr = pinA ** 2 * ta / (sig_run ** 2 * wall)
    ka = kA ** 2 * ta / (v['k_err'] ** 2 * v['n'] / 100 * 120 * v['t_gen'])
    kr = kA ** 2 * ta / (v['k_err'] ** 2 * wall)
    r = json.load(open(f))['replicas'][0]
    kk = np.mean([x['k_balance'] for x in r['rows'][-v['n']:]])
    print(f'{name}: n {v["n"]} s {100*v["s"]:.3f}% tau {v["tau"]:.2f} t_gen {v["t_gen"]:.1f} wall {wall:.0f} '
          f'k {kk:.5f} kerr {1e5*v["k_err"]:.1f} | pin FOM asy {fa:.2f} run {fr:.2f} | k FOM asy {ka:.2f} run {kr:.2f}')
    Sr = v['S']; dz = (Sr - S.mean(0)) / np.sqrt(rel ** 2 * S.mean(0) ** 2 / len(K) + (sig_run * Sr) ** 2)
    print(f'   shape vs analog: chi2/dof {np.mean(dz**2):.2f} over {len(dz)} regions')
