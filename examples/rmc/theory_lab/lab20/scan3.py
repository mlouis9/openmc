"""Replica runs of one lab variant (sizelab.c), compared per pin with the plain analog reference in
the analog reference file (SL_REF, default scan_p07.json from scan.py; same problem, same lengths).

python3 scan3.py OUT.json LABEL MODE N REPS [KEY=VAL ...]
  MODE   analog | rmc
  keys   npp nbpp nrpp nact ninact gc pfwd bal, and any SL_* environment variable (SL_CMFD=1 ...)

Stores the per-pin relative variance per active generation, the time per generation, the per-pin FOM
ratio against the plain analog reference (median and quartiles), the whole-lattice ratio, the z of the
pooled mean, and the first-harmonic content c1 of the pin profile (tilt check)."""
import json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np

out, label, mode, N, reps = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
opt = dict(npp='1000', nbpp='500', nrpp='100', nact='300', ninact=None, gc='16', pfwd='0.7', bal='0', exe='./sizelab')
env = dict(os.environ)
for kv in sys.argv[6:]:
    k_, v_ = kv.split('=', 1)
    if k_.startswith('SL_'):
        env[k_] = v_
    else:
        opt[k_] = v_
nact = int(opt['nact'])
ninact = opt['ninact'] or ('20' if mode == 'analog' else '40')
res = json.load(open(out)) if os.path.exists(out) else {}
if label in res:
    print(f'{label}: done'); sys.exit(0)
A = json.load(open(os.environ.get('SL_REF', 'scan_p07.json')))[str(N)]['analog']
Ra = np.array(A['R_mean'])
x = (np.arange(N) + 0.5) / N
cosx = np.cos(np.pi * x)


def c1(R):
    return float(((R / Ra.mean() - 1) * cosx).sum() / (cosx * cosx).sum()) if N > 1 else 0.0


def run(r):
    if mode == 'analog':
        args = ['analog', N, 31000 + r, opt['npp'], nact, ninact, 0, 0, 0, 1.4, opt['pfwd']]
    else:
        args = ['rmc', N, 41000 + r, 0, nact, ninact, opt['nbpp'], opt['nrpp'], opt['gc'], 1.4, opt['pfwd'], opt['bal']]
    p = subprocess.run([opt['exe']] + [str(a) for a in args], capture_output=True, text=True, env=env)
    return json.loads(p.stdout)


t0 = time.time()
with ThreadPoolExecutor(2) as ex:
    o = list(ex.map(run, range(reps)))
R = np.array([d['R'] for d in o])
t = float(np.mean([d['t_gen'] for d in o]))
Rm = R.mean(0)
relvar = R.var(0, ddof=1) / Rm ** 2 * nact
whole = float(np.var(R.mean(1), ddof=1) / Rm.mean() ** 2 * nact)
fom = np.array(A['relvar_gen']) * A['t_gen'] / (relvar * t)
sea2 = np.array(A['relvar_gen']) / nact / 16 * Ra ** 2
ser2 = relvar / nact / reps * Rm ** 2
z = (Rm.mean() - Ra.mean()) / np.sqrt(sea2.mean() / N + ser2.mean() / N)
cs = np.array([c1(r) for r in R])
d = dict(mode=mode, N=N, reps=reps, opt=opt, env={k: v for k, v in env.items() if k.startswith('SL_')},
         R_mean=Rm.tolist(), relvar_gen=relvar.tolist(), t_gen=t, k=float(np.mean([q['k'] for q in o])),
         W_abs=float(np.mean([q['W_abs'] for q in o])), fom_pin_median=float(np.median(fom)),
         fom_pin_q=[float(np.quantile(fom, q)) for q in (0.25, 0.75)],
         fom_whole=float(A['whole'] * A['t_gen'] / (whole * t)), z_mean=float(z),
         c1=cs.tolist(), c1_mean=float(cs.mean()), c1_se=float(cs.std(ddof=1) / np.sqrt(reps)), wall=time.time() - t0)
res = json.load(open(out)) if os.path.exists(out) else {}
res[label] = d
json.dump(res, open(out, 'w'), indent=1)
print(f"{label:>16s} {mode:6s} N {N:4d}: relvar/gen pin {np.median(relvar):.3e} t {t:.4f} | FOM pin {d['fom_pin_median']:.2f} "
      f"[{d['fom_pin_q'][0]:.2f},{d['fom_pin_q'][1]:.2f}] whole {d['fom_whole']:.2f} | z {z:+.2f} | c1 {cs.mean():+.5f}+/-{d['c1_se']:.5f} "
      f"| k {d['k']:.5f} ({d['wall']:.0f} s)", flush=True)
