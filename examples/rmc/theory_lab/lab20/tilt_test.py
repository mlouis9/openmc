"""Slow-mode retention of a tilted field: RMC replicas at N pins with the field's emission tilted by
eps cos(pi x/H); the first-harmonic content c1 of the per-pin capture ratio R against the analog mean.
python3 tilt_test.py OUT.json LABEL N REPS EPS NINACT NACT [bal extra_env...]"""
import json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
out, label, N, reps, eps, ninact, nact = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5], int(sys.argv[6]), int(sys.argv[7])
bal = sys.argv[8] if len(sys.argv) > 8 else '0'
exe = os.environ.get('SL_EXE', './sizelab')
A = json.load(open(os.environ.get('SL_REF', 'scan_p07.json')))[str(N)]['analog']
Ra = np.array(A['R_mean'])
x = (np.arange(N) + 0.5) / N
c = np.cos(np.pi * x)
def c1(R):
    return float(((R / Ra.mean() - 1) * c).sum() / (c * c).sum())
env = dict(os.environ, SL_TILT=eps)
def run(r):
    p = subprocess.run([exe, 'rmc', str(N), str(9100 + r), '0', str(nact), str(ninact), '500', '100', '16', '1.4', '0.7', bal],
                       capture_output=True, text=True, env=env)
    return json.loads(p.stdout)
t0 = time.time()
with ThreadPoolExecutor(2) as ex:
    o = list(ex.map(run, range(reps)))
R = np.array([d['R'] for d in o])
cs = np.array([c1(r) for r in R])
res = json.load(open(out)) if os.path.exists(out) else {}
res[label] = dict(N=N, eps=float(eps), ninact=ninact, nact=nact, bal=bal, c1=cs.tolist(), c1_mean=float(cs.mean()),
                  c1_se=float(cs.std(ddof=1) / np.sqrt(reps)), c1_analog=c1(Ra), k=[d['k'] for d in o], wall=time.time() - t0)
json.dump(res, open(out, 'w'), indent=1)
print(f"{label}: N {N} eps {eps} ninact {ninact} nact {nact}: c1 = {cs.mean():+.5f} +/- {cs.std(ddof=1)/np.sqrt(reps):.5f} "
      f"(analog {c1(Ra):+.5f}); k {np.mean([d['k'] for d in o]):.5f} ({time.time()-t0:.0f} s)", flush=True)
