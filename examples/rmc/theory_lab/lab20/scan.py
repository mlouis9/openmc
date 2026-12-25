"""Size scan: analog vs RMC per-pin FOM on the rod lattice (sizelab.c).
python3 scan.py OUT.json N1,N2,... REPS [npp nbpp nrpp nact pfwd gc]"""
import json, subprocess, sys, os, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
out = sys.argv[1]; Ns = [int(x) for x in sys.argv[2].split(',')]; reps = int(sys.argv[3])
npp = int(sys.argv[4]) if len(sys.argv) > 4 else 1000
nbpp = int(sys.argv[5]) if len(sys.argv) > 5 else 500
nrpp = int(sys.argv[6]) if len(sys.argv) > 6 else 100
nact = int(sys.argv[7]) if len(sys.argv) > 7 else 300
pf = sys.argv[8] if len(sys.argv) > 8 else '0.7'
gc = sys.argv[9] if len(sys.argv) > 9 else '16'
res = json.load(open(out)) if os.path.exists(out) else {}
def run(args):
    p = subprocess.run([os.environ.get('SL_EXE', './sizelab')] + [str(a) for a in args], capture_output=True, text=True)
    return json.loads(p.stdout)
for N in Ns:
    key = str(N)
    if key in res: continue
    jobs = []
    for r in range(reps):
        jobs.append(('analog', [ 'analog', N, 1000 + r, npp, nact, 20, 0, 0, 0, 1.4, pf]))
        jobs.append(('rmc', ['rmc', N, 5000 + r, 0, nact, 40, nbpp, nrpp, gc, 1.4, pf]))
    t0 = time.time()
    with ThreadPoolExecutor(2) as ex:
        outs = list(ex.map(lambda j: (j[0], run(j[1])), jobs))
    d = {}
    for mode in ('analog', 'rmc'):
        o = [x for m, x in outs if m == mode]
        R = np.array([x['R'] for x in o])            # reps x N
        t = np.mean([x['t_gen'] for x in o])
        Rm = R.mean(0)
        relvar = R.var(0, ddof=1) / Rm ** 2 * nact    # per active generation
        d[mode] = dict(R_mean=Rm.tolist(), relvar_gen=relvar.tolist(), t_gen=t, k=float(np.mean([x['k'] for x in o])),
                       k_sd=float(np.std([x['k'] for x in o], ddof=1)), W_abs=float(np.mean([x['W_abs'] for x in o])),
                       whole=float(np.var(R.mean(1), ddof=1) / Rm.mean() ** 2 * nact))
    a, r = d['analog'], d['rmc']
    fom_pin = np.array(a['relvar_gen']) * a['t_gen'] / (np.array(r['relvar_gen']) * r['t_gen'])
    # exactness: pooled pin means
    Ra, Rr = np.array(a['R_mean']), np.array(r['R_mean'])
    sea = np.sqrt(np.array(a['relvar_gen']) / nact / reps) * Ra
    ser = np.sqrt(np.array(r['relvar_gen']) / nact / reps) * Rr
    z = (Rr.mean() - Ra.mean()) / np.sqrt((sea ** 2).mean() / N + (ser ** 2).mean() / N)
    d['fom_pin_median'] = float(np.median(fom_pin)); d['fom_whole'] = a['whole'] * a['t_gen'] / (r['whole'] * r['t_gen'])
    d['z_mean'] = float(z); d['wall'] = time.time() - t0
    res[key] = d
    json.dump(res, open(out, 'w'), indent=1)
    print(f"N {N:4d}: analog relvar/gen pin {np.median(a['relvar_gen']):.3e} t {a['t_gen']:.4f} | rmc {np.median(r['relvar_gen']):.3e} t {r['t_gen']:.4f} "
          f"W {r['W_abs']:.3f} | FOM pin {d['fom_pin_median']:.2f} whole {d['fom_whole']:.2f} | means z {z:+.2f} k {a['k']:.5f}/{r['k']:.5f} ({d['wall']:.0f} s)", flush=True)
