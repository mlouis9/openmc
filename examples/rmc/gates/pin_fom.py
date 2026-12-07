"""pinfom with partial-run support: python pinfom_p.py REFGLOB ANALOG_TIME PATH[.json] ...
A path without a finished .json is read from PATH.rows.jsonl and PATH.qoi.json (the per-generation snapshots)."""
import json, sys, glob, os
import numpy as np
sys.path.insert(0, '/home/claude/vwork/r9'); from noise import tau_int
S = np.array([np.array(r['nu_rates']) / np.sum(r['nu_rates']) for f in sorted(glob.glob(sys.argv[1])) for r in json.load(open(f))['replicas']])
rel = S.std(0, ddof=1) / S.mean(0); pinA = np.sqrt(np.mean(rel ** 2)); ta = float(sys.argv[2])
for f in sys.argv[3:]:
    base = f[:-5] if f.endswith('.json') else f
    if os.path.exists(base + '.json'):
        r = json.load(open(base + '.json'))['replicas'][0]; q = r['ray_qoi']; rows = r['rows']; wall = r['time']; tag = ''
    else:
        rows = [json.loads(l) for l in open(base + '.rows.jsonl')]; q = json.load(open(base + '.qoi.json'))
        wall = sum(float(x['time']) for x in rows); tag = ' (partial)'
    Y = np.array(q['L_gen']) + np.array(q['D_gen']) + np.array(q['B_gen']); n = len(Y)
    Sg = Y / Y.sum(1, keepdims=True); Sn = Sg / Sg.mean(0)
    s = np.sqrt(np.mean(Sn.var(0, ddof=1))); tau = np.mean([max(1.0, tau_int(Sn[:, j])) for j in range(Sn.shape[1])])
    tg = np.mean([float(x['time']) for x in rows[-n:]])
    fa = pinA ** 2 * ta / (s ** 2 * tau / 100 * 120 * tg); sr = s * np.sqrt(tau / n); fr = pinA ** 2 * ta / (sr ** 2 * wall)
    Sr = Y.sum(0) / Y.sum(); dz = (Sr - S.mean(0)) / np.sqrt(rel ** 2 * S.mean(0) ** 2 / len(S) + (sr * Sr) ** 2)
    print(f'{base.split("/")[-1]:16s} n {n} s {100*s:.3f}% tau {tau:.2f} t_gen {tg:.1f} wall {wall:.0f} | pin FOM asy {fa:.2f} run {fr:.2f} | chi2/dof {np.mean(dz**2):.2f}{tag}')
