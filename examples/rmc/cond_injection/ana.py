"""Conditioned-injection round: pin FOM and per-flight contributions.

python ana.py LAT NAME [NAME ...]   (LAT = water | g30)

FOM as gates/pin_fom.py (asymptotic per-generation form), with the lineage-split
diagnostic's time removed from each generation. Per-flight contributions: the
pin-shape error of a generation, linearized about the run's mean, is split into
the low part L, the rays' difference term D, and the bank tally by lineage age
(age 0 = first flight after injection), from the RMC_B_SPLIT re-flights; with
--ff-cond the age-0 rows are the booked conditioned first flight, which is what
the production tallies.
"""
import glob, json, os, sys
import numpy as np
sys.path.insert(0, '/home/claude/vwork/r9')
from noise import tau_int

REF = {'water': ('/home/claude/vwork/water/tq/refc_51*.json', 100.0, 16),
       'g30': ('/home/claude/vwork/g30/arefc/*.json', 270.0, 30)}
CLS = ['first flight (age 0)', 'age 1', 'ages 2-3', 'ages 4-7', 'age 8+']


def load(lat, name):
    base = f'/home/claude/vwork/ci/{lat}/{name}'
    if os.path.exists(base + '.json'):
        r = json.load(open(base + '.json'))['replicas'][0]
        q, rows = r['ray_qoi'], r['rows']
    else:
        rows = [json.loads(l) for l in open(base + '.rows.jsonl')]
        q = json.load(open(base + '.qoi.json'))
    bs = np.load(base + '_bsplit.npz') if os.path.exists(base + '_bsplit.npz') else None
    return q, rows, bs


def main():
    lat = sys.argv[1]
    refg, ta, n_in = REF[lat]
    S = np.array([np.array(r['nu_rates']) / np.sum(r['nu_rates'])
                  for f in sorted(glob.glob(refg)) for r in json.load(open(f))['replicas']])
    rel = S.std(0, ddof=1) / S.mean(0)
    pinA = np.sqrt(np.mean(rel ** 2))
    out = {}
    for name in sys.argv[2:]:
        q, rows, bs = load(lat, name)
        L, D, B = (np.array(q[k]) for k in ('L_gen', 'D_gen', 'B_gen'))
        Y = L + D + B
        n = len(Y)
        Sg = Y / Y.sum(1, keepdims=True)
        Sn = Sg / Sg.mean(0)
        s = np.sqrt(np.mean(Sn.var(0, ddof=1)))
        tau = np.mean([max(1.0, tau_int(Sn[:, j])) for j in range(Sn.shape[1])])
        act = rows[-n:]
        tg_all = np.array([float(x['time']) for x in act])
        tbs = np.array([float(x.get('cancel', {}).get('bsplit_time', 0.0)) for x in act])
        tg = float(np.mean(tg_all - tbs))
        fom = pinA ** 2 * ta / (s ** 2 * tau / 100 * 120 * tg)
        fom_notau = pinA ** 2 * ta / (s ** 2 / 100 * 120 * tg)
        Sr = Y.sum(0) / Y.sum()
        sr = s * np.sqrt(tau / n)
        dz = (Sr - S.mean(0)) / np.sqrt(rel ** 2 * S.mean(0) ** 2 / len(S) + (sr * Sr) ** 2)
        W = np.array([float(x['W_abs']) for x in act])
        res = dict(n=n, s=s, tau=tau, tg=tg, tbs=float(tbs.mean()), fom=fom, fom_notau=fom_notau,
                   chi2=float(np.mean(dz ** 2)), W=float(W.mean()))
        # per-flight contributions (linearized relative shape error)
        if bs is not None:
            ng = n + n_in - 1                   # the split has no row for generation 0 (empty bank)
            ev = bs['ev'][ng - n:ng]
            ff = bs['ff'][ng - n:ng] if 'ff' in bs.files else np.zeros((n, ev.shape[2]))
            fuel = np.flatnonzero(np.abs(bs['ev']).sum((0, 1)) > 0)
            assert len(fuel) == L.shape[1], (len(fuel), L.shape)
            ev, ff = ev[:, :, fuel], ff[:, fuel]
            res['corr_B_split'] = float(np.mean([np.corrcoef(B[:, j], ev[:, :7, j].sum(1) if not np.any(ff) else
                                                              (ev[:, 3:7, j].sum(1) + ff[:, j]))[0, 1]
                                                 for j in range(len(fuel))]))
            use_ff = bool(np.any(ff != 0))
            fresh = ff if use_ff else ev[:, :3].sum(1)
            parts = dict(L=L, D=D)
            parts[CLS[0]] = fresh
            for c, k in zip((3, 4, 5, 6), CLS[1:]):
                parts[k] = ev[:, c]
            Ybar = Y.mean(0)
            Ytot = Ybar.sum()

            def contrib(X):
                Xc = X - X.mean(0)
                return Xc / Ybar - Xc.sum(1, keepdims=True) / Ytot
            C = {k: contrib(v) for k, v in parts.items()}
            Ctot = sum(C.values())
            vt = np.mean(Ctot.var(0, ddof=1))
            res['var_total_split'] = float(vt)
            res['var_prod'] = float(s ** 2)
            res['parts'] = {}
            for k, c in C.items():
                v = np.mean(c.var(0, ddof=1))
                cov = np.mean([np.cov(c[:, j], (Ctot - c)[:, j])[0, 1] for j in range(c.shape[1])])
                res['parts'][k] = dict(var=float(v), share=float(v / vt), cov_rest=float(cov))
            # robustness: per-generation squared first-flight contribution, worst generations dropped
            cf = C[CLS[0]]
            g2 = np.mean((cf - cf.mean(0)) ** 2, axis=1)
            o = np.argsort(g2)
            res['ff_drop'] = [float(np.mean(g2[o[:len(o) - k]])) for k in (0, 1, 3)]
            res['ff_maxmed'] = float(g2.max() / np.median(g2))
            res['W_cls'] = [float(x) for x in bs['W'][ng - n:ng].mean(0)]
            res['booked_ff'] = use_ff
        out[name] = res
        print(f"{name:10s} n {n} W {res['W']:.2f} s {100*s:.3f}% tau {tau:.2f} t_gen {tg:.1f} (+diag {res['tbs']:.1f}) "
              f"| pin FOM {fom:.3f} (tau=1: {fom_notau:.3f}) chi2/dof {res['chi2']:.2f}")
        if 'parts' in res:
            print('    per-generation variance of the relative pin shape, 1e-6 (share of the split total; covariance with the rest)')
            for k, v in res['parts'].items():
                print(f"      {k:22s} {1e6*v['var']:8.2f}  ({v['share']:.2f}; cov {1e6*v['cov_rest']:+.2f})")
            print(f"      {'total (split)':22s} {1e6*res['var_total_split']:8.2f}   production {1e6*res['var_prod']:.2f}"
                  f"   corr(B, split) {res['corr_B_split']:.2f}")
    json.dump(out, open(f'/home/claude/vwork/ci/{lat}_ana.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
