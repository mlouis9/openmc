"""Per-generation variance of each QOI split into the low (L), ray difference
(D) and bank (B) parts: python vdec.py LAT SEEDS -> LAT/vdec.json"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dana
lat, seeds = sys.argv[1], sys.argv[2]
os.environ['DANA_SEEDS'] = seeds
D = f'{dana.HERE}/{lat}'
cands = [f'{D}/rmc/t_{s}' for s in seeds.split(',')]
runs = [dana.load_rmc(c) for c in cands]
out = {}
for tag in 'rd':
    for key in ('pin_nf', 'U235:f', 'Pu239:f', 'U238:a', 'Xe135:a', 'Gd155:a', 'Gd157:a'):
        acc = {k: [] for k in ('L', 'D', 'B', 'tot')}
        for r in runs:
            lab = r['r']['labels']
            if key != 'pin_nf' and key not in lab:
                break
            for scope in ('reg', 'sig1g'):
                pass
            def parts(st):
                Pp = r[st]['Yparts'] if key == 'pin_nf' else {k: r[st]['parts'][k][:, :, lab.index(key)] for k in 'LDB'}
                Yp = r[st]['Yparts']
                return Pp, Yp
            Pr, Yr = parts('r')
            Pt, Yt = parts('t')
            den_r = sum(Yr[k] for k in 'LDB').sum(1)
            den_t = sum(Yt[k] for k in 'LDB').sum(1)
            # regional shares (num_reg / fuel nu-fission), linearized per part
            Qr = sum(Pr[k] for k in 'LDB').sum(0) / den_r.sum()
            Qt = sum(Pt[k] for k in 'LDB').sum(0) / den_t.sum()
            z = {}
            for k in 'LDB':
                zr = (Pr[k] - Qr * Yr[k].sum(1, keepdims=True)) / den_r.mean()
                zt = (Pt[k] - Qt * Yt[k].sum(1, keepdims=True)) / den_t.mean()
                z[k] = zr if tag == 'r' else zt - zr
            ztot = sum(z.values())
            for k in 'LDB':
                acc[k].append(np.mean(z[k].var(0) / Qr ** 2))
            acc['tot'].append(np.mean(ztot.var(0) / Qr ** 2))
        else:
            out[f'reg:{key}|{tag}'] = {k: float(np.mean(v)) for k, v in acc.items()}
json.dump(out, open(f'{D}/vdec.json', 'w'), indent=1)
for k, v in out.items():
    print(f"{k:18s} per-gen rel sd tot {100*np.sqrt(v['tot']):.3f}%  L {100*np.sqrt(v['L']):.3f}%  D {100*np.sqrt(v['D']):.3f}%  B {100*np.sqrt(v['B']):.3f}%")
