"""Region-level (stored-field-like) basis test on POD snapshots (round 9).

Per material class x group x radial bin, the residual's mean shape over the snapshot's local design is
fitted on half the snapshots (R1) and removed from the other half (R2), as a field term with one fixed
coefficient per region would; compare with gates/pod_defect_analyze.py, whose coefficients are fitted per
snapshot. Caveat: the design's energies are log-uniform across each group (heavy weight on the thermal
group's low tail), so the class shares here are not production's (gates/injected_weight.py).
    python gates/region_basis.py DIR [DIR ...]
"""
import glob
import sys

import numpy as np

CLASSES = [('mod thermal 0-0.058 eV', True, 0), ('mod 4 eV-5.5 keV', True, 5), ('mod 5.5 keV-0.8 MeV', True, 6),
           ('fuel 4 eV-5.5 keV', False, 5)]
for D in sys.argv[1:]:
    R1, R2, X, G = [], [], [], []
    for p in sorted(glob.glob(f'{D}/pod_*.npz')):
        z = np.load(p)
        R1.append(z['R1']); R2.append(z['R2']); X.append(z['x']); G.append(z['grp'])
    R1, R2, x, g = map(np.concatenate, (R1, R2, X, G))
    r = np.hypot(x[:, 0], x[:, 1])
    mod = r >= 0.4096
    half = np.random.default_rng(0).random(len(g)) < 0.5
    print(f'{D}: {len(g)} snapshots')
    for name, c, gg in CLASSES:
        s = (mod == c) & (g == gg)
        if s.sum() < 8:
            continue
        out = []
        for nb in (1, 2, 4, 8):
            e = np.quantile(r[s], np.linspace(0, 1, nb + 1)); e[-1] += 1
            L = left = 0.0
            for k in range(nb):
                sk = s & (r >= e[k]) & (r < e[k + 1])
                for tr, te in ((half, ~half), (~half, half)):
                    a, b = sk & tr, sk & te
                    if a.sum() < 3 or b.sum() < 1:
                        continue
                    left += np.abs(R2[b] - R1[a].mean(0)).sum(); L += np.abs(R2[b]).sum()
            out.append(f'{nb} bins {left / max(L, 1e-300):.3f}')
        print(f'  {name:24s} n {s.sum():4d}  L1 left with the region-mean shape removed: ' + ', '.join(out))
