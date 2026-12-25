"""The per-generation net emission of the correction, per tag, from the coarse-cell log of a pack
(reports/RMC_Twenty_Report.tex, Section 5).

In a single pincell the normalization a_{n+1} = b/f_n absorbs the net of every generation's emission,
so its noise does not reach the pincell's figure of merit (the Martingale Control report found no
variance explained by the add-back's net per material and group). In a lattice or core each pin has
its own net, and the part of it along a slow spatial mode is not absorbed: it is the innovation that
the slow mode accumulates. With one collision per generation a mode of dominance ratio DR keeps a
fraction lambda = 1 - (1 - DR)/L of its amplitude per generation, L the number of collisions per
neutron produced, so it remembers an innovation for tau_s = L/(1 - DR) generations.

This prints, for each pack, the standard deviation per generation of the fission-tag and scattering-tag
net (injection, the bank's children, and their sum), relative to the generation's production, with
their integrated autocorrelation, and, given L, the slow-mode memory for a few dominance ratios and the
analog-equivalent comparison of the stationary slow-mode noise rate:
    eta_inf = (s_A^2 t_A) / (s_R^2 tau_R t_R L^2)
with s_A^2 = c/N the analog per-pin fission-source innovation for N histories per pin per generation
(c = 1 to 1.5) at t_A seconds, s_R the pin net per RMC generation at t_R seconds. eta_inf is the ratio
of figures of merit of the slow-mode part of a pin rate in the stationary regime (runs much longer than
tau_s), without coarse rebalance.

    python gates/fission_net.py PACK.npz [PACK.npz ...] [--L 120] [--analog-N 20000 --analog-t 2.33]
"""
import argparse

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('packs', nargs='+')
ap.add_argument('--L', type=float, default=None, help='collisions per neutron produced (analog_supercell.py --collisions)')
ap.add_argument('--L-json', default=None, help='analog JSON with an L entry (overrides --L)')
ap.add_argument('--analog-N', type=float, default=20000.0)
ap.add_argument('--analog-t', type=float, default=2.33)
ap.add_argument('--skip', type=int, default=30, help='generations dropped at the start of the active log')
a = ap.parse_args()
L = a.L
if a.L_json:
    import glob
    import json
    vals = [json.load(open(p)).get('L') for p in sorted(glob.glob(a.L_json))]
    vals = [v for v in vals if v is not None]
    if vals:
        L = float(np.mean(vals))
        print(f'L = {L:.1f} collisions per neutron produced ({len(vals)} analog runs)')


def tau_int(x):
    """Integrated autocorrelation time of a (replicas, generations) array, Sokal window."""
    xc = x - x.mean(1, keepdims=True)
    v = (xc ** 2).mean()
    t = 1.0
    for lag in range(1, min(60, x.shape[1] // 3)):
        r = (xc[:, lag:] * xc[:, :-lag]).mean() / v
        t += 2 * r
        if lag >= 5 * t:
            break
    return max(t, 0.05), v


for path in a.packs:
    z = np.load(path, allow_pickle=True)
    if 'cells_inj' not in z.files:
        print(f'{path}: no cell log')
        continue
    s0 = a.skip
    inj = z['cells_inj'][:, s0:, :].astype(float)
    ch = z['cells_children'][:, s0:, :].astype(float)
    nc = inj.shape[2]
    h = nc // 2                                    # cells: tag s first, then tag f (cells.py)
    t = float(np.nanmean(z['t_gen'][:, s0:]))
    k = float(np.nanmean(z['k'][:, s0:]))
    f = z['f'][:, s0:].astype(float) if 'f' in z.files else 1.0
    print(f'{path.split("/")[-1]}: {inj.shape[0]} replicas x {inj.shape[1]} generations, {t:.1f} s per generation')
    print(f'  {"net per generation / production":34s} {"sd":>9s} {"tau":>6s}')
    rows = {}
    for tag, sl, scale in (('f', slice(h, nc), k), ('s', slice(0, h), 1.0)):
        for name, X in (('injection', inj[:, :, sl].sum(2)), ('children', ch[:, :, sl].sum(2)),
                        ('sum', (inj[:, :, sl] + ch[:, :, sl]).sum(2))):
            X = X * scale / f
            ti, v = tau_int(X)
            rows[(tag, name)] = (v, ti)
            print(f'  tag {tag} {name:28s} {np.sqrt(v):9.2e} {ti:6.2f}')
    v, ti = rows[('f', 'sum')]
    if L:
        sa2 = (1.0 / a.analog_N, 1.5 / a.analog_N)
        eta = [s * a.analog_t / (v * ti * t * L * L) for s in sa2]
        print(f'  slow-mode memory L/(1-DR) at L = {L:.0f}: ' +
              ', '.join(f'DR {dr}: {L / (1 - dr):,.0f} generations' for dr in (0.97, 0.99, 0.995)))
        print(f'  eta_inf (stationary slow-mode FOM ratio, fission tag, no rebalance): {eta[0]:.2e} to {eta[1]:.2e}')
