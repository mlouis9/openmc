"""Noise and cost of the band model's first-flight pin fission L_b from band
sweeps of the frozen field, per sweep of n rays (both tags at unit amplitude).

Usage: python gates/lb_noise.py N_RAYS N_SWEEPS [DEAD ACTIVE] -- <field_lab args>
"""
import sys
import time

import numpy as np

argv = sys.argv[1:]
cut = argv.index('--')
own, rest = argv[:cut], argv[cut + 1:]
n_rays, n_sw = int(own[0]), int(own[1])
dead, active = (float(own[2]), float(own[3])) if len(own) > 3 else (40.0, 200.0)

import openmc.lib.rmc as rmc  # noqa: E402

_orig = rmc.backward_residual_s


def _wrap(*a, **k):
    if not k.get('hybrid', False):
        return _orig(*a, **k)
    lr = sys._getframe(1).f_locals['self']
    import balance_ctl as bc
    nfl = bc.RayQoi._lane_nf(rmc, lr)
    fuel = np.flatnonzero(np.asarray(lr.region_mat) == 0)
    L = []
    t0 = time.time()
    for s in range(n_sw):
        Ps, _ = rmc.band_sweep(n_rays, dead=dead, active=active, seed=1000 + 17 * s, tags=1)
        Pf, _ = rmc.band_sweep(n_rays, dead=dead, active=active, seed=5000 + 17 * s, tags=2)
        L.append((nfl * (Ps + Pf)).sum(1)[fuel])
    t = (time.time() - t0) / n_sw
    L = np.array(L)
    rel = L.std(0, ddof=1) / L.mean(0)
    print('band sweeps: %d rays (dead %g, active %g) per tag: %.2f s per sweep pair, '
          'L_b rel sd per sweep rms %.4f%%, NL %d' % (n_rays, dead, active, t, 100 * np.sqrt(np.mean(rel ** 2)), nfl.shape[1]))
    raise SystemExit(0)


rmc.backward_residual_s = _wrap
sys.argv = [sys.argv[0].replace('lb_noise', 'field_lab')] + rest
sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent))
import field_lab  # noqa: E402
field_lab.main()
