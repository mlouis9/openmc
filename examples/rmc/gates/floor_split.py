"""Decompose the hybrid add-back's floor at fixed outgoing energy into a
region-level part and within-region spatial and angular structure.

Runs gates/field_lab.py unchanged and intercepts its first hybrid call of
rmc.backward_residual_s (same field, control, depth and options). For n0 of
that call's states it evaluates the add-back A(x, u, E) with M lines at
  joint  : K positions uniform in the state's region, K directions isotropic
  space  : K positions, the state's own direction
  angle  : the state's own position, K directions
at the state's own energy, and writes per state the mean of A and the mean
of |A| over each set. The ratio |mean A| / mean |A| of the joint set is the
fraction of the floor that a region-level (flat) correction at this energy
could absorb; the rest is structure inside the region in space or angle.

Usage: python gates/floor_split.py OUT.npz [--n0 N --K K --Mfs M] -- <field_lab args>
"""
import sys
import numpy as np

argv = sys.argv[1:]
cut = argv.index('--')
own, rest = argv[:cut], argv[cut + 1:]
out = own[0]
opt = dict(n0=150, K=8, Mfs=2048, ejit=20)
for i in range(1, len(own), 2):
    opt[own[i].lstrip('-')] = int(own[i + 1])

import openmc.lib.rmc as rmc  # noqa: E402

_orig = rmc.backward_residual_s


def _iso(n, rng):
    mu = 2 * rng.random(n) - 1
    ph = 2 * np.pi * rng.random(n)
    st = np.sqrt(1 - mu ** 2)
    return np.column_stack([st * np.cos(ph), st * np.sin(ph), mu])


def _in_region(reg, n, x0, rng, half=0.0525 * 1.0001):
    # the FSRs are cells of the 12 x 12 mesh intersected with fuel or moderator:
    # rejection inside the mesh cell's box around x0, full z range
    pitch = 1.26 / 12
    ix = np.floor((x0[0] + 0.63) / pitch)
    iy = np.floor((x0[1] + 0.63) / pitch)
    lo = np.array([-0.63 + ix * pitch, -0.63 + iy * pitch, -1.0])
    hi = lo + np.array([pitch, pitch, 2.0])
    got = []
    for _ in range(200):
        if len(got) >= n:
            break
        c = lo + (hi - lo) * rng.random((4 * n, 3))
        ok = rmc.field_locate(c) == reg
        got.extend(c[ok])
    if len(got) < n:
        raise RuntimeError('region %d not inside the mesh cell of %s' % (reg, x0))
    return np.array(got[:n])


def _wrap(x, u, E, phi_cv, M=16, J=64, a=(1.0, 1.0), b_s=1.0, rr_tau=2.0, rr_p=0.5,
          seed=1, slot=1, hybrid=False):
    if not hybrid:
        return _orig(x, u, E, phi_cv, M, J, a, b_s, rr_tau, rr_p, seed, slot, hybrid)
    rng = np.random.default_rng(17)
    n0, K, Mf = opt['n0'], opt['K'], opt['Mfs']
    sel = rng.choice(len(E), min(n0, len(E)), replace=False)
    reg = rmc.field_locate(x[sel])
    X, U, EE, tag = [], [], [], []
    for j, i in enumerate(sel):
        xs = _in_region(reg[j], 2 * K, x[i], rng)
        us = _iso(2 * K, rng)
        X += [x[i][None]];          U += [u[i][None]];          EE += [[E[i]]];      tag += [(j, 0)]
        X += [xs[:K]];              U += [us[:K]];              EE += [[E[i]] * K];  tag += [(j, 1)] * K
        X += [xs[K:]];              U += [np.repeat(u[i][None], K, 0)]; EE += [[E[i]] * K]; tag += [(j, 2)] * K
        X += [np.repeat(x[i][None], K, 0)]; U += [us[K:]];      EE += [[E[i]] * K];  tag += [(j, 3)] * K
        # energy: the state's own position and direction, E jittered by up
        # to +-opt['ejit'] per mille in lethargy
        ej = E[i] * np.exp((2 * rng.random(K) - 1) * opt['ejit'] * 1e-3)
        X += [np.repeat(x[i][None], K, 0)]; U += [np.repeat(u[i][None], K, 0)]; EE += [list(ej)]; tag += [(j, 4)] * K
    X, U, EE = np.vstack(X), np.vstack(U), np.concatenate([np.atleast_1d(e) for e in EE])
    tag = np.array(tag)
    rr = _orig(X, U, EE, phi_cv, Mf, J, a, b_s, rr_tau, rr_p, seed + 991, slot, hybrid)[:, 0]
    res = dict(E=E[sel], x=x[sel], reg=reg, A0=np.zeros(len(sel)))
    for k, nm in ((1, 'joint'), (2, 'space'), (3, 'angle'), (4, 'energy')):
        res[nm + '_mean'] = np.zeros(len(sel))
        res[nm + '_abs'] = np.zeros(len(sel))
    for j in range(len(sel)):
        res['A0'][j] = rr[(tag[:, 0] == j) & (tag[:, 1] == 0)][0]
        for k, nm in ((1, 'joint'), (2, 'space'), (3, 'angle'), (4, 'energy')):
            v = rr[(tag[:, 0] == j) & (tag[:, 1] == k)]
            res[nm + '_mean'][j] = v.mean()
            res[nm + '_abs'][j] = np.abs(v).mean()
    np.savez(out, **res, opt=np.array([n0, K, Mf, opt['ejit']]))
    for nm in ('joint', 'space', 'angle', 'energy'):
        print(nm, 'sum|mean| / sum mean|A| = %.3f' % (np.abs(res[nm + '_mean']).sum() / res[nm + '_abs'].sum()))
    rad = np.hypot(res['x'][:, 0], res['x'][:, 1])
    for nm_z, z in (('fuel', rad < 0.4096), ('mod', rad >= 0.4096)):
        for lo, hi in ((0, 10), (10, 1e3), (1e3, 1e5), (1e5, 2e7)):
            s = z & (res['E'] >= lo) & (res['E'] < hi)
            if s.sum() == 0:
                continue
            print('  %-4s E %g-%g n %3d  joint %.3f  space %.3f  angle %.3f  energy %.3f  (sum mean|A| %.3e)' % (
                nm_z, lo, hi, s.sum(),
                np.abs(res['joint_mean'][s]).sum() / res['joint_abs'][s].sum(),
                np.abs(res['space_mean'][s]).sum() / res['space_abs'][s].sum(),
                np.abs(res['angle_mean'][s]).sum() / res['angle_abs'][s].sum(),
                np.abs(res['energy_mean'][s]).sum() / res['energy_abs'][s].sum(), res['joint_abs'][s].sum()), flush=True)
    raise SystemExit(0)


rmc.backward_residual_s = _wrap
sys.argv = [sys.argv[0].replace('floor_split', 'field_lab')] + rest
sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent))
import field_lab  # noqa: E402
field_lab.main()
