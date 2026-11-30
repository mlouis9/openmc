"""How much of the field's defect a richer low-order representation can absorb.

Runs gates/field_lab.py unchanged and intercepts its first hybrid call of
rmc.backward_residual_s. Without the tangent-linear CE correction (--not1)
the hybrid add-back at an outgoing state z = (x, u, E) is the defect of the
field with respect to its own continuous operator,
    D(z) = K psi~[Q_F](z) - Q_F(z),
the exact elastic kernel applied to the band transport of the field's source
along the true backward characteristics, less the field's stored emission.

For n0 of the call's states (drawn by the add-back proposal q, whose weight
factor f = 1 / (N q) is read from the caller) the defect is evaluated with M
lines on two sets in the state's region and proposal cell:
  J : K pairs (position uniform in the region, direction isotropic) at E
  B : K triples as J with E uniform in lethargy within E's fine bin
and the L1 norm sum_j f_j <|D - P D|>_J is reported for the projections P
  none    : D itself (the floor)
  bin     : the region's mean over B (a coefficient per region and fine bin,
            the field's present emission basis)
  binP1   : a + b.u fitted on B (adds a current per region and fine bin)
  pointE  : the region's mean over J (unlimited energy resolution)
  pointP1 : a + b.u fitted on J
Means and fits over J are leave-one-out, so line noise is not fitted away.
The line noise itself is estimated from a second evaluation of each state.

Usage: python gates/defect_split.py OUT.npz FINE_EDGES_H5 [--n0 N --K K --Mds M] -- <field_lab args>
"""
import sys

import numpy as np

argv = sys.argv[1:]
cut = argv.index('--')
own, rest = argv[:cut], argv[cut + 1:]
out, fine_h5 = own[0], own[1]
opt = dict(n0=200, K=24, Mds=1024, gset=0)
for i in range(2, len(own), 2):
    opt[own[i].lstrip('-')] = int(own[i + 1])

import h5py  # noqa: E402
import openmc.lib.rmc as rmc  # noqa: E402

with h5py.File(fine_h5) as f_:
    FINE = np.asarray(f_['fine_edges'][()], float)

_orig = rmc.backward_residual_s


def _iso(n, rng):
    mu = 2 * rng.random(n) - 1
    ph = 2 * np.pi * rng.random(n)
    st = np.sqrt(1 - mu ** 2)
    return np.column_stack([st * np.cos(ph), st * np.sin(ph), mu])


def _in_region(reg, n, x0, rng):
    pitch = 1.26 / 12
    ix = np.floor((x0[0] + 0.63) / pitch)
    iy = np.floor((x0[1] + 0.63) / pitch)
    lo = np.array([-0.63 + ix * pitch, -0.63 + iy * pitch, -1.0])
    hi = lo + np.array([pitch, pitch, 2.0])
    got = []
    for _ in range(400):
        if len(got) >= n:
            break
        c = lo + (hi - lo) * rng.random((4 * n, 3))
        ok = rmc.field_locate(c) == reg
        got.extend(c[ok])
    if len(got) < n:
        raise RuntimeError('region %d not inside the mesh cell of %s' % (reg, x0))
    return np.array(got[:n])


def _loo_mean(a):
    n = a.size
    return (a.sum() - a) / (n - 1)


def _p1_fit(u, a):
    X = np.column_stack([np.ones(len(a)), u])
    c, *_ = np.linalg.lstsq(X, a, rcond=None)
    return c


def _loo_p1(u, a):
    pred = np.empty_like(a)
    for i in range(a.size):
        m = np.ones(a.size, bool)
        m[i] = False
        c = _p1_fit(u[m], a[m])
        pred[i] = c[0] + u[i] @ c[1:]
    return pred


def _wrap(x, u, E, phi_cv, M=16, J=64, a=(1.0, 1.0), b_s=1.0, rr_tau=2.0, rr_p=0.5,
          seed=1, slot=1, hybrid=False):
    if not hybrid:
        return _orig(x, u, E, phi_cv, M, J, a, b_s, rr_tau, rr_p, seed, slot, hybrid)
    # the caller's proposal: w = rr * cm / (n_exp Fs[ci]) (long_ray, hybrid add-back)
    fr = sys._getframe(1).f_locals
    lr = fr['self']
    Fs, Nz, Ns, Kf = fr['Fs'], fr['Nz'], fr['Ns'], fr.get('Kf', 1)
    reg_all = rmc.field_locate(x)
    dE = fr['pz']['pEhi'] - fr['pz']['pElo']
    n_exp = ((Nz - Ns) // Kf) / Fs.sum()
    ci = fr['cidx'](reg_all, E)
    fac = lr.V[reg_all] * dE * 4.0 * np.pi / (n_exp * Fs.ravel()[ci])
    GE = np.asarray(rmc.field_groups(), float) if opt.get('gset') else None

    rng = np.random.default_rng(23)
    n0, K, Mf = opt['n0'], opt['K'], opt['Mds']
    sel = rng.choice(len(E), min(n0, len(E)), replace=False)
    X, U, EE, tag = [], [], [], []
    for j, i in enumerate(sel):
        xs = _in_region(reg_all[i], 2 * K, x[i], rng)
        us = _iso(2 * K, rng)
        fb = np.clip(np.searchsorted(FINE, E[i], side='right') - 1, 0, FINE.size - 2)
        eb = FINE[fb] * np.exp(rng.random(K) * np.log(FINE[fb + 1] / FINE[fb]))
        X += [x[i][None], x[i][None]];  U += [u[i][None], u[i][None]];  EE += [[E[i]], [E[i]]];  tag += [(j, 0), (j, 1)]
        X += [xs[:K]];  U += [us[:K]];  EE += [[E[i]] * K];  tag += [(j, 2)] * K
        X += [xs[K:]];  U += [us[K:]];  EE += [list(eb)];    tag += [(j, 3)] * K
        if GE is not None:
            g = np.clip(np.searchsorted(GE, E[i], side='right') - 1, 0, GE.size - 2)
            glo = max(GE[g], 1.0e-5)
            eg = glo * np.exp(rng.random(K) * np.log(GE[g + 1] / glo))
            xg = _in_region(reg_all[i], K, x[i], rng)
            X += [xg];  U += [_iso(K, rng)];  EE += [list(eg)];  tag += [(j, 4)] * K
    X, U, EE = np.vstack(X), np.vstack(U), np.concatenate([np.atleast_1d(e) for e in EE])
    tag = np.array(tag)
    # every evaluation with its own line seeds: the duplicate of the state
    # (tag 1) is an independent quadrature of the same point
    rr = np.zeros(len(EE))
    qq = np.zeros(len(EE))
    for t in range(5):
        m = tag[:, 1] == t
        if not m.any():
            continue
        o_ = _orig(X[m], U[m], EE[m], phi_cv, Mf, J, a, b_s, rr_tau, rr_p,
                   seed + 991 + 7 * t, slot, hybrid)
        rr[m] = o_[:, 0]
    # the field's own scattering emission at each sample (region, E): the
    # scale of a group-level anisotropy model
    rg_ = rmc.field_locate(X)
    m2 = (tag[:, 1] >= 2) & (rg_ >= 0)
    qq[m2] = rmc.field_evaluate(rg_[m2], EE[m2], 's')
    keys = ('floor', 'bin', 'binP1', 'pointE', 'pointP1', 'noise', 'A0')
    res = {k: np.zeros(len(sel)) for k in keys}
    for j, i in enumerate(sel):
        a0 = rr[(tag[:, 0] == j) & (tag[:, 1] == 0)][0]
        a1 = rr[(tag[:, 0] == j) & (tag[:, 1] == 1)][0]
        mJ = (tag[:, 0] == j) & (tag[:, 1] == 2)
        mB = (tag[:, 0] == j) & (tag[:, 1] == 3)
        aJ, uJ = rr[mJ], U[mJ]
        aB, uB = rr[mB], U[mB]
        f = fac[i]
        res['A0'][j] = a0 * f
        res['noise'][j] = abs(a0 - a1) / np.sqrt(2.0) * f
        res['floor'][j] = np.abs(aJ).mean() * f
        res['bin'][j] = np.abs(aJ - aB.mean()).mean() * f
        cB = _p1_fit(uB, aB)
        res['binP1'][j] = np.abs(aJ - (cB[0] + uJ @ cB[1:])).mean() * f
        res['pointE'][j] = np.abs(aJ - _loo_mean(aJ)).mean() * f
        res['pointP1'][j] = np.abs(aJ - _loo_p1(uJ, aJ)).mean() * f
    E_s, x_s, reg_s = E[sel], x[sel], reg_all[sel]
    raw = dict(rawJ=np.array([rr[(tag[:, 0] == j) & (tag[:, 1] == 2)] for j in range(len(sel))]),
               rawuJ=np.array([U[(tag[:, 0] == j) & (tag[:, 1] == 2)] for j in range(len(sel))]),
               rawxJ=np.array([X[(tag[:, 0] == j) & (tag[:, 1] == 2)] for j in range(len(sel))]),
               rawxB=np.array([X[(tag[:, 0] == j) & (tag[:, 1] == 3)] for j in range(len(sel))]),
               rawB=np.array([rr[(tag[:, 0] == j) & (tag[:, 1] == 3)] for j in range(len(sel))]),
               rawuB=np.array([U[(tag[:, 0] == j) & (tag[:, 1] == 3)] for j in range(len(sel))]),
               rawA=np.array([rr[(tag[:, 0] == j) & (tag[:, 1] <= 1)] for j in range(len(sel))]),
               rawQJ=np.array([qq[(tag[:, 0] == j) & (tag[:, 1] == 2)] for j in range(len(sel))]))
    if GE is not None:
        raw.update(rawG=np.array([rr[(tag[:, 0] == j) & (tag[:, 1] == 4)] for j in range(len(sel))]),
                   rawuG=np.array([U[(tag[:, 0] == j) & (tag[:, 1] == 4)] for j in range(len(sel))]),
                   rawxG=np.array([X[(tag[:, 0] == j) & (tag[:, 1] == 4)] for j in range(len(sel))]),
                   rawEG=np.array([EE[(tag[:, 0] == j) & (tag[:, 1] == 4)] for j in range(len(sel))]),
                   rawQG=np.array([qq[(tag[:, 0] == j) & (tag[:, 1] == 4)] for j in range(len(sel))]))
    rad = np.hypot(x_s[:, 0], x_s[:, 1])
    np.savez(out, E=E_s, x=x_s, reg=reg_s, rad=rad, fac=fac[sel], **res, **raw,
             opt=np.array([n0, K, Mf]))
    tot = res['floor'].sum()
    print('defect split: %d states, K %d, M %d' % (len(sel), K, Mf))
    print('  %-8s' % 'set' + ''.join('%9s' % k for k in ('floor', 'bin', 'binP1', 'pointE', 'pointP1', 'noise')))
    groups = [('all', np.ones(len(sel), bool))]
    for nm_z, z in (('fuel', rad < 0.4096), ('mod', rad >= 0.4096)):
        for lo, hi in ((0, 1), (1, 1e3), (1e3, 1e5), (1e5, 2e7)):
            groups.append(('%s %g-%g' % (nm_z, lo, hi), z & (E_s >= lo) & (E_s < hi)))
    for nm, s in groups:
        if s.sum() == 0:
            continue
        fl = res['floor'][s].sum()
        print('  %-18s n %3d  share %.3f  ' % (nm, s.sum(), fl / tot) +
              ''.join('%9.3f' % (res[k][s].sum() / fl) for k in ('floor', 'bin', 'binP1', 'pointE', 'pointP1', 'noise')),
              flush=True)
    raise SystemExit(0)


rmc.backward_residual_s = _wrap
sys.argv = [sys.argv[0].replace('defect_split', 'field_lab')] + rest
sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent))
import field_lab  # noqa: E402
field_lab.main()
