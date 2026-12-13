"""Low-order generalized adjoint of a ratio response on fixed random rays,
forward and backward on the same rays, with its P1 angular moment (patch 0097).

The variational estimator of the production iteration (stage8 --vr-adjoint)
needs a trial importance u on emission states z = (x, Omega, E) for the
linear response of the capture-to-production ratio,

    Z = C - R P,   C the capture in the fuel, P the nu-fission production,

whose source per unit flux is s_dag = Sigma_c 1_fuel - R nu Sigma_f, with R
the low-order ratio, so that <s_dag, phi> = 0 for the forward flux phi of the
same operator. With T the flat-source transport of fixed rays (flux per unit
volume of an isotropic source per unit volume, angle-integrated), the
emission importance H[r, g] solves

    H = T ( s_dag + S^T H + F^T H / k ),

singular along the fundamental adjoint, which is removed by requiring that
the frozen field's emission Q_0 = Q_s + Q_f have zero importance,
<H, Q_0> = 0 (then the amplitude part (a_n - b_n) Q_0 of the residual has zero
importance as well). The angular importance of an emission in direction
Omega is the characteristic integral of the total adjoint source
q_dag = s_dag + S^T H + F^T H / k downstream of x, which equals 4 pi times
the forward angular flux of the source q_dag at x in direction -Omega; its
P1 part is therefore

    u(x, Omega, g) ~ H[r, g] + u1[r, g] . Omega,   u1 = -3 J / V,

J the region-integrated current of the forward sweep of q_dag. The same
fixed rays carry the forward eigenvalue sweep (phi, k on these rays), the
GMRES adjoint and the final current sweep.

Output npz: U [R, G, 4] (H, u1x, u1y, u1z), edges (ascending energy), R
(ratio), k, phi, H, J, fundamental adjoint, timing.
"""
import json
import math
import time

import h5py
import numpy as np


def field_data(path):
    with h5py.File(path) as f:
        G = int(f.attrs['n_groups'])
        edges = f['group_edges'][()]
        mid = f['materials/material_id'][()]
        nm = len(mid)
        st = f['materials/sigma_t'][()].reshape(nm, G)
        ss = f['materials/sigma_s'][()].reshape(nm, G, G)
        nsf = f['materials/nu_sigma_f'][()].reshape(nm, G)
        sf = f['materials/sigma_f'][()].reshape(nm, G)
        chi = f['materials/chi'][()].reshape(nm, G)
        rmid = f['regions/material_id'][()]
        V = f['regions/volume_rr'][()]
        R = len(V)
        phi = f['regions/phi'][()].reshape(R, G)
        Qs = f['regions/Q_s'][()].reshape(R, G)
        Qf = f['regions/Q_f'][()].reshape(R, G)
        k_mg = float(f.attrs['k_mg'])
        lo, hi = f['domain_lower_left'][()], f['domain_upper_right'][()]
    id2i = {int(m): i for i, m in enumerate(mid)}
    rm = np.array([id2i.get(int(x), -1) for x in rmid])
    # orientation of sigma_s: the one that reproduces the field's Q_s from phi
    e0 = np.einsum('rio,ri->ro', ss[np.maximum(rm, 0)], phi)
    e1 = np.einsum('roi,ri->ro', ss[np.maximum(rm, 0)], phi)
    if np.linalg.norm(e1 - Qs) < np.linalg.norm(e0 - Qs):
        ss = np.swapaxes(ss, 1, 2)          # now ss[m, g_in, g_out]
    ab = st - ss.sum(2)
    sc = ab - sf
    return dict(G=G, edges=edges, st=st, ss=ss, nsf=nsf, sf=sf, chi=chi, ab=ab, sc=sc, mid=mid,
                rm=rm, V=V, R=R, phi=phi, Qs=Qs, Qf=Qf, k_mg=k_mg, lo=lo, hi=hi,
                fissile=np.array([np.any(nsf[i] > 0) for i in range(nm)]))


class Rays:
    """Fixed random rays (uniform start in the box, isotropic, reflected), traced
    once; segments split at the dead length; lockstep arrays [N, S]."""

    def __init__(self, rmc, lo, hi, n_rays, dead, active, seed, max_seg=60000):
        rng = np.random.default_rng(seed)
        total = dead + active
        regs, lens, dirs, act = [], [], [], []
        S = 0
        for i in range(n_rays):
            x = lo + (hi - lo) * rng.random(3)
            mu = 2 * rng.random() - 1
            ph = 2 * math.pi * rng.random()
            st = math.sqrt(max(0.0, 1 - mu * mu))
            u = np.array([st * math.cos(ph), st * math.sin(ph), mu])
            t = rmc.trace_dir(x, u, max_seg)
            l = t['length'].copy()
            c = np.cumsum(l)
            n = int(np.searchsorted(c, total, side='left')) + 1
            n = min(n, len(l))
            l, rg, d = l[:n], t['region'][:n].copy(), t['direction'][:n].copy()
            c = np.cumsum(l)
            if c[-1] > total:
                l[-1] -= c[-1] - total
            # split the segment that crosses the dead length
            c0 = np.concatenate([[0.0], np.cumsum(l)[:-1]])
            j = int(np.searchsorted(c0 + l, dead, side='right'))
            if j < n and c0[j] < dead < c0[j] + l[j]:
                l1 = dead - c0[j]
                l = np.insert(l, j + 1, l[j] - l1)
                l[j] = l1
                rg = np.insert(rg, j + 1, rg[j])
                d = np.insert(d, j + 1, d[j], axis=0)
            c0 = np.concatenate([[0.0], np.cumsum(l)[:-1]])
            a = c0 >= dead - 1e-12
            regs.append(rg); lens.append(l); dirs.append(d); act.append(a)
            S = max(S, len(l))
        N = n_rays
        self.reg = np.full((N, S), -1, np.int64)
        self.len = np.zeros((N, S))
        self.dir = np.zeros((N, S, 3))
        self.act = np.zeros((N, S), bool)
        for i in range(N):
            n = len(lens[i])
            self.reg[i, :n], self.len[i, :n], self.dir[i, :n], self.act[i, :n] = regs[i], lens[i], dirs[i], act[i]
        self.N, self.S, self.active = N, S, active
        self.vbox = float(np.prod(hi - lo))
        self.n_seg = int(sum(len(x) for x in lens))


def sweep(rays, d, q, current=False):
    """Region-integrated scalar flux Phi [R, G] (and current J [R, G, 3]) of
    the isotropic source q [R, G] (per unit volume, angle-integrated): the
    transient part tallied on the rays, the local part in closed form."""
    R, G = d['R'], d['G']
    st = d['st']
    rm = d['rm']
    Phi = np.zeros((R, G))
    J = np.zeros((R, G, 3)) if current else None
    psi = np.zeros((rays.N, G))
    qa = q / (4 * math.pi)
    for s in range(rays.S):
        r = rays.reg[:, s]
        ok = (r >= 0) & (rays.len[:, s] > 0)
        if not ok.any():
            continue
        rr = r[ok]
        sg = st[rm[rr]]
        l = rays.len[ok, s][:, None]
        qs = qa[rr] / sg
        e = np.exp(-sg * l)
        p = psi[ok]
        tr = (p - qs) * (-np.expm1(-sg * l)) / sg
        psi[ok] = qs + (p - qs) * e
        a = rays.act[ok, s]
        if a.any():
            np.add.at(Phi, rr[a], tr[a])
            if current:
                np.add.at(J, rr[a], tr[a][:, :, None] * rays.dir[ok, s][a][:, None, :])
    scale = 4 * math.pi * rays.vbox / (rays.N * rays.active)
    Phi *= scale
    Phi += d['V'][:, None] * q / st[rm]
    if current:
        J *= scale
    return Phi, J


def build(rmc, field_path, out, n_rays=600, dead=40.0, active=200.0, seed=20261209, tol=1e-7,
          maxiter=300, fuel_only=True, verbose=True):
    from scipy.sparse.linalg import LinearOperator, gmres
    t0 = time.time()
    d = field_data(field_path)
    R, G, V, rm = d['R'], d['G'], d['V'], d['rm']
    rays = Rays(rmc, d['lo'], d['hi'], n_rays, dead, active, seed)
    t_trace = time.time() - t0
    if verbose:
        print(f'vr_adjoint: {rays.N} rays, {rays.n_seg} segments, traced in {t_trace:.1f} s', flush=True)
    st, ss, nsf, chi = d['st'], d['ss'], d['nsf'], d['chi']
    mm = rm

    def T(q):
        return sweep(rays, d, q)[0] / V[:, None]

    def coll(phi, k):               # forward emission S phi + chi nuSf phi / k, per region
        e = np.einsum('rio,ri->ro', ss[mm], phi)
        e += chi[mm] * (nsf[mm] * phi).sum(1, keepdims=True) / k
        return e

    def coll_T(H, k):               # transposed: S^T H + nuSf (chi . H) / k
        e = np.einsum('rio,ro->ri', ss[mm], H)
        e += nsf[mm] * (chi[mm] * H).sum(1, keepdims=True) / k
        return e

    # forward eigenvalue on the same rays (power iteration from the field's flux)
    phi = d['phi'].copy()
    k = d['k_mg']
    t1 = time.time()
    for it in range(200):
        Pold = (V[:, None] * nsf[mm] * phi).sum()
        phi_new = T(coll(phi, k))
        P = (V[:, None] * nsf[mm] * phi_new).sum()
        k_new = k * P / Pold
        dk = abs(k_new - k)
        phi, k = phi_new / (P / Pold), k_new
        if it > 5 and dk < 1e-9:
            break
    t_fwd = time.time() - t1
    if verbose:
        print(f'vr_adjoint: forward k on the rays {k:.6f} (field k_mg {d["k_mg"]:.6f}), {it + 1} sweeps, '
              f'{t_fwd:.1f} s', flush=True)
    fuel = d['fissile'][mm] if fuel_only else np.ones(R, bool)
    C = (V[:, None] * d['sc'][mm] * phi * fuel[:, None]).sum()
    Pp = (V[:, None] * nsf[mm] * phi).sum()
    Rr = C / Pp
    sdag = d['sc'][mm] * fuel[:, None] - Rr * nsf[mm]
    orth = (V[:, None] * sdag * phi).sum() / (V[:, None] * np.abs(sdag) * phi).sum()

    n_mv = [0]

    def mv(h):
        n_mv[0] += 1
        H = h.reshape(R, G)
        return (H - T(coll_T(H, k))).ravel()
    A = LinearOperator((R * G, R * G), matvec=mv)
    rhs = T(sdag).ravel()
    it_ = [0]

    def cb(rn):
        it_[0] += 1
        if verbose and it_[0] % 20 == 0:
            print(f'  gmres {it_[0]}  residual {rn:.2e}', flush=True)
    t2 = time.time()
    h, info = gmres(A, rhs, rtol=tol, restart=80, maxiter=maxiter, callback=cb, callback_type='pr_norm')
    H = h.reshape(R, G)
    res = float(np.linalg.norm(mv(h) - rhs) / np.linalg.norm(rhs))
    # fundamental adjoint by power iteration on the same operator
    a = np.ones((R, G))
    for _ in range(120):
        a = T(coll_T(a, k))
        a /= np.abs(a).max()
    Q0 = V[:, None] * (d['Qs'] + d['Qf'])
    c = (Q0 * H).sum() / (Q0 * a).sum()
    H = H - c * a
    qdag = sdag + coll_T(H, k)
    Phi_q, J = sweep(rays, d, qdag, current=True)
    H_chk = Phi_q / V[:, None]
    u1 = -3.0 * J / V[:, None, None]
    U = np.concatenate([H[:, :, None], u1], axis=2)
    t_adj = time.time() - t2
    info_d = dict(rays=n_rays, dead=dead, active=active, segments=rays.n_seg, k_rays=float(k),
                  k_field=d['k_mg'], R=float(Rr), orth=float(orth), gmres_info=int(info),
                  gmres_iterations=it_[0], matvecs=n_mv[0], rel_residual=res,
                  H_consistency=float(np.abs(H_chk - H).max() / np.abs(H).max()),
                  fund_shift=float(c), field_emission_importance=float((Q0 * H).sum()),
                  t_trace=t_trace, t_forward=t_fwd, t_adjoint=t_adj, t_total=time.time() - t0,
                  u1_over_H=float(np.sqrt((u1 ** 2).sum(2)).mean() / np.abs(H).mean()))
    np.savez(out, U=U, edges=d['edges'], R=Rr, k=k, phi=phi, H=H, J=J, fund=a, sdag=sdag,
             region_mat=rm, V=V, info=json.dumps(info_d))
    if verbose:
        print('vr_adjoint:', json.dumps(info_d), flush=True)
    return U, info_d


def table_value(U, reg, g, u):
    """u(z) = H + u1 . Omega of a population (reg < 0: 0)."""
    r = np.maximum(reg, 0)
    t = U[r, g]
    v = t[:, 0] + (t[:, 1:] * u).sum(1)
    v[reg < 0] = 0.0
    return v
