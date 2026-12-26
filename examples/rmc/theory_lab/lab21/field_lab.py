"""lab21: which stored field is best suited to residual sampling?

The angular slab of rmc_lab (v2 physics: stationary-target elastic kinematics on a fine lethargy grid,
SLBW U-238 resonances, slab direction bins, exact flat-source collision probabilities with reflection)
is used as the continuous-energy truth on a spatial mesh finer than the field's regions, as production's
continuous geometry is finer than its source regions.

A field is a stored emission in a representation V: per field region, per fine energy bin (production's
lifts on sub-bins), a few spatial functions within the region and a few Legendre moments in mu. Three
ways of choosing the field inside the same V are compared:

  low order       production's: the multigroup low-order solution, lifted by the exact energy shape per
                  region, isotropic (rmc_lab.angular.LowOrderAng), plus optional P1 per region;
  oracle          the projection of the exact emission on V;
  self-consistent the field Q* in V whose own continuous-energy image it reproduces as closely as V allows,
                  found by one sweep down in energy (no upscatter): at every energy bin e, with the higher
                  energies fixed, Q*_e minimizes a norm of r_e = q_e + (B Q*)_e - Q*_e, the residual itself.
                  The norm is L2 (the Galerkin field), weighted L1 (|r|, the injected weight), or L1
                  weighted by sqrt(M) (the variance of an optimally proposed residual estimator), M the
                  second-moment importance of the responses: the goal-oriented field.

For each field: the injected weight |r|_1 against the emission, its split by material and energy range,
and the variance law of rmc_lab.theory for several depletion responses (FOM0: analog over residual
figure of merit with states drawn in proportion to |r|, residual particles followed to absorption).

    PYTHONPATH=.. python3 field_lab.py [out.json]
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))   # theory_lab
from rmc_lab.angular import AngularSlab, LowOrderAng, Grid2, Spec2, CASMO8   # noqa: E402

CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), '_cache')


# ------------------------------------------------------------------------------------- the truth
def build_lab(n_fuel=12, n_mod=40, Nm=12, thermal_du=0.01, cache=True):
    g = Grid2(segments=((1.0e5, 0.05), (300.0, 0.02), (0.625, thermal_du), (1.0e-5, 0.05)))
    sp = Spec2('g30fine', fuel_half=0.2048, mod_half=3.28, n_fuel=n_fuel, n_mod=n_mod)
    L = AngularSlab(sp, Nm=Nm, grid=g)
    tag = f'lab_{n_fuel}_{n_mod}_{Nm}_{thermal_du}'
    path = os.path.join(CACHE, tag + '.npz')
    if cache and os.path.exists(path):
        z = np.load(path)
        q, Q, C, H, g_, M, nu = (z[k] for k in ('q', 'Q', 'C', 'H', 'g', 'M', 'nu'))
        L.q, L.k_inf = q, float(z['kinf'])
        names = list(z['names'])
        RATIO = float(z['RATIO'])
    else:
        q, kinf = L.fission_source()
        Q, C = L.forward(q)
        resp = L.responses()
        st = L.sig_t
        fuel = np.zeros(L.Nc, bool)
        fuel[L.fuel] = True
        iso = lambda a: np.repeat(a[:, :, None], L.Nm, axis=2)
        R_C = float((C * resp['U238 capture, fuel']).sum())
        R_P = float((C * resp['nu-fission (production)']).sum())
        RATIO = R_C / R_P
        inner = np.zeros(L.Nc, bool)
        inner[L.fuel[0]] = True
        thermal = (L.grid.E < 0.625)[None, :]
        H = np.array([
            (resp['U238 capture, fuel'] - RATIO * resp['nu-fission (production)']) / R_P,   # ratio
            resp['U238 capture, rim cell'],                                                  # regional
            iso(L.Sc['U238'] / st * inner[:, None]),                                         # regional
            iso(L.Sf['U235'] / st * fuel[:, None]),                                          # fission
            resp['trace 1.06 eV absorber'],                                                  # Pu-240-like
            iso((1.0 / st) * fuel[:, None] * thermal),                                       # thermal flux
        ])
        names = ['capture per production', 'U238 capture, rim cell', 'U238 capture, centre cell',
                 'U235 fission, fuel', 'trace 1.06 eV absorber', 'thermal flux, fuel']
        g_, Kg = L.adjoint(H)
        M, _ = L.adjoint(H * H + 2 * H * Kg)
        nu, _ = L.adjoint(np.ones_like(H[:1]))
        nu = nu[0]
        if cache:
            os.makedirs(CACHE, exist_ok=True)
            np.savez(path, q=q, Q=Q, C=C, H=H, g=g_, M=M, nu=nu, kinf=kinf, names=np.array(names), RATIO=RATIO)
    return dict(L=L, q=q, Q=Q, C=C, H=H, g=g_, M=M, nu=nu, names=names, RATIO=RATIO)


# ------------------------------------------------------------------------------- representations
def regions(L, nrf, nrm):
    """Field regions: contiguous groups of cells, nrf in the fuel and nrm in the moderator."""
    nf, nm = len(L.fuel), len(L.mod)
    rf = (np.arange(nf) * nrf) // nf
    rm = nrf + (np.arange(nm) * nrm) // nm
    return np.concatenate([rf, rm])


def basis(L, reg, sp_order=0, ang_order=0):
    """Basis of V for one energy bin: array (ndof, Nc, Nm) of cell-integrated emissions.
    Per region: densities 1, (x - xbar), ... up to sp_order in space, times Legendre P0..P_ang in mu."""
    Nc, Nm = L.Nc, L.Nm
    mu = L.mu
    P = np.polynomial.legendre.legvander(mu, max(ang_order, 0))          # (Nm, ang+1)
    out = []
    for R in np.unique(reg):
        cells = np.nonzero(reg == R)[0]
        xb = (L.x_mid[cells] * L.V[cells]).sum() / L.V[cells].sum()
        h = L.x_edges[cells[-1] + 1] - L.x_edges[cells[0]]
        for p in range(sp_order + 1):
            if p >= len(cells):
                break
            s = np.zeros(Nc)
            s[cells] = L.V[cells] * ((L.x_mid[cells] - xb) / h) ** p
            for a in range(ang_order + 1):
                out.append(s[:, None] * P[None, :, a] / Nm)
    return np.array(out)


# ---------------------------------------------------------------------------- the marching fits
def _irls(A, b, w, iters=30, eps=1e-12):
    """min_theta sum w |b - A theta| by iteratively reweighted least squares (A: (n, d))."""
    sw = np.sqrt(w)
    th = np.linalg.lstsq(A * sw[:, None], b * sw, rcond=None)[0]
    for _ in range(iters):
        res = np.abs(b - A @ th)
        delta = 1e-6 * max(res.max(), 1e-300)
        ww = w / np.maximum(res, delta)
        s2 = np.sqrt(ww)
        th_new = np.linalg.lstsq(A * s2[:, None], b * s2, rcond=None)[0]
        if np.abs(th_new - th).max() <= 1e-10 * max(np.abs(th).max(), 1e-300):
            th = th_new
            break
        th = th_new
    return th


def march(lab, Phi, norm='L2', weight=None, target=None, iters=30):
    """The self-consistent field in V by one sweep down in energy.

    norm 'L2'  : weighted least squares of r_e (weights 1/V: the L2 norm of the density);
         'L1'  : weighted L1 of r_e (weights `weight`, default 1);
         'proj': projection of `target` (e.g. the exact emission) on V, weights 1/V (oracle).
    Returns the field Q (Nc, Ne, Nm)."""
    L, q = lab['L'], lab['q']
    n = L.grid.n
    Nc, Nm = L.Nc, L.Nm
    nd = Phi.shape[0]
    Q = np.zeros_like(q)
    acc = q.copy()
    wl2 = np.repeat((1.0 / L.V)[:, None], Nm, axis=1).ravel()
    for e in range(n):
        if norm == 'proj':
            A = Phi.reshape(nd, -1).T
            b = target[:, e, :].ravel()
            th = np.linalg.lstsq(A * np.sqrt(wl2)[:, None], b * np.sqrt(wl2), rcond=None)[0]
        else:
            SPhi = L._self_fwd(L._coll_e(Phi, e), e)                          # (nd, Nc, Nm)
            A = (Phi - SPhi).reshape(nd, -1).T                                 # r_e = acc_e - A theta
            b = acc[:, e, :].ravel()
            if norm == 'L2':
                th = np.linalg.lstsq(A * np.sqrt(wl2)[:, None], b * np.sqrt(wl2), rcond=None)[0]
            elif norm == 'L1':
                w = np.ones_like(b) if weight is None else weight[:, e, :].ravel()
                th = _irls(A, b, np.maximum(w, 1e-30 * max(w.max(), 1e-300)), iters=iters)
            else:
                raise ValueError(norm)
        Qe = np.tensordot(th, Phi, axes=1)
        Q[:, e, :] = Qe
        Ce = L._coll_e(Qe, e)
        for k in L.kernels:
            Z = L._emit(k, Ce, e)
            hi = min(e + k['W'], n)
            acc[k['cells'], e + 1:hi, :] += Z[:, :hi - e - 1, :]
    return Q


# --------------------------------------------------------------------------------------- metrics
def _blocks(L):
    gi = L.grid.group_index(CASMO8)
    mat = np.zeros(L.Nc, int)
    mat[L.mod] = 1
    return mat, gi


def evaluate(lab, Q0, label=''):
    L, q, Q, g, M, nu = lab['L'], lab['q'], lab['Q'], lab['g'], lab['M'], lab['nu']
    r = q + L.apply_B(Q0) - Q0
    nr = float(np.abs(r).sum())
    nQ = float(Q.sum())
    mat, gi = _blocks(L)
    a = np.abs(r).sum(-1)
    split = {}
    for m, mn in ((0, 'fuel'), (1, 'mod')):
        for gg in range(len(CASMO8) - 1):
            v = float(a[np.ix_(mat == m, gi == gg)].sum() / nr)
            if v > 0.01:
                split[f'{mn} {CASMO8[gg + 1]:g}-{CASMO8[gg]:g}'] = round(v, 3)
    rows = {}
    cA = float((q * nu).sum())
    cR = float((np.abs(r) * nu).sum()) / nr
    for j, name in enumerate(lab['names']):
        R = float((q * g[j]).sum())
        Rn = lab['RATIO'] if j == 0 else abs(R)
        dR = float((r * g[j]).sum())
        vA = (float((q * M[j]).sum()) - R * R) / Rn ** 2
        vR = (nr * float((np.abs(r) * M[j]).sum()) - dR * dR) / Rn ** 2
        sqrtM = np.sqrt(np.maximum(M[j], 0))
        vRo = (float((np.abs(r) * sqrtM).sum()) ** 2 - dR * dR) / Rn ** 2
        rows[name] = dict(fom0=vA * cA / (max(vR, 1e-300) * cR), fom0_opt=vA * cA / (max(vRo, 1e-300) * cR),
                          eps=float((np.abs(r) * np.abs(g[j])).sum()) / Rn)
    return dict(label=label, r_over_Q=nr / nQ, split=split, rows=rows)


def show(res, keys=None):
    rows = res['rows']
    keys = keys or list(rows)
    s = ' '.join(f"{rows[k]['fom0']:8.1f}" for k in keys)
    return f"{res['label']:44s} |r|/Q {res['r_over_Q']:.4f}  FOM0 {s}"


def run(cfg, out=None, verbose=True):
    """cfg: n_fuel, n_mod, Nm, nrf, nrm, combos [(sp, ang)], norms [names], lowonly."""
    t0 = time.time()
    lab = build_lab(cfg.get('n_fuel', 12), cfg.get('n_mod', 40), cfg.get('Nm', 12))
    L = lab['L']
    keys = lab['names']
    Qprod = float((lab['C'].sum(-1) * (L.nu_sig_f / L.sig_t)).sum())
    if verbose:
        print(f"lab: {L.Nc} cells, {L.grid.n} energy bins, {L.Nm} mu bins, k_inf {L.k_inf:.4f}, "
              f"emission per neutron produced {lab['Q'].sum() / Qprod:.1f} ({time.time() - t0:.0f} s)", flush=True)
        print(' ' * 62 + ' '.join(f'{k[:8]:>8s}' for k in keys))
    reg = regions(L, cfg.get('nrf', 4), cfg.get('nrm', 10))
    M = lab['M']
    wmulti = np.sqrt(np.maximum(sum(M[j] / max(M[j].max(), 1e-300) for j in range(M.shape[0])), 0))
    results = []
    lo = LowOrderAng(L, lab['Q'], lab['C'], lab['q'], weighting='P0', regions=reg, lift='region')
    res = evaluate(lab, lo.Q0, f'production low order (P0, region lifts, {len(np.unique(reg))} reg)')
    res['r_per_production'] = float(np.abs(lab['q'] + L.apply_B(lo.Q0) - lo.Q0).sum() / Qprod)
    results.append(res)
    if verbose:
        print(show(res, keys), '| split', res['split'], flush=True)
    norms = cfg.get('norms', ['proj', 'L2', 'L1'])
    for sp, ang in cfg.get('combos', [(0, 0), (0, 1), (1, 0), (1, 1)]):
        Phi = basis(L, reg, sp, ang)
        tagV = f"V[{len(np.unique(reg))} reg, x^{sp}, P{ang}, {Phi.shape[0]} dof/bin]"
        for norm in norms:
            w = wmulti if norm == 'goal' else None
            Q0 = march(lab, Phi, norm='L1' if norm == 'goal' else norm, weight=w, target=lab['Q'])
            res = evaluate(lab, Q0, f'{tagV} {norm}')
            res['r_per_production'] = float(np.abs(lab['q'] + L.apply_B(Q0) - Q0).sum() / Qprod)
            results.append(res)
            if verbose:
                print(show(res, keys), f'({time.time() - t0:.0f} s)', flush=True)
                if norm == norms[-1]:
                    print('    split', res['split'], flush=True)
    if out:
        os.makedirs(os.path.dirname(out) or '.', exist_ok=True)
        json.dump(dict(cfg=cfg, names=keys, results=results), open(out, 'w'), indent=1)
    return results


if __name__ == '__main__':
    cfg = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}
    out = sys.argv[2] if len(sys.argv) > 2 else None
    run(cfg, out)
