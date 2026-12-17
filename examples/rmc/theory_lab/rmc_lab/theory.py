"""Exact variance functionals of analog and residual Monte Carlo on the laboratory.

Notation follows the book (and the project's own notes):
  q      source (fission emission of one generation), normalized to 1
  Q      emission density, Q = q + B Q;  Q0 the field;  r = q + B Q0 - Q0
  h_j    per-collision score of response j (collision estimator)
  a_j0   first-flight importance, a_j0 = P h_j
  g_j    importance, g_j = a_j0 + B^T g_j  (so R_j = <q, g_j> and dR_j = <r, g_j>)
  M_j    second moment of the collision estimator from an emission state
  Gam_j  one-step conditional variance ("carre du champ") of the Doob martingale
         g_j(Z_n) + scores so far, so that the analog transport variance is <Q, Gam_j>

Estimators compared, per source neutron (analog) or per injected residual state (RMC):
  analog:  N Var = <q, M> - R^2  =  [<q, g^2> - R^2] + <Q, Gam>
  RMC (states p ~ |r|, analog continuation, no cancellation):
           N Var = |r|_1 <|r|, M> - dR^2  =  [|r|_1 <|r|, g^2> - dR^2] + |r|_1 <Q_abs, Gam>,
           Q_abs = (I - B)^{-1} |r|
  floor (state importance evaluated exactly, p ~ |r g|): (<|r|, |g|>)^2 - dR^2
  perfect cancellation of the transported correction: |r|_1 <|dQ|, Gam>, dQ = (I-B)^{-1} r
"""
from __future__ import annotations

import numpy as np


def analyze(L, q, Q, C, Q0, resp: dict, n_gen=0, norms=None):
    r = q + L.apply_B(Q0) - Q0
    names = list(resp)
    H = np.array([resp[n] for n in names])                      # (J, Nc, Ne)
    g, Kg = L.adjoint(H)
    M, _ = L.adjoint(H * H + 2 * H * Kg)
    nu, _ = L.adjoint(np.ones_like(H[:1]))
    nu = nu[0]
    Gam = L.pmap(H * H + 2 * H * Kg + L.kmap(g * g)) - g * g
    Gam = np.maximum(Gam, 0.0)
    a0 = L.pmap(H)
    (dQ, _), = [L.forward(r)]
    Qabs, _ = L.forward(np.abs(r))
    nr = np.abs(r).sum()
    nQ = Q.sum()
    out = dict(r=r, g=g, M=M, Gam=Gam, nu=nu, dQ=dQ, Qabs=Qabs, names=names,
               rho_r=nr / nQ, N_em=nQ / q.sum(), norm_r=nr)
    rows = []
    for j, n in enumerate(names):
        R = float((q * g[j]).sum())
        Rn = float(norms[n]) if norms and n in norms else abs(R)
        dR = float((r * g[j]).sum())
        field = float((a0[j] * Q0).sum())
        eps = float((np.abs(r) * np.abs(g[j])).sum()) / Rn
        vA_src = (float((q * g[j] ** 2).sum()) - R * R) / Rn ** 2
        vA_tr = float((Q * Gam[j]).sum()) / Rn ** 2
        vA = (float((q * M[j]).sum()) - R * R) / Rn ** 2
        vR_inj = (nr * float((np.abs(r) * g[j] ** 2).sum()) - dR * dR) / Rn ** 2
        vR_tr = nr * float((Qabs * Gam[j]).sum()) / Rn ** 2
        vR = (nr * float((np.abs(r) * M[j]).sum()) - dR * dR) / Rn ** 2
        floor = eps ** 2 - (dR / Rn) ** 2
        sqrtM = np.sqrt(np.maximum(M[j], 0))
        vR_opt = (float((np.abs(r) * sqrtM).sum()) ** 2 - dR * dR) / Rn ** 2
        vR_pc = nr * float((np.abs(dQ) * Gam[j]).sum()) / Rn ** 2
        cA = float((q * nu).sum())
        cR = float((np.abs(r) * nu).sum()) / nr
        p_opt = np.abs(r) * sqrtM
        cR_opt = float((p_opt * nu).sum() / p_opt.sum())
        rows.append(dict(name=n, R=R, Rn=Rn, field=field, dR=dR, delta=dR / Rn, eps=eps,
                         kappa=eps / max(abs(dR / Rn), 1e-300),
                         theta=eps / (out["rho_r"] * out["N_em"]),
                         vA=vA, vA_src=vA_src, vA_tr=vA_tr, vR=vR, vR_inj=vR_inj, vR_tr=vR_tr,
                         floor=floor, vR_opt=vR_opt, vR_pc=vR_pc, cA=cA, cR=cR, cR_opt=cR_opt,
                         check=(field + dR - R) / Rn,
                         check_var=(vA - vA_src - vA_tr) / max(vA, 1e-300)))
    out["rows"] = rows
    if n_gen:
        out["gen"] = generation_curves(L, r, a0, n_gen)
    return out


def generation_curves(L, r, a0, n_gen):
    """Scores by collision generation of the net residual (B^n r) and of the absolute
    residual (B^n |r|): the net correction is realized in the first few generations,
    while the absolute weight keeps scoring for the whole slowing-down lifetime."""
    rn, an = r.copy(), np.abs(r).copy()
    net, ab, mnet, mab = [], [], [], []
    for n in range(n_gen):
        net.append((a0 * rn[None]).sum(axis=(1, 2)))
        ab.append((a0 * an[None]).sum(axis=(1, 2)))
        mnet.append(np.abs(rn).sum())
        mab.append(an.sum())
        rn = L.apply_B(rn)
        an = L.apply_B(an)
    return dict(net=np.array(net), abs=np.array(ab), mass_net=np.array(mnet),
                mass_abs=np.array(mab))


def fom_ratio(row, c_res, mode="p_abs"):
    """FOM(RMC)/FOM(analog) for one response, with the cost of evaluating the residual
    at one state equal to c_res collisions. mode: p_abs (states ~ |r|), opt (states ~
    |r| sqrt(M)), floor (state importance evaluated exactly), pc (perfect cancellation)."""
    cA = row["cA"]
    if mode == "p_abs":
        v, c = row["vR"], c_res + row["cR"]
    elif mode == "opt":
        v, c = row["vR_opt"], c_res + row["cR_opt"]
    elif mode == "floor":
        v, c = row["floor"], c_res
    elif mode == "pc":
        v, c = row["floor"] + row["vR_pc"], c_res + row["cR"]
    else:
        raise ValueError(mode)
    return (row["vA"] * cA) / (max(v, 1e-300) * max(c, 1e-300))


# ---------------------------------------------------------------------- pairing floors
def _quantile_pairs(order_vals, wp, wm):
    """Monotone (quantile) coupling of two nonnegative measures wp, wm of equal mass
    on points sorted by order_vals. Returns (ip, im, mass) segments."""
    o = np.argsort(order_vals, kind="stable")
    cp = np.cumsum(wp[o])
    cm = np.cumsum(wm[o])
    tot = min(cp[-1], cm[-1])
    cuts = np.unique(np.concatenate([cp[cp < tot], cm[cm < tot], [tot]]))
    lo = np.concatenate([[0.0], cuts[:-1]])
    mid = 0.5 * (lo + cuts)
    ip = o[np.searchsorted(cp, mid, side="right")]
    im = o[np.searchsorted(cm, mid, side="right")]
    return ip, im, cuts - lo


def pairing_floor(r, g, Nc, order="proximity"):
    """Injection variance when residual states are drawn as (+,-) pairs.

    The unpaired estimator draws states from |r| and pays |r|_1 <|r|, g^2> - <r,g>^2.
    A paired estimator draws (z+, z-) from a coupling pi of r+ and r- and scores
    m (g(z+) - g(z-)), plus the unmatched excess drawn on its own. Its variance is
    m^2 E_pi[(dg)^2] - (m E_pi dg)^2 + e^2 E_exc[g^2] - (e E_exc g)^2  (per pair, which
    costs two state evaluations). order="proximity" pairs within each cell by lethargy
    (response-agnostic); order="importance" sorts by g itself (the 1D optimal transport,
    best possible for this one response).
    Returns dict(unpaired, paired, per_eval_ratio).
    """
    rp = np.maximum(r, 0).ravel()
    rm = np.maximum(-r, 0).ravel()
    gg = g.ravel()
    Ne = r.shape[1]
    cell = np.repeat(np.arange(Nc), Ne)
    leth = np.tile(np.arange(Ne), Nc)
    dR = float((r.ravel() * gg).sum())
    nr = rp.sum() + rm.sum()
    unpaired = nr * float(((rp + rm) * gg * gg).sum()) - dR * dR
    segs = []
    if order == "proximity":
        rem_p, rem_m = rp.copy(), rm.copy()
        for c in range(Nc):
            sel = cell == c
            mp, mm = rp[sel].sum(), rm[sel].sum()
            m = min(mp, mm)
            if m <= 0:
                continue
            wp = rp[sel] * (m / mp)
            wm = rm[sel] * (m / mm)
            ip, im, w = _quantile_pairs(leth[sel], wp, wm)
            idx = np.nonzero(sel)[0]
            segs.append((idx[ip], idx[im], w))
            rem_p[sel] -= wp
            rem_m[sel] -= wm
        rem_p = np.maximum(rem_p, 0)
        rem_m = np.maximum(rem_m, 0)
        key = cell * Ne + leth
        mp, mm = rem_p.sum(), rem_m.sum()
        m = min(mp, mm)
        if m > 0:
            wp, wm = rem_p * (m / mp), rem_m * (m / mm)
            segs.append(_quantile_pairs(key.astype(float), wp, wm))
            rem_p -= wp
            rem_m -= wm
        exc = np.maximum(rem_p, 0) - np.maximum(rem_m, 0)
    else:
        mp, mm = rp.sum(), rm.sum()
        m = min(mp, mm)
        wp, wm = rp * (m / mp), rm * (m / mm)
        segs.append(_quantile_pairs(gg, wp, wm))
        exc = rp - wp - (rm - wm)
    ip = np.concatenate([s[0] for s in segs])
    im = np.concatenate([s[1] for s in segs])
    w = np.concatenate([s[2] for s in segs])
    m = w.sum()
    dg = gg[ip] - gg[im]
    var_pair = m * float((w * dg * dg).sum()) - float((w * dg).sum()) ** 2
    e = np.abs(exc).sum()
    var_exc = e * float((np.abs(exc) * gg * gg).sum()) - float((exc * gg).sum()) ** 2 if e > 0 else 0.0
    paired = var_pair + var_exc
    # per state evaluation: unpaired uses 1 state per sample, a pair uses 2 (+1 if excess)
    evals = 2.0 + (1.0 if e > 1e-12 * nr else 0.0)
    return dict(unpaired=unpaired, paired=paired, matched=m / (0.5 * nr),
                gain_per_eval=unpaired / max(paired * evals, 1e-300))
