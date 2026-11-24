"""Balance importance of the multigroup field by random-ray sweeps.

The residual iteration's eigenvalue estimator sums the bank's one-collision
balance score x = (nu Sigma_f - k Sigma_a) / Sigma_t over all flights. The
expected total score of a neutron emitted isotropically in region r and
group g, through itself and all its descendants (fission divided by k), is
the multigroup adjoint flux of the problem

    phi_dag = T ( S^T phi_dag + F^T phi_dag / k + s_dag ),   s_dag = nu Sigma_f - k Sigma_a,

with T the flat-source transport operator (self-adjoint in the volume inner
product, so the forward sweep serves the adjoint), S and F the MG scattering
and fission matrices. At the balance k the operator is singular along the
fundamental adjoint, and s_dag is orthogonal to the fundamental flux, so the
system is consistent; the solution is fixed up to a multiple of the
fundamental adjoint, chosen so that the field's own emission has zero
importance. T is applied by random-ray sweeps on a FIXED set of rays (one
seed), so it is a deterministic linear operator and GMRES applies.

Output: h[R, G] (field group order, ascending energy) in npz, with the cost.
"""
import argparse
import json
import time
from pathlib import Path

import h5py
import numpy as np

import band_field as bfm
import fine_lifts as fl
import mg_consistent as mc
import pipeline


def mg_data(ctx, mgxs):
    import openmc
    lib = openmc.MGXSLibrary.from_hdf5(str(mgxs))
    by_name = {x.name: x for x in lib.xsdatas}
    G = len(ctx['edges']) - 1
    n = len(ctx['mats'])
    st, ab, nsf, chi = (np.zeros((n, G)) for _ in range(4))
    S = np.zeros((n, G, G))          # S[m, g_in, g_out], multiplicity included
    for i, mid in ctx['mats'].items():
        x = next((v for k, v in by_name.items() if k.endswith(f'_{mid}')), None)
        if x is None:
            continue
        st[i] = np.asarray(x.total[0])[::-1]
        ab[i] = np.asarray(x.absorption[0])[::-1]
        sm = np.asarray(x.scatter_matrix[0])[..., 0]
        mult = np.asarray(x.multiplicity_matrix[0]) if x.multiplicity_matrix[0] is not None else 1.0
        S[i] = (sm * mult)[::-1, ::-1]
        if x.nu_fission[0] is not None:
            nsf[i] = np.asarray(x.nu_fission[0])[::-1]
            chi[i] = np.asarray(x.chi[0])[::-1]
    return st, ab, nsf, chi, S


def solve(work, bins, b, m, out, rays=400, seed=7, tol=1e-6, maxiter=200, verbose=True):
    from scipy.sparse.linalg import LinearOperator, gmres
    w, files, k_mg = fl.fine_lift_files(work, bins)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with pipeline.ce_session(w.model, w.mesh, out / 'session'):
        import openmc.lib.rmc as rmc
        rmc.field_load(files['field'], files['lifts'], files['volumes'])
        ctx = bfm.setup(rmc, files, b, m)
        mc.mg_library(rmc, ctx, files['mgxs'])
        rm = ctx['region_mat']
        with h5py.File(files['volumes']) as f:
            V = f['V_A'][()]
        G = len(ctx['edges']) - 1
        R = len(V)
        st, ab, nsf, chi, S = mg_data(ctx, files['mgxs'])
        mm = np.maximum(rm, 0)
        with h5py.File(files['field']) as f:
            phiF = f['regions/phi'][()].reshape(R, G)
            QF = (f['regions/Q_s'][()] + f['regions/Q_f'][()]).reshape(R, G)
        # balance k of the field's MG flux; the adjoint source is orthogonal
        # to that flux
        P = (V[:, None] * nsf[mm] * phiF).sum()
        L = (V[:, None] * ab[mm] * phiF).sum()
        k = P / L
        sdag = nsf[mm] - k * ab[mm]
        n_mv = [0]
        t_mv = [0.0]

        def T(q):
            t1 = time.time()
            Phi, _ = rmc.band_sweep(rays, dead=40.0, active=200.0, seed=seed, slot=1, source=q.reshape(R, G))
            n_mv[0] += 1
            t_mv[0] += time.time() - t1
            return (Phi / V[:, None]).ravel()

        def coll_T(h):              # S^T h + F^T h / k (transposed collision), per region
            H = h.reshape(R, G)
            out_ = np.einsum('rio,ro->ri', S[mm], H)
            out_ += nsf[mm] * np.einsum('ro,ro->r', chi[mm], H)[:, None] / k
            return out_

        A = LinearOperator((R * G, R * G), matvec=lambda h: h - T(coll_T(h)))
        rhs = T(sdag)
        it = [0]

        def cb(rn):
            it[0] += 1
            if verbose and it[0] % 10 == 0:
                print(f'  gmres {it[0]}  residual {rn:.2e}', flush=True)
        h, info = gmres(A, rhs, rtol=tol, restart=60, maxiter=maxiter, callback=cb, callback_type='pr_norm')
        H = h.reshape(R, G)
        # fix the free multiple of the fundamental adjoint: the field's own
        # emission (per unit volume times V) has zero importance; the
        # fundamental adjoint is approximated by the importance of fission
        # production (nu Sigma_f phi weighting) through one power step
        res = np.linalg.norm(A.matvec(h) - rhs) / np.linalg.norm(rhs)
        # fundamental adjoint by power iteration on the same operator
        a = np.ones(R * G)
        for _ in range(60):
            a = T(coll_T(a))
            a /= np.abs(a).max()
        num = (V[:, None] * QF * H).sum()
        den = (V[:, None] * QF * a.reshape(R, G)).sum()
        H = H - (num / den) * a.reshape(R, G)
        np.savez(out / 'importance.npz', h=H, k=k, edges=np.array(ctx['edges']), V=V, region_mat=rm,
                 fund=a.reshape(R, G))
        info_d = dict(k=float(k), gmres_info=int(info), iterations=it[0], matvecs=n_mv[0],
                      t_matvec=t_mv[0], t_total=time.time() - t0, rays=rays, rel_residual=float(res))
        (out / 'importance.json').write_text(json.dumps(info_d, indent=1))
        return H, info_d


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--work', required=True)
    ap.add_argument('--fine-lifts', type=int, nargs='+', default=[200, 200, 200, 200, 200, 4000, 800, 200])
    ap.add_argument('--band-field', default='128x16')
    ap.add_argument('--out', required=True)
    ap.add_argument('--rays', type=int, default=400)
    a = ap.parse_args()
    b, m = map(int, a.band_field.split('x'))
    H, info = solve(a.work, a.fine_lifts, b, m, a.out, a.rays)
    print(json.dumps(info))
    print('importance by group (fuel mean, graphite mean):')
    import numpy as _np
    d = _np.load(Path(a.out) / 'importance.npz')
    rm = d['region_mat']
    print(_np.round(H[rm == 0].mean(0), 4))
    print(_np.round(H[rm == 1].mean(0), 4))


if __name__ == '__main__':
    main()
