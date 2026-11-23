"""Paired-orientation bound for T2: on band rays traced with dead zones at both
ends, the scored chord's integrals of S|psi(+u) - ref| + S|psi(-u) - ref|
(T2's sampled weight from the two orientations separately) against
S|psi(+u) + psi(-u) - 2 ref| (paired before emission, equal-kernel limit:
the most a paired emission can cancel). Per material, tags s and f.

    python pair_diag.py WORK R N_RAYS N_SAMPLE
"""
import json
import sys

import h5py
import numpy as np

import band_field as bfm
import cancellation as canc
import fine_lifts as fl
import long_ray as lrm
import pipeline


def main():
    work, R, NR, NS = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    import openmc.lib.rmc as rmc
    w, files0, _ = fl.fine_lift_files(work, bfm.FINE)
    files = bfm.band_files(files0, 128, 16)
    with h5py.File(files['field']) as f:
        k = float(f.attrs['k_mg'])
    d = bfm.band_work(files0, 128, 16)
    with pipeline.ce_session(w.model, w.mesh, d / 'session_pair'):
        rmc.field_load(files['field'], files['lifts'], files['volumes'])
        ctx = bfm.setup(rmc, files, 128, 16)
        rep = canc.Representation(rmc, files, w.mesh)
        lr = lrm.LongRayResidual(rmc, rep, files, files0, ctx, 128, 16)
        phi = lr.Phi_F / lr.V[:, None]
        rows = []
        for i in range(R):
            rmc.band_pair_diag(True)
            rmc.band_ray_t2(NR, 1, phi, k=k, n_sample=NS, seed=4242 + 7919 * i)
            a = rmc.band_pair_diag(None)
            rmc.band_pair_diag(False)
            p2, _, inf = rmc.band_ray_t2(NR, 4000, phi, k=k, n_sample=NS, seed=4242 + 7919 * i)
            C = 4 * np.pi * lr.vbox / (200.0 * NR)
            rows.append(dict(acc=a.tolist(), s_abs=inf['s_T2_abs'], s_sum=inf['s_T2_sum'], pred_abs=C * a[:, 0].sum() / 2))
            tot = a.sum(0)
            print(i, 'pair/sep s', round(tot[1] / tot[0], 4), 'f', round(tot[3] / tot[2], 4),
                  'per mat s', np.round(a[:, 1] / np.maximum(a[:, 0], 1e-300), 3).tolist(),
                  'share s', np.round(a[:, 0] / tot[0], 3).tolist(), 'sampled abs', round(inf['s_T2_abs'], 3), 'pred', round(rows[-1]['pred_abs'], 3), flush=True)
        A = np.array([r['acc'] for r in rows])
        tot = A.sum(1)
        res = dict(pair_over_sep_s=float(tot[:, 1].sum() / tot[:, 0].sum()),
                   pair_over_sep_f=float(tot[:, 3].sum() / tot[:, 2].sum()),
                   per_mat_s=(A[:, :, 1].sum(0) / np.maximum(A[:, :, 0].sum(0), 1e-300)).tolist(),
                   share_s=(A[:, :, 0].sum(0) / tot[:, 0].sum()).tolist(),
                   rep_sd=float(np.std(tot[:, 1] / tot[:, 0], ddof=1) / np.sqrt(R)),
                   mats=[str(m) for m in lr.tables.mats], rows=rows)
        print('RESULT', json.dumps({k_: v for k_, v in res.items() if k_ != 'rows'}))
        json.dump(res, open('/home/claude/vwork/bandruns/pair_diag.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
