"""L1 norm of the expectation of T2 (and of T1, T1+T2) as a function of the
emitted state, against the samples' sum |w|: the binned mean over N
repetitions (region x outgoing-energy bin x direction bin), its L1 norm, and
the same for halves of the repetitions (for the noise floor: the L1 of a
mean of n draws falls like 1/sqrt(n) when noise-dominated).

    python t2_l1.py WORK [N] [N_E] [N_DIR]
"""
import json, sys
import h5py
import numpy as np
import band_field as bfm, cancellation as canc, fine_lifts as fl, long_ray as lrm, pipeline


def main():
    work = sys.argv[1]
    N = int(sys.argv[2]) if len(sys.argv) > 2 else 64
    NE = int(sys.argv[3]) if len(sys.argv) > 3 else 60
    ND = int(sys.argv[4]) if len(sys.argv) > 4 else 4
    import openmc.lib.rmc as rmc
    w, files0, _ = fl.fine_lift_files(work, bfm.FINE)
    files = bfm.band_files(files0, 128, 16)
    with h5py.File(files['field']) as f:
        k = float(f.attrs['k_mg'])
    d = bfm.band_work(files0, 128, 16)
    with pipeline.ce_session(w.model, w.mesh, d / 'session_t2l1'):
        rmc.field_load(files['field'], files['lifts'], files['volumes'])
        ctx = bfm.setup(rmc, files, 128, 16)
        rep = canc.Representation(rmc, files, w.mesh)
        lr = lrm.LongRayResidual(rmc, rep, files, files0, ctx, 128, 16)
        R = len(lr.V)
        eb = np.geomspace(1e-5, 2e7, NE + 1)
        nc = R * NE * ND
        S = {t: np.zeros((N, nc)) for t in ('T1', 'T2', 'T12')}
        absw = {t: [] for t in S}
        for i in range(N):
            pts, _ = rmc.long_ray_residual(lr.n_rays, lr.K, lr.n_sites, lr.e_edges, lr.e_cdf,
                                           phi_cv=lr.Phi_F / lr.V[:, None], k=k, seed=313 + 7919 * i)
            s = pts['tag'] == 0
            reg = rmc.field_locate(pts['r'][s])
            e = np.clip(np.searchsorted(eb, pts['E'][s]) - 1, 0, NE - 1)
            db = np.clip(((pts['u'][s][:, 2] + 1) * 0.5 * ND).astype(int), 0, ND - 1)
            cell = (np.maximum(reg, 0) * NE + e) * ND + db
            for t, v in (('T1', pts['w1'][s]), ('T2', pts['w2'][s]), ('T12', pts['w'][s])):
                S[t][i] = np.bincount(cell, weights=v, minlength=nc)
                absw[t].append(float(np.abs(v).sum()))
        res = {}
        for t in S:
            m_all = np.abs(S[t].mean(0)).sum()
            m_half = 0.5 * (np.abs(S[t][:N // 2].mean(0)).sum() + np.abs(S[t][N // 2:].mean(0)).sum())
            m_q = np.mean([np.abs(S[t][j::4].mean(0)).sum() for j in range(4)])
            # noise-dominated part falls like 1/sqrt(n): L1(n) ~ a + b / sqrt(n)
            x = np.array([1 / np.sqrt(N / 4), 1 / np.sqrt(N / 2), 1 / np.sqrt(N)])
            y = np.array([m_q, m_half, m_all])
            b, a = np.polyfit(x, y, 1)
            res[t] = dict(sum_abs_w=float(np.mean(absw[t])), L1_mean_N=float(m_all), L1_mean_halfN=float(m_half),
                          L1_mean_quarterN=float(m_q), L1_extrapolated=float(a),
                          L1_single=float(np.mean([np.abs(S[t][j]).sum() for j in range(N)])))
        print('RESULT', json.dumps(dict(N=N, NE=NE, ND=ND, res=res)), flush=True)
        open('/home/claude/vwork/bandruns/t2_l1.json', 'w').write(json.dumps(dict(N=N, res=res), indent=1))


if __name__ == '__main__':
    main()
