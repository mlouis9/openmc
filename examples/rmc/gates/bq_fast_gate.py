"""Fast backward trace: cost per direction and agreement of the mean with the
reference path (all nuclide images, integration to optical depth 30).

Fast path: one nuclide label per direction, near-to-far accumulation traced
on demand, joint Russian roulette of the CE and band lanes every rr_tau of
band optical depth. Both paths estimate the same T1 and T2 at the same
outgoing states, so their signed means must agree; the absolute weights of
the fast path are larger by the label and roulette noise.

    python gates/bq_fast_gate.py WORK OUT.json [--nz N] [--M 16] [--batches B]
"""
import argparse, json, time
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('work'); ap.add_argument('out')
    ap.add_argument('--nz', type=int, default=400)
    ap.add_argument('--M', type=int, nargs='+', default=[1, 16])
    ap.add_argument('--batches', type=int, default=6)
    ap.add_argument('--rr', type=float, nargs='+', default=[2.0, 4.0])
    args = ap.parse_args()
    import band_field as bfm, fine_lifts as fl, long_ray as lrm, pipeline, stage8
    import openmc.lib.rmc as rmc
    w, files, _ = fl.fine_lift_files(args.work, [200, 200, 200, 200, 200, 4000, 800, 200])
    base = dict(files); files = bfm.band_files(files, 128, 16)
    res = {}
    with pipeline.ce_session(w.model, w.mesh, files['work'] / 'bq_fast_gate'):
        rmc.field_load(files['field'], files['lifts'], files['volumes'])
        be = stage8.Stage8Backend(files, w.mesh, stage8.VARIANTS['band_lr'], 20000, 0, 0, 1, (3, 3))
        ctx = bfm.setup(rmc, files, 128, 16)
        lr = lrm.LongRayResidual(rmc, be.rep, files, base, ctx, 128, 16)
        pcv = lr.phi_bar() / lr.V[:, None]
        cases = [('reference', dict(fast=False, tau_dead=30.0))] + \
                [(f'fast_rr{t:g}', dict(fast=True, rr_tau=t, rr_p=0.5)) for t in args.rr]
        for name, kw in cases:
            vals = []
            t0 = time.time()
            for bi in range(args.batches):
                o = rmc.backward_quadrature_diag(args.nz, args.M, [], pcv, lr.e_edges, lr.e_cdf,
                                                 seed=900 + bi, **kw)
                vals.append(np.stack([o['T1'], o['T2'], o['T12'], o['T12_net']]))
            dt = time.time() - t0
            A = np.array(vals)                      # [batch, quantity, M]
            m, se = A.mean(0), A.std(0, ddof=1) / np.sqrt(args.batches)
            res[name] = dict(M=args.M, T1=m[0].tolist(), T2=m[1].tolist(), T12=m[2].tolist(),
                             net=m[3].tolist(), net_se=se[3].tolist(), T12_se=se[2].tolist(),
                             us_per_dir=1e6 * dt / (args.batches * args.nz * sum(args.M)))
            print(name, json.dumps(res[name]), flush=True)
    open(args.out, 'w').write(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
