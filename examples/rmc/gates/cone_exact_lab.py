"""Cone correction at fixed lab states: table against the exact (Python) model."""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cone_gate import session, FIELD  # noqa: E402
import pipeline  # noqa: E402
import cone_setup  # noqa: E402
from cone_model import ConeModel  # noqa: E402

LAB = '/home/claude/vwork/lab13/'


def main():
    z = np.load(LAB + 'lat1.npz')
    x, u, E = z['x'], z['u'], z['E']
    sel = np.load(LAB + 'lat1_lat.npz')['sel']
    w, files = session()
    import openmc.lib.rmc as rmc
    with pipeline.ce_session(w.model, w.mesh, files['work'] / 'cone_exact_lab'):
        rmc.field_load(files['field'], files['lifts'], files['volumes'])
        info = cone_setup.build(rmc, FIELD, lam=1.0)
        Ct = rmc.cone_eval(x[sel], u[sel], E[sel])
        T, S = rmc.cone_tables()
        NE = 4000
        lnE0, dl = np.log(1.0), (np.log(1e5) - np.log(1.0)) / (NE - 1)
        S = np.asarray(S).reshape(NE, -1)
        reg = rmc.field_locate(x[sel])
        rf = info['reg_fuel'][reg]
        fi = (np.log(E[sel]) - lnE0) / dl
        i0 = np.clip(fi.astype(int), 0, NE - 2); f = fi - i0
        Sr = (1 - f) * S[i0, rf] + f * S[i0 + 1, rf]
        out = {}
        for nm, kw in (('py nE800 nphi12', {}), ('py nE1600 nphi24', dict(nE=(1600, 120, 120), nphi=24))):
            m = ConeModel(FIELD, **kw)
            t0 = time.perf_counter()
            out[nm] = m.kpsi(x[sel], u[sel], E[sel]) - Sr
            print(nm, '%.1f s' % (time.perf_counter() - t0), flush=True)
        np.savez(LAB + 'cone_exact.npz', sel=sel, Ct=Ct, Sr=Sr, **{k.replace(' ', '_'): v for k, v in out.items()})


if __name__ == '__main__':
    main()
