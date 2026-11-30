"""Rough (energy-local) part of S_r(E') - Q_F(r, E') at the lab states."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cone_gate import session, FIELD  # noqa: E402
import pipeline  # noqa: E402
import cone_setup  # noqa: E402

LAB = '/home/claude/vwork/lab13/'

if __name__ == '__main__':
    z = np.load(LAB + 'cone_exact.npz')
    sel = z['sel']
    st = np.load(LAB + 'lat1.npz')
    x, E = st['x'][sel], st['E'][sel]
    w, files = session()
    import openmc.lib.rmc as rmc
    with pipeline.ce_session(w.model, w.mesh, files['work'] / 'cone_center_lab'):
        rmc.field_load(files['field'], files['lifts'], files['volumes'])
        info = cone_setup.build(rmc, FIELD, lam=1.0)
        T, S = rmc.cone_tables()
        NE = 4000
        S = np.asarray(S).reshape(NE, -1)
        dl = np.log(1e5) / (NE - 1)
        reg = rmc.field_locate(x)
        rf = info['reg_fuel'][reg]
        out = {}
        for wdt in (0.005, 0.01, 0.02, 0.05):
            off = np.linspace(-wdt, wdt, 81)
            Eg = E[:, None] * np.exp(off)[None, :]
            fi = np.log(Eg) / dl
            i0 = np.clip(fi.astype(int), 0, NE - 2); f = fi - i0
            Sg = (1 - f) * S[i0, rf[:, None]] + f * S[i0 + 1, rf[:, None]]
            Qg = rmc.field_evaluate(np.repeat(reg, 81), Eg.ravel(), 's').reshape(Eg.shape)
            d = Sg - Qg
            out['rough_%g' % wdt] = d[:, 40] - d.mean(1)
            out['qrough_%g' % wdt] = -(Qg[:, 40] - Qg.mean(1))
        np.savez(LAB + 'cone_center2.npz', sel=sel, **out)
