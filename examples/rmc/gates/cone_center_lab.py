"""Is the cone's remaining fuel defect the region-mean mismatch S_r(E') - Q_F(r, E')?"""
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
    sel, Sr = z['sel'], z['Sr']
    st = np.load(LAB + 'lat1.npz')
    x, E = st['x'][sel], st['E'][sel]
    w, files = session()
    import openmc.lib.rmc as rmc
    with pipeline.ce_session(w.model, w.mesh, files['work'] / 'cone_center_lab'):
        rmc.field_load(files['field'], files['lifts'], files['volumes'])
        reg = rmc.field_locate(x)
        QF = rmc.field_evaluate(reg, E, 's')
    np.savez(LAB + 'cone_center.npz', sel=sel, QF=QF, Sr=Sr)
