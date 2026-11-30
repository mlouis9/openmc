"""Builds (and caches in the field directory) the cone table at a given NE."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cone_gate import session, FIELD  # noqa: E402
import pipeline  # noqa: E402
import cone_setup  # noqa: E402

if __name__ == '__main__':
    NE = int(sys.argv[1])
    w, files = session()
    import openmc.lib.rmc as rmc
    with pipeline.ce_session(w.model, w.mesh, files['work'] / 'cone_table_build'):
        rmc.field_load(files['field'], files['lifts'], files['volumes'])
        cone_setup.build(rmc, FIELD, lam=1.0, NE=NE)
