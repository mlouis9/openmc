"""Timing of the lattice model's psi (cone.cpp LatticeModel)."""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cone_gate import session, FIELD  # noqa: E402
import pipeline  # noqa: E402
import cone_setup  # noqa: E402


def main():
    w, files = session()
    import openmc.lib.rmc as rmc
    with pipeline.ce_session(w.model, w.mesh, files['work'] / 'lmodel_bench'):
        rmc.field_load(files['field'], files['lifts'], files['volumes'])
        cone_setup.build_lattice_model(rmc, FIELD, Mg=512)
        rng = np.random.default_rng(1)
        n = 1_000_000
        x = np.column_stack([rng.uniform(-0.63, 0.63, n), rng.uniform(-0.63, 0.63, n), np.zeros(n)])
        mu = rng.uniform(-1, 1, n); ph = 2 * np.pi * rng.random(n)
        u = np.column_stack([np.sqrt(1 - mu * mu) * np.cos(ph), np.sqrt(1 - mu * mu) * np.sin(ph), mu])
        E = np.exp(rng.uniform(np.log(1e-2), np.log(2e6), n))
        for _ in range(2):
            t0 = time.perf_counter()
            p = rmc.lmodel_psi(x, u, E)
            print('psi: %.3f us per call, mean %.4e' % ((time.perf_counter() - t0) / n * 1e6, p.mean()), flush=True)


if __name__ == '__main__':
    main()
