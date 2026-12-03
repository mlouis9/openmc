"""A field with no scattering emission below E_c, for the analog completion
region of stage8 --completion: the rows of the frozen field's scattering
emission Q_s and flux phi of the groups below E_c (E_c must be a group edge)
are zeroed, and so are the fixed control's lanes of those groups. The field
is any fixed emission, so the iteration stays exact; its defect below E_c is
the entry source K psi~ from above, which the residual injects, and every
neutron below E_c is followed analog by the completion flights.

    python field_cut.py SRC_DIR OUT_DIR E_C DATA_TERM_PKL
"""
import pickle
import shutil
import sys
from pathlib import Path

import h5py
import numpy as np


def main():
    src, out, E_c, dt = Path(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
    out.mkdir(parents=True, exist_ok=True)
    for f in ('rmc_field.h5', 'rmc_lifts.h5', 'rmc_volumes.h5'):
        shutil.copy(src / f, out / f)
    with h5py.File(out / 'rmc_field.h5', 'r+') as f:
        ge = f['group_edges'][()]
        G = len(ge) - 1
        if not np.isclose(ge, E_c, rtol=1e-6).any():
            raise SystemExit(f'E_c = {E_c} is not a group edge of {ge}')
        gc = int(np.flatnonzero(np.isclose(ge, E_c, rtol=1e-6))[0])   # groups 0 .. gc-1 are below
        R = int(f.attrs['n_regions'])
        for key in ('Q_s', 'phi'):
            x = f[f'regions/{key}'][()].reshape(R, G)
            x[:, :gc] = 0.0
            f[f'regions/{key}'][...] = x.reshape(f[f'regions/{key}'].shape)
        f.attrs['completion_E_c'] = E_c
    if (src / 'control.npy').exists():
        D = pickle.load(open(dt, 'rb'))
        dk = D['dk']
        Ls = {}
        for (mi, g), d in dk.items():
            Ls[g] = d['el'].shape[0]
        off = np.r_[0, np.cumsum([Ls[g] for g in range(G)])]
        c = np.load(src / 'control.npy')
        assert c.shape[1] == off[-1], (c.shape, off[-1])
        c[:, :off[gc]] = 0.0
        np.save(out / 'control.npy', c)
    print(f'field cut below {E_c} eV: groups 0..{gc - 1} zeroed in {out}')


if __name__ == '__main__':
    main()
