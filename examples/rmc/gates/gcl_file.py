"""Geometry file of the geometric control lanes (stage8.py --gcl --gcl-file-build).

    python gates/gcl_file.py merge OUT.npz PART.npz [PART.npz ...]   sum independent parts (distinct block ranges)
    python gates/gcl_file.py info FILE.npz                            blocks, rays, build time, precision of the means
"""
import sys

import numpy as np

cmd = sys.argv[1]
if cmd == 'merge':
    out, parts = sys.argv[2], [np.load(p) for p in sys.argv[3:]]
    rs = sorted((int(z['block0']), int(z['block0']) + int(z['blocks'])) for z in parts)
    assert all(a[1] <= b[0] for a, b in zip(rs, rs[1:])), f'overlapping block ranges {rs}'
    assert len({int(z['rays_gen']) for z in parts}) == 1, 'parts with different rays per block'
    for k in ('sigma', 'rings', 'ql_reg'):
        assert all(np.array_equal(parts[0][k], z[k]) for z in parts), f'parts differ in {k}'
    np.savez_compressed(out, J=sum(z['J'] for z in parts), len=sum(z['len'] for z in parts),
                        J_b=np.concatenate([z['J_b'] for z in parts]), len_b=np.concatenate([z['len_b'] for z in parts]),
                        ql_reg=parts[0]['ql_reg'], blocks=sum(int(z['blocks']) for z in parts), block0=-1,
                        rays_gen=int(parts[0]['rays_gen']), time=sum(float(z['time']) for z in parts),
                        sigma=parts[0]['sigma'], rings=parts[0]['rings'], ranges=np.array(rs))
    print(f'{out}: {len(parts)} parts, {sum(int(z["blocks"]) for z in parts)} blocks')
    sys.argv = [sys.argv[0], 'info', out]
    cmd = 'info'
if cmd == 'info':
    z = np.load(sys.argv[2])
    Jb, Lb = z['J_b'].astype(float), z['len_b'].astype(float)        # [b, NC, q], [b, q]
    K = Jb.sum(0) / Lb.sum(0)[None]
    w = Jb - K[None] * Lb[:, None, :]
    rel = np.sqrt((w ** 2).sum(0)) / Lb.sum(0)[None] / np.abs(np.where(K != 0, K, np.inf))
    nz = np.isfinite(rel) & (rel > 0)
    print(f'{sys.argv[2]}: {int(z["blocks"])} blocks x {int(z["rays_gen"])} rays = {int(z["blocks"]) * int(z["rays_gen"]):.3g} rays, '
          f'{float(z["time"]) / 3600:.2f} process-hours; proxies {Jb.shape[1]}, QOI regions {Jb.shape[2]}; '
          f'relative error of the region means: median {np.median(rel[nz]):.2e}, 90% {np.quantile(rel[nz], 0.9):.2e}')
