"""Merge frozen QOI-lane flux parts (stage8.py --ql-frozen with distinct --ql-frozen-block0) into one file.

The lane flux is 4 pi V sum I / sum len, so the parts' I and len add; per-block logs are concatenated.
Refuses parts with overlapping block ranges or different ray counts.
    python gates/ql_merge.py OUT.npz PART1.npz PART2.npz ...
"""
import sys

import numpy as np

out, parts = sys.argv[1], [np.load(p) for p in sys.argv[2:]]
r0 = [(int(z['block0']), int(z['block0']) + int(z['gens'])) for z in parts]
rs = sorted(r0)
assert all(a[1] <= b[0] for a, b in zip(rs, rs[1:])), f'overlapping block ranges {rs}'
assert len({int(z['rays_gen']) for z in parts}) == 1, 'parts with different rays per block'
cat = lambda k: np.concatenate([z[k] for z in parts])
np.savez_compressed(out, I=sum(z['I'] for z in parts), len=sum(z['len'] for z in parts),
                    gens=sum(int(z['gens']) for z in parts), block0=-1, rays_gen=int(parts[0]['rays_gen']),
                    k=float(parts[0]['k']), time=float(sum(float(z['time']) for z in parts)),
                    SI_gen=cat('SI_gen'), len_gen=cat('len_gen'), V=parts[0]['V'], regions=parts[0]['regions'],
                    check_full=cat('check_full'), blocks=np.array(rs))
print(f'{out}: {len(parts)} parts, {sum(int(z["gens"]) for z in parts)} blocks of {int(parts[0]["rays_gen"])} rays, '
      f'build time {sum(float(z["time"]) for z in parts) / 3600:.1f} process-hours')
