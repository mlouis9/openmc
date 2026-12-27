"""Gate P1 (round 21): merge the per-region adjoint blocks of vr_resolve.py --regions-block.

    python gates/p1_tables.py OUT.npz BLOCK_0.npz BLOCK_1.npz ...

Writes u [J, R, EB] (float32, J the fuel regions in ascending field-region order), edges [EB+1],
regions [J], u0 and the blocks' info; prints, per region, the importance-weighted size of its
table and the agreement of the blocks' fundamental adjoints (the same seeds, so they should agree
to rounding).
"""
import json
import sys

import numpy as np

out, paths = sys.argv[1], sys.argv[2:]
blocks = [np.load(p) for p in paths]
fuel = np.asarray(blocks[0]['fuel'])
regs = np.concatenate([np.asarray(b['regions']) for b in blocks])
assert sorted(regs.tolist()) == sorted(fuel.tolist()), 'blocks do not cover the fuel regions'
order = np.argsort(regs)
u = np.concatenate([b['u'] for b in blocks])[order]
edges = np.asarray(blocks[0]['edges'])
u0s = np.stack([b['u0'] for b in blocks])
d0 = float(np.abs(u0s - u0s[0]).max() / max(np.abs(u0s[0]).max(), 1e-300))
info = [json.loads(str(b['info'])) for b in blocks]
np.savez(out, u=u.astype(np.float32), edges=edges, regions=regs[order], u0=u0s[0], V=blocks[0]['V'],
         info=json.dumps(info))
print(f'{out}: {u.shape[0]} regions, {u.shape[1]} field regions, {u.shape[2]} energy bins; '
      f'fundamental adjoints of the blocks agree to {d0:.1e}; run times {[round(i["t_run"]) for i in info]} s')
print('per region, |u| in its own region / in the whole field (median over regions): '
      f'{np.median([np.abs(u[i, r]).mean() / np.abs(u[i]).mean() for i, r in enumerate(regs[order])]):.2f}')
