"""Mix add-back importance tables (shape_importance.py format) into a multi-response table.

    python gates/imp_mix.py OUT.npz A.npz B.npz [--w 0.5]

m_out^2 = w m_A^2 / mean(m_A^2) + (1 - w) m_B^2 / mean(m_B^2), cell by cell (same radial classes and energy
edges). Each response's table is normalized to unit mean first, so that w is the share of the proposal's
importance weight that follows A. Any positive table keeps the iteration exact (the table only shapes the
add-back's proposal); the mixture caps either response's loss relative to its own table at 1/w or 1/(1 - w)
in the importance factor (theory_lab/lab20: the fission-shape table costs capture about 4-7x in its add-back
injection variance, the capture table costs the fission shape about 5-8x; 50/50 keeps both within about 4x
of their own optimum)."""
import argparse
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('out'); ap.add_argument('a'); ap.add_argument('b')
ap.add_argument('--w', type=float, default=0.5)
x = ap.parse_args()
A, B = np.load(x.a), np.load(x.b)
for k in ('e_edges', 'r_edges'):
    if not np.allclose(A[k], B[k]):
        raise SystemExit(f'tables differ in {k}: rebuild one with the same binning')
ta, tb = np.asarray(A['table'], float), np.asarray(B['table'], float)
t = x.w * ta / ta.mean() + (1.0 - x.w) * tb / tb.mean()
np.savez(x.out, table=t, e_edges=A['e_edges'], r_edges=A['r_edges'], response=np.array(f'mix {x.w} {x.a} {x.b}'))
ma, mb, mt = np.sqrt(ta / ta.mean()), np.sqrt(tb / tb.mean()), np.sqrt(t)
print(f'wrote {x.out}: m ratios mixed/A median {np.median(mt / ma):.2f} [min {np.min(mt / ma):.2f}], '
      f'mixed/B median {np.median(mt / mb):.2f} [min {np.min(mt / mb):.2f}]')
