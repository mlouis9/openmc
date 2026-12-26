# lab2d: the add-back residual of candidate base fields on the 2D g30 pincell

The rmc_lab v2 physics (fine lethargy bins, SLBW U-238, stationary-target elastic kinematics with the
energy-angle correlation, 1e-5 eV cutoff) in the real pin geometry (pitch 3.0 cm, fuel radius 0.4096 cm,
reflective), with production's residual evaluator (kernel samples, backward lines). Report:
`reports/RMC_Collision_Consistent_Field_Report.tex`.

Build: `gcc -O3 -march=native -fopenmp -shared -fPIC -o liblab2d.so lab2d.c -lm`
(`lab2d.c` is ignored by the repository's `*.c` rule: add it with `git add -f`).

| script | what it does | time (2 cores) |
|---|---|---|
| `run_marches.py 0 1 2 4` | collision-consistent sweeps at the coarse quadrature, saved as `_m{L}.npz` | 25 s each |
| `eval_fields.py N M` | Table 2 (fields at the coarse quadrature, class split) | 2 min |
| `variant.py '{json}'` | one sweep variant (quadrature, shells), `save` writes the field | 4 min |
| `noise_study.py` | Table 5 (needs `_best_L2.npz` from `variant.py '{"nr":2,"nph":3,"npol":16,"naz":32,"save":"_best_L2.npz"}'`) | 20 min |
| `nested_study.py` | Table 6 (line model + table-controlled mean) | 5 min |
| `importance.py` | Table 7 (U-238 capture importance by an upward sweep; W and W^) | 12 min |
| `energy_shape.py 4`, `energy_shape2.py` | Table 4 (field grid 4x coarser, in-bin shapes) | 25 min |
| `geom_study.py [case]` | Table 8 (other lattices) | 10 min per graphite case, 40 min sodium |
| `tol_study.py g30` | self-scatter tolerance check | 10 min |
| `fom_model.py` | round-14 variance model with the injected weight scaled (Table 9) | instant |

Outputs (`_*.npz`, `_*.json`, `_*.log`, `liblab2d.so`) are not committed.
