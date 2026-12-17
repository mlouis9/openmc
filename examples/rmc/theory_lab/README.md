# Slab-lattice laboratory for the theory of residual Monte Carlo

A small, exactly solvable high-order model (1D slab lattice, 14 Doppler-broadened U-238
resonances, 55 um rim cell, stationary-target elastic scattering, thermal group) on which
every quantity of the variance law can be computed exactly and checked by Monte Carlo.
It is the computational companion of the book in `../reports/book/rmc_book.pdf`
(Appendix A documents it).

Requirements: Python 3.9+, NumPy, SciPy, Matplotlib. No OpenMC dependency.

```
rmc_lab/physics.py    nuclear data, energy grid, elastic transfer kernels
rmc_lab/lattice.py    geometry, collision probabilities, forward/adjoint sweeps, responses
rmc_lab/loworder.py   low-order fields (ID/NR/EQ weighting, groups, mesh, lift) and residuals
rmc_lab/theory.py     exact variance functionals, pairing floors, generation curves
rmc_lab/mc.py         event-based Monte Carlo: analog, RMC, paired (CRN), paired (maximal coupling)
rmc_lab/angular.py    laboratory v2: angle-resolved slab, stationary targets to the 1e-5 eV cutoff,
                      exact elastic energy-angle kinematics, production-like CASMO-8 fields
rmc_lab/angular_diag.py  production gates on v2: mass split, same-point pairing, coarse vs exact
                      importance, continuation terms, collided ratio
run_angular.py        v2 study (python3 run_angular.py g30slab; about 90 s, under 2 GB)
make_figures_v2.py    v2 figure and summary table (book Sec. 6.5)
test_angular.py       v2 validation (conservation, kinematics, fixed point, forward-adjoint)
make_figures.py       every laboratory figure of the book (python3 make_figures.py figs)
run_lab_case.py       one task of campaign A1 (sweep) or A2 (mc); restart-safe JSON output
run_campaign.sh       run a campaign on one node with xargs workers
analyze_campaign.py   summary.txt and mc_summary.json for a campaign directory
bitterroot_lab.slurm  Slurm template (needs HPC_ENV; pass --wckey=$HPC_PROJECT)
```

Campaigns (book Ch. 16, Track A):

```
S=$RMCDIR/theory_lab
sbatch --wckey=$HPC_PROJECT --export=ALL,KIND=sweep,OUT=$S/sweep bitterroot_lab.slurm
sbatch --wckey=$HPC_PROJECT --export=ALL,KIND=mc,OUT=$S/mc bitterroot_lab.slurm
bash run_campaign.sh sweep $S/sweep 24                                # inside any allocation
python3 analyze_campaign.py $S/mc
```

A1 has 168 tasks (10-60 s each). A2 has 256 tasks (a few minutes each, about 2 GB per
worker because the finest energy grid has ~4900 bins and dense transfer matrices).
Lattice caches are written to `OUTDIR/_cache`; do not commit them.

Laboratory v2 (book Sec. 6.5) runs locally; it needs no campaign:

```
PYTHONPATH=. python3 test_angular.py
PYTHONPATH=. python3 run_angular.py g30slab _cache/angular_g30slab.json
PYTHONPATH=. python3 make_figures_v2.py g30slab figs
```

v2 supports graphite and sodium moderators. Hydrogen needs a separate kernel treatment
(its lethargy gain has no upper bound, so the windowed slice tables would be dense).
