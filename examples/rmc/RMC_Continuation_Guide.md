# Residual Monte Carlo with a Band Field: Continuation Guide (patch 0044, superseded)

**Start with `RMC_Agent_Guide.md` (patch 0090).** This file keeps the history before patch 0044 and the round notes for 0083–0089.

This guide hands the work over to a later session. It says what the code does, how to rebuild everything, how to run each experiment, what the numbers are, and what is still open. The full history is in the project doc `claude/Speedup_Study.md` (Rounds 1–28d). The method description is in `claude/Long_Ray_Band_RMC.md`, with its PDF `Long_Ray_Band_RMC.pdf`.

## 1. Where things stand

**The problem.** A 2D-like graphite-moderated UO₂ pincell (1.26 × 1.26 × 2 cm, all reflective, 172 flat-source regions).
- The library without inelastic scattering (`xs_noinel`) is used for the current runs, so the residual stays at residual scale.
- Reference k = 0.71134 ± 0.00016.
- Analog OpenMC gives σ = 40.4 pcm in 318 s (3 replicas, `ref_e2e.json`).

**The method.**
- A frozen *band field* Q^F is solved once: 128 windows × 16 log-Σt levels, 10 408 band lanes; transport in bands, emission through the CE laws.
- Each generation the CE eigenvalue iteration samples the field's residual B(aQ^F) − bQ^F as signed particles, in four exact terms for any control flux φ:

| term | what | how it is sampled | Σ\|w\| per generation (λ = b) |
|---|---|---|---|
| T1 = K(ψ_CE − ψ_b) | CE against band attenuation on the same lane | long rays: K = 4 energies, 8 sites each | 0.76 |
| T2 = K(ψ_b − φ/4π) | band angular flux against the flat control | the same sites (shared draw when signs differ) | 2.43 (merged with T1: 2.71) |
| T3 = (K − K_low) φ | CE against low-order kernel, on sub-bins | deterministic data term, placed in cells | 0.29 |
| T4 = K_low φ − bQ^F | the field's own convergence error | placed in cells | 0.006 with λ = b (1.69 with λ = ā) |

The bank is then flown one collision per generation. It is cancelled in one of two ways:
- **Netting:** binned, biased by about −75 pcm, FOM ≈ 3.8 of analog per run.
- **Exact grouped cancellation:** unbiased, FOM ≈ 0.03–0.07 of analog.

**Best configurations (FOM = 1/(σ²T) against analog, whole run, precompute excluded):**

| configuration | n | per gen (pcm) | W | s/gen | FOM / analog |
|---|---|---|---|---|---|
| netting, 500 long rays (`band_lr_net`) | 3 | 230 | 0.71 | 1.08 | 3.8 (pred σ), 0.9 (spread) |
| exact, two-collision G32 + image labels, λ = b | 3 | 1053 | 15.5 | 3.59 | 0.072 (pred σ), 0.026 (spread) |

Precompute from scratch: 1555 s (`e2e_times.json`):

| stage | s |
|---|---|
| fine lifts | 586 |
| band low-order solve | 252 |
| MGXS + MG random ray | 203 |
| data term | 123 |
| field constants | 116 |
| base lifts | 100 |
| exact-volume random ray | 98 |
| band tables | 79 |

The fine lifts and the MG random-ray steps are probably reducible for a band field; this is not yet checked.

**What limits the exact scheme (Rounds 24–28d).**
- **The floor.** W = W_inj/(1 − r), with W/W_inj ≈ 5. The per-generation noise follows ρ² ≈ 53² + (74 W)² and does *not* fall with more rays or a larger bank: it is the bank's signed content wandering (correlated with its net fission weight).
- **The injection is mostly T2's pointwise sampling weight.** Sampled 2.4 against a binned true L1 of 0.13 (a lower bound on any achievable weight).
- **T2's weight is inherited.** In the bands that carry it the regions are optically thin, so it is the incoming band angular flux ψ_in − φ_R (Σ|w| 2.20), set by the straight upstream path through the reflected lattice. The change after entry is 0.56; the two sum to 1.83.
- **No compact control captures it:**

| control | share of T2 removed |
|---|---|
| P1 | 12% |
| linear | 2% |
| angular table | 6% |
| subcell × P1 per band, ratio-normalized | 1–2% |
| pooled entry flux per face, 8 direction bins | 14% |

- **Pairing the two orientations of a chord** at a common outgoing state removes 20% of T2 (the equal-kernel bound is 40%). It needs all-band rays and costs 2× in band sweeps.
- **Ceiling of any T2 control:** about 0.25 of analog, because T1 then dominates with the same inherited structure.

**The recommendation left with the user.**
- Stop investing in T2 controls for the exact scheme.
- The one exact test left is band-only upstream tracing over a few incident directions at a birth point (cheap per direction, but it is backtracing, which the user has so far excluded).
- Otherwise develop the netting regime (bias, precompute cost) or move to the LWR pincell.

## 2. Applying the patch

Patches 0001–0043 were delivered earlier (see `p43/README.md`). This patch, `0044-rmc-band-field-long-ray-residual-exact-cancellation-k.patch`, applies on top of 0043 on branch `rmc`:

    git switch rmc
    git am --ignore-whitespace /path/to/0044-*.patch
    # rebuild
    cd build && make -j"$(nproc)" libopenmc && cd ..
    # the Python bindings load build/lib/libopenmc.so through openmc/lib/libopenmc.so
    ln -sf "$PWD/build/lib/libopenmc.so" openmc/lib/libopenmc.so

Check: `python -m pytest -q tests/rmc/test_cancellation.py` (14 pass, about 7 min). Run it with `OPENMC_CROSS_SECTIONS` pointing at the standard library; one test fails with `xs_noinel` (library mismatch, not a code fault).

## 3. Environment

| item | path in the original session | notes |
|---|---|---|
| repository | `/home/claude/ommc` (branch `rmc`) | OpenMC fork; `build/` out of tree |
| standard library | `/home/claude/xsrepo/h5_files/cross_sections.xml` | tests, graphite runs with inelastic |
| library without inelastic | `/home/claude/xs_noinel/cross_sections.xml` | built by `examples/rmc/runs/make_noinel.py` (edit `src`) |
| work directory (no inelastic) | `/home/claude/vwork/e2e/noinel` | made by `e2e_precompute.py`; holds `consts.json`, `e2e_times.json`, `pincell/`, `pincell_exact_volumes/` |
| run outputs | `/home/claude/vwork/bandruns/r1/*.json, *.log` | one replica per file |
| analog reference | `/home/claude/vwork/bandruns/ref_e2e.json` | used by `runs/lr_final.py` |

Every script sets or expects:

    export HDF5_USE_FILE_LOCKING=FALSE OMP_NUM_THREADS=1
    export OPENMC_CROSS_SECTIONS=/home/claude/xs_noinel/cross_sections.xml
    export PYTHONPATH=/home/claude/ommc/examples/rmc

Paths are hard-coded to `/home/claude/...` in the run scripts. Edit them, or recreate that layout.

**Machine limits that shaped the runs.** 2 cores and a 7 GB memory cgroup.
- Two full exact runs at large group sizes, or two all-band T2 experiments with per-band subcell controls, can exceed 7 GB together and get OOM-killed. Check `dmesg | tail`.
- Run big jobs one at a time.

## 4. Rebuilding the precompute

    cd /home/claude/vwork
    OMP_NUM_THREADS=1 python $PYTHONPATH/e2e_precompute.py /home/claude/vwork/e2e/noinel 128 16

This runs the eight stages timed (about 26 min), writes `e2e_times.json`, and writes the constants to `consts.json`.

The importance table used by the noise scripts (`pincell_exact_volumes/importance_table_own.npy`) is built on first use by `term_noise.py` (about 2 min).

## 5. Running the iteration

`stage8.py` is the driver. The long-ray variants are `band_lr` (no netting; use with the exact options) and `band_lr_net` (netting).

**Common arguments** (as in `runs/q_lab.sh`):

    X="--work /home/claude/vwork/e2e/noinel --fine-lifts 200 200 200 200 200 4000 800 200 \
       --inactive 40 --active 60 --N 20000 --N-f 20000 --N-delta 40000 --N-B 40000 \
       --tally-points 0 --k-update balance --balance-reset 39 --loss-estimator forward \
       --field-loss 100000 --f-energy-importance 0.9 --band-field 128x16 \
       --field-constants /home/claude/vwork/e2e/noinel/consts.json \
       --lr-rays 500 --lr-K 4 --lr-sites 8 --amplitudes kratio --lr-band-rays 0"

**Best exact run** (one replica per seed; about 6 min):

    python stage8.py $X --variant band_lr --exact-fission --exact-scatter --exact-general \
       --x2-per-decade 10 --x2 6 3 32 --x2-label --x2-order fsr --lr-control-amp b \
       --replicas 1 --seed-base 61000 --out r1/lr_ampb_g32_0.json

`runs/q_amp.sh G SEED NAME [extra args]` wraps this.

**Best netting run** (about 2 min):

    python stage8.py $X --variant band_lr_net --replicas 1 --seed-base 61100 --out r1/lr_net0_0.json

`runs/runq.sh NAME SEED0 COUNT "" -- $X ...` runs several replicas.

**Summary and FOM.** `python runs/lr_final.py NAME [NAME ...]` reads `r1/NAME_[0-9].json` and prints:
- Δk, the replica spread, the white-noise prediction (σ_pred from per-generation noise and lag-1 correlation), per-generation noise, W, time per generation;
- the injection breakdown (T1, T2, T3, T4, shared and separate draws);
- FOM against analog for 1, 10 and 100 results, counting the precompute.

**Exact-cancellation options** (all exact; gates in §7):

| option | what |
|---|---|
| `--exact-fission` | grouped cancellation at fission births |
| `--exact-scatter --exact-general --x2 S D G` | two-collision kernel for any nuclide pair: first flight < S, second < D, groups of G records |
| `--x2-per-decade 10`, `--x2-order fsr` | record order: 0.1-decade energy bins, then FSR |
| `--x2-label` | image labels (unfolded end of the candidate's own last flight): 13× faster at G8 |
| `--lane-chunk L --lane-group G` | lane kernel for the children of ray points against lane chunks |
| `--x1-placed G` | one-collision kernel for the children of placed T3/T4 particles |
| `--exact-ock G`, `--exact-points G`, `--exact-pool G` | older kernels (Rounds 17–19) |

**Long-ray options:**

| option | what |
|---|---|
| `--lr-control-amp b` | control amplitude λ = b (best; removes T4's normalization feedback) |
| `--lr-combine-t34` | net T3 and T4 per cell before placement (no gain once λ = b) |
| `--lr-refresh N`, `--lr-band-rays N` | running control from band sweeps |
| `--lr-lane-control` | running control from the lanes' own tallies (noisy) |
| `--lr-running-constants` | X, L from the lanes (noisy) |
| `--lr-t2-band RAYS SITES BANDS` | T2 on band rays, T1 alone on the long rays |
| `--amplitudes kratio` | b = (1, k_field/k_n) |

## 6. The T2 experiments (Rounds 21–28d)

All measure T2 alone: importance-weighted yield Y over repetitions, its noise per √s, and Σ|w| of each part.

| script | question | key output |
|---|---|---|
| `t2cv_noise.py` | this generation's sweep flux as the control | no gain (Round 21) |
| `shape_noise.py` (+ `shape_control.py`) | linear + P1 shaped control and its add-back TS | T2 −12%, TS adds more (Round 22) |
| `angular_pilot.py` | tabulated angular control | 6% (Round 24) |
| `t2_l1.py` | L1 of T2's expectation, binned and extrapolated in 1/√n | 0.13 against 2.4 sampled (Round 24) |
| `t2_band_noise.py` | T2 on band rays against long rays | about 2× in variance × time for T2 alone; the separate total is noisier (Round 26) |
| `pair_diag.py` | equal-kernel bound for pairing the two orientations | paired/separate 0.60 tag s, 0.53 tag f |
| `t2p_noise.py` (+ `fine_control.py`) | paired orientations and the subcell × P_N control (frozen pilot or lagged, analog or ratio-normalized) | pairing −20%; ratio normalization cuts control noise 12–18×; the control still removes 1–2% |
| `transient_diag.py` | flat vs equilibrium vs entry-transient references; weight vs exposure by optical distance; inherited vs changed after entry | inherited 2.20, change 0.56, sum 1.83 |
| `gates/t2p_time.py` | stage timers of `band_ray_t2p` | geometry 0.1–0.3%, band sweeps and masses dominate; paired = 2.0× forward |

**Typical invocations:**

    python t2p_noise.py WORK R N_RAYS N_SITES PITCH PILOT pair:order:mode ...
    #   pair 0/1/2; order -1 (flat), 0..2; mode frozen|lag|frozenR|lagR (R = ratio)
    #   FC_PERBAND=1 for one class per band (memory: subcells × 10408 × moments)
    python transient_diag.py WORK PILOT_RAYS MEASURE_RAYS N_DIR

## 7. Correctness gates

Each gate redraws the samples R times and checks the binned differences (reweighted − original) against zero. Mean z² should be near (R − 1)/(R − 3), and the total difference within about 2σ.

| gate | script | last result |
|---|---|---|
| two-collision + image labels | `gates/tc2_lab_gate.py` | G32, R = 40: z² 1.11 (1.05), total −1.2σ |
| lane kernel | `gates/lane_gate.py R G CHUNK DMAX OUT [1]` | G32, 2 cm: z² 1.061 (1.054), −0.02σ |
| placed parents (one-collision) | `gates/placed_gate.py R G DMAX OUT` | G32: z² 0.78 (1.05), +0.7σ |
| earlier kernels | `exact_scatter.py`, `exact_ock.py`, `exact_pool.py` | Rounds 16–19 |
| unit tests | `tests/rmc/test_cancellation.py`, `tests/rmc/test_band_field.py` | 14 pass (cancellation) |

The estimators in `band_ray_t2p`, which are exact by construction, were checked by agreement of means only (paired against unpaired, control against flat):
- the paired mixture weights (elastic image-energy mixture, fission incident-energy label);
- the fine control and its add-back.

A binned gate like the ones above has not been run for them.

## 8. Code map

**C++** (`src/rmc`, headers in `include/openmc/rmc`):

| function | file | role |
|---|---|---|
| `band_sweep`, band moments | forward.cpp | band first-flight sweeps, moment tallies (centroids, currents) |
| `long_ray_residual` | forward.cpp | T1/T2 on long rays: lanes, shaped control, chunk storage for the lane kernel, X/L and band tallies, `t1_only` |
| `band_ray_t2` | forward.cpp | T2 on band rays (all or sampled bands), Phi tally |
| `band_ray_t2p` | forward.cpp | T2 on all-band rays: paired orientations (`pair` 0/1/2), subcell × spherical-harmonic control with band classes, moment and track-length tallies, stage timers (in `td_acc[20..23]`) |
| `band_pair_diag` | forward.cpp | equal-kernel pairing bound |
| `band_transient_diag` | forward.cpp | reference comparison and inherited/changed split (`td_acc` layout in its comment and in `transient_diag.py`) |
| `collide_states` | forward.cpp | one OpenMC collision for given incident states |
| `two_collision_*`, `lane_group_sums`, `one_collision_density`, `point_ray_density` | correction.cpp | exact cancellation kernels (labels via `tc_label`) |

**C API:** `correction_capi.cpp` (`openmc_rmc_*`). **Python bindings:** `openmc/lib/rmc.py`:
- `band_ray_t2`, `band_ray_t2p`, `band_pair_diag`, `transient_diag`;
- `long_ray_residual`, `long_ray_set_*`, `lane_*`;
- `two_collision_*`, `ock_sums`, `collide_states`, `band_moments`, and the rest.

**Python** (`examples/rmc`):

| module | role |
|---|---|
| `band_field.py` | the band field: tables, low-order solve, files, offsets |
| `data_term.py` | T3 tables on sub-bins |
| `long_ray.py` | `LongRayResidual.generation`: control flux, λ, T3/T4 placement, lane groups |
| `stage8.py`, `driver.py` | the iteration (`KRatioAmplitudes`, variants, options) |
| `cancellation.py` | representation, records, the netting |
| `shape_control.py` | the shaped control |
| `fine_control.py` | subcells, band classes, `Moments` (analog or ratio), `AddBack` (incident-first) |

## 9. Pitfalls met

- `pgrep -f "name"` inside a `sh -c '... "name" ...'` waiter matches itself and loops forever. Wait on a PID instead.
- Seeds must be hashed: small consecutive integer seeds give related streams.
- Track-length tallies normalized by the true volume carry chord-length noise of order 1/√(crossings). Normalize controls by the realized track length (ratio). The ratio estimate's O(1/n) bias is harmless in a control, as long as the ray evaluating the reference is not in it (lagged, or leave-one-out).
- The control amplitude must be the same in T2's subtraction and in T3/T4. Running controls must be lagged: updated after the generation's samples.
- The control's noise is booked twice at full emission (≈ 87 per unit relative error) when the subtraction and the add-back are separate particle populations. It cancels in the total's mean and variance, not in Σ|w|.
- All-band rays: 10 408 lanes per segment. Per-band subcell arrays are subcells × 10 408 × moments doubles; `band_ray_t2p` stores entering fluxes as float.
- Resident memory that grows by ~50 MB per generation (3.0 cm graphite: 4.7 GB to the 6.27 GB limit by generation 14) is heap fragmentation: run with `MALLOC_ARENA_MAX=1 MALLOC_MMAP_THRESHOLD_=131072 MALLOC_TRIM_THRESHOLD_=131072` (bit-identical results, flat at 5.2-5.7 GB).
- A smooth-parent kernel (one-collision laws, births with chi(E | E_in)) must group by quantities fixed before the parents' own sampled variables. Sorting births by their own energy conditions their law on the key and biases the mixture (assigned weight 0.28 of actual); `gates/birth_gate.py` with `GATE_DIAG=1` checks the assigned-weight identity in one replica.
- Analog problem definitions must keep neutrons inside the field's energy domain: the data-floor cutoff applies to every problem (0079).

### Patch 0083: fixed field constants and the fast lattice
- `--const-fixed FILE` (with `--const-balance`): the field's first-flight production and net loss and the cone constants are drawn once (`--const-fixed-samples`, default 1000, seeds 9e8+7919 i) and reused; exact. The file is written on first use (g30 19 min, water 37 min). Runs then have no constants' sampling, and their eigenvalue error is the bank's plus the file's common error (about 16 pcm).
- The final eigenvalue (`k_final`) now includes the cone constants (earlier runs: -10 pcm water, -20 pcm g30). `/home/claude/vwork/kfix.py REFGLOB CONST.json RUN.json...` recombines finished runs with fixed constants.
- Fast lattice: `RMC_MODERATOR=fast RMC_GROUPS=FAST-8` (oxygen coolant at sodium's atom density, 20 wt% UO2, `RMC_ENRICH`), work dir `/home/claude/vwork/e2e/fast`, fields in `/home/claude/vwork/fast` (`build.sh`, `qbest.sh`, `ref.sh`); fine lifts `200 1600 1600 1600 400 400 400 200`.
- Memory: never start a field build next to a production run. `MemAvailable` is not the container's limit; an e2e band build beside a g30 run triggered the OOM killer.

### Patch 0084: proposal coverage
- `--qoi-mix B`: the tally-only energies' own proposal, (1-B) rays' + B low part's fission rate per group (lethargy-uniform within the group). `--hyb-floor F`, `--ray-floor F`: volume-lethargy floor of the add-back cells, static floor of the rays' energies. All exact; recommended B = 0.5, F = 0.1 on every problem.
- Fast lattice best: `--qoi-mix 0.5 --hyb-floor 0.1 --ray-floor 0.1 --hybrid 16 1 6000 16 --N-B 100000 --N-delta 100000` (pin FOM 4.0-5.6). Check max/median per-generation shape deviation (`ldb.py`-style); above ~3 means a heavy tail.
- Open: fast-lattice eigenvalue reads -71 to -275 pcm with the defensive proposals (skew or a floor-related inconsistency; test each floor alone).

### Patch 0085: field current
- `resolve_cc.py --p1` writes the RESOLVE lane sweep's current (`control_J.npy`) and the first-moment elastic emission (`q1_sub.npz`); `gates/p1_field_lab.py` validates it on the water add-back states. Not yet consumed by the rays, add-back, constants or band lanes.

### Patch 0086: eigenvalue audit
- `gates/k_audit.py analog SP...` (per-estimator analog means over runs) and `gates/k_audit.py rmc --kref K [--const FILE] RUN...` (offset, batch-means errors, field-only k, bank's share of the correction).
- Fast analog reference is now **1.66178 ± 0.00009** (seven hashed-seed runs, 100k x 150 active, `/home/claude/vwork/fast/ana3`). The stage-8 replicas (seeds 911-919, consecutive) were 27 pcm high; always hash analog seeds.
- Remaining fast offset: production field (cc) -46 ± 17, sixth RESOLVE iterate (cci6, field error -590) -17 ± 18, pooled -32 ± 13 pcm. Excluded: 1/N effects (quarter-size run identical), birth cancellation, x2, lattice CV, shadow/rim, cone, data-term sub-bins (4_2_8 same k, W_abs x3), constants (backward/forward check +5 pcm), bias proportional to field error.
- Patch 0087 (addendum): hashed-seed references water 1.31958 ± 0.00013 (confirmed), g30 1.12675 ± 0.00014 (+25 pcm). g30's old -57 pcm was a start-up transient (balance starts ~-250 pcm low and relaxes over 30-40 generations; short runs averaged gens 10-34): long runs with 30 inactive read +25 ± 41. Use >= 30 inactive generations on thermal lattices and batch-means errors from >= 100 active generations (24-generation errors were understated ~3x). Water -20 ± 18. Fast production field cc remains -52 ± 16 over five seeds (stationary after ~15 gens; unchanged by 1_6_16 data term, placed T3+T4 without adaptivity, running constants); fast cci6 field -17 ± 18. `RMC_XL_CHECK=N RMC_XL_BACK=reps` runs backward-only constants with hashed seeds (16M points: +13 ± 10 pcm vs the file).
- Next if needed: a zero-emission gate (field amplitudes 0, so T2's control part plus T3 + T4 have expectation zero) on the cc field, then an in-situ gate of one generation's expected residual from a frozen state against analog transport of the same field emission (targets data-term quadrature, band tables of T4, hybrid line quadrature). Water and g30 references also use consecutive seeds: rerun with hashed seeds before interpreting their -48/-57 pcm.

### Patch 0088: current controls and scans
- `--lr-fcur control_J.npy`: fission-tag T2 first-moment control (odd in Omega, zero image, exact, no add-back). Water: fission |T2| -38%, W_abs -16%, pin sigma unchanged (0.765 -> 0.757%). Kept as an option; fission-born weight does not limit water's pins.
- `--hyb-p1 q1_sub.npz [--hyb-p1-n N]`: add-back first-moment subtraction with antithetic dipoles. States -22% (thermal moderator -40%) but dipoles +60% of the injection: FOM 0.30 vs 0.37. Rejected; it bounds a current-carrying field at ~x1.5 on water.
- Defect fixed: the hyb_p1 block had been inserted inside the T3+T4 absorption block, so runs without it placed AND absorbed tag s T3+T4. Discarded runs: water wcheap/wnz48/wnox/wx233/wx2pd10/wd6/wd6n32 (_70000), g30 glz24_97, fast f_pd10_96/f_nz12_96.
- Repeated scans (fixed code; 40-generation FOM error ~35%): water (prod 0.37) x2-per-decade 10 -> 0.40, 80 -> 0.32, hybrid 6 1 32000 16 -> 0.41; fast (prod 4.92) x2-per-decade 80 -> 5.40 (W_abs -4%, time +10%); g30 (prod 1.95) hybrid 16 1 24000 16 -> 1.02 (variance -18%, time x2). Nothing adopted.
- Water injection 0.27/unit source (thermal moderator 1/3, moderator >4 eV 40%); W_abs ~ 10 x injection (fast: 20 x 0.043). Next gains need a smaller field residual (P1 field in all consumers, epithermal moderator resolution) or cheaper every-generation x2 (a third of water time; 87% of it is the on-path density integral).
- Environment restarts: export `RMC_ROWS_JSONL` and `RMC_QOI_SNAP` (or use `gates/resumable_job.sh NAME DIR MINLINES cmd...`); `gates/pin_fom.py REFGLOB T_ANALOG RUN[.json]` reads finished or partial runs.

### Patch 0089: current-carrying field (water)
- `--field-p1 q1_sub.npz` (resolve_cc.py --p1): the field's scattering emission gains C_1 = 3 u.q1 / (4 pi V dE), carried as part of the control's correction C (cone.h, `cone_p1_set`): add-back lines (exact per-segment integral, rouletted beyond 8 optical depths), state term -a_s C, own first-flight constants (`p1_first_flight`: X, net loss as the field's, regional nu-fission for the pins) and the fission births of its first flight (`p1_fission_births`, `--field-p1-births`, default 5000; without them the pins' chi2 rises to 1.85 and 1.2% of the fission source is missing). Moderator only and below `--field-p1-emax` 40 keV (the add-back carries elastic scattering only). Scale 1 (1.5 is worse).
- Water, same-session pairs: seed 70000 pin FOM 0.31 -> 0.47 (sigma 0.757 -> 0.629%, time +11%), seed 72000 0.33 -> 0.43 (0.752 -> 0.655%), thermal moderator injection -37%, chi2 1.48 (baseline 1.44). Machine speed varies ~15% between environment sessions: compare times within one session only.
- `--field-p2` (resolve_cc.py --p1 --p2, traceless second moment from the lane sweep, K2 tables with P2(mu_lab)): no further injection reduction, FOM 0.35. Not used.
- Graphite 3.0 cm and fast: |q1| is 0.1% of the scalar emission (water 1%); the first moment is not their lever.

## 10. Open threads

1. **Band-only backtracing for T2's add-back.** Outgoing-first integration over incident directions at a birth point, using band fluxes traced upstream (no CE). This is the only route found that reaches the inherited structure. The user has excluded backtracing so far.
2. **Pairing that keeps the forward T1/T2 shared draw.** A forward particle carries F_T1/q_f + (F_T2+ + F_T2−)/(q_f + q_r); a reverse particle carries (F_T2+ + F_T2−)/(q_f + q_r). This needs the forward site proposal to be computable at any energy (band-based), because the lane energies are drawn. Expected ≈ −15% injection.
3. **Leave-one-out matched controls** (`band_ray_t2p`): not built; they matter only if a representation that captures T2 is found.
4. **Outgoing-first add-back** (transfer of the signed incident coefficients through the CE kernel before birth, reusing the data-term machinery). Not built: the representations tested carry too little of T2 for it to matter.
5. **Netting regime:** the −75 pcm bias (placement within bins), the precompute trim (fine lifts, MG random ray), and FOM at 2000 rays.
6. **The unexplained subcell P2 blow-up** (classes, lagged): ray weight 19–45. Noise or a bug in the l = 2 path of `band_ray_t2p`/`fine_control`; check the ordering of `Y` (C++ `sh_eval` against Python `fine_control.sh`) before using P2.
7. **The LWR pincell.**

## 11. Documents

Project docs:
- `claude/Speedup_Study.md` (all rounds);
- `claude/Long_Ray_Band_RMC.md` (method);
- `Random_Ray_with_Signed_CE_Source_Correction.md` (the style reference for writing).

Reports in the outputs folder:
- `Long_Ray_Band_RMC.pdf`;
- `RMC_Exact_Cancellation_Report.pdf` and `RMC_Exact_Cancellation_Addendum.pdf`;
- `RMC_Mechanisms_Report.pdf`;
- `RMC_Advisor_Report.pdf`;
- `RESOLVE_and_Band_Field.pdf`;
- `Forward_vs_Control_Variate_Residuals.pdf`.
