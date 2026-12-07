# Residual Monte Carlo in the OpenMC fork: guide for a continuing agent

State at patch 0090 (7 December 2026). This guide replaces `RMC_Continuation_Guide.md` as the entry point. The older guide is kept for its round-by-round notes on patches 0083–0089 and for the history before patch 0044.

Read this guide in order the first time. Sections 1–3 tell you what the method is and where it stands. Sections 4–8 tell you how to rebuild and run everything. Section 9 is the exactness checklist, which you must not skip. Sections 10–12 cover what is open and how to work with the user. The scientific synthesis of patches 0051–0089 is the report `claude/RMC_Synthesis_Report.tex` in the claude.ai project ("Improving Convergence of MC"). Read it for the theory and the record of what was tried.

---

## 1. The project in one page

**Goal of the user (Matthew Louis, PhD student, nuclear engineering).** An exactly unbiased stochastic k-eigenvalue transport method that beats analog Monte Carlo's figure of merit (FOM) on reactor problems, by sampling only the *residual* of a precomputed low-order field. Biased shortcuts (binned netting, truncation, Rhee–Glynn randomization) are not acceptable. The method must stay simple and scalable to a full core.

**The method (residual Monte Carlo, RMC, "band_lr" variant).**
- A frozen low-order **field** $Q^F$ is computed once per problem. It is a consistent RESOLVE field: a multigroup emission per flat-source region (FSR), with per-region energy "lifts" on 6000 fine bins and 24 000 sub-bins. Its control flux $\tilde\phi$ is a band flux per region from the RESOLVE lane sweep.
- Each **generation** is one collision. The residual $B(aQ^F)-bQ^F$ of the field is sampled as signed particles using a four-term split, $T_1+T_2+T_3+T_4$. The terms are carried by long forward rays, by a traced "hybrid" add-back at common outgoing states, and by placed deterministic tables.
- A signed **bank** is flown one collision per generation. Its opposite-sign weight is removed by **exact mixture reweighting**: two-collision cancellation of scattered grandchildren, grouped fission births, and lane children. These run on alternate generations only (exactness, §9).
- The eigenvalue is the cumulative **balance** of production over net loss. The field's part uses first-flight constants $X,L$, fixed once per problem. Pin $\nu$-fission rates are $L+D+B$:
  - $L$: the low-order flux of the field (lane sweep);
  - $D$: the CE-minus-low-order difference along the rays;
  - $B$: the bank's expected-value tally.

**Where it stands** (pin FOM per core against analog; eigenvalue FOM is lower, about 0.3–0.6):

| lattice | pin FOM | notes |
|---|---|---|
| graphite 1.26 cm (`g126`, `e2e/noinel`) | ~5 | the original benchmark |
| fast lattice (`fast`) | 4.4–5.4 | needs the defensive proposals (0084) |
| graphite 3.0 cm (`g30`) | 1.8–2.0 | thermal; 30 inactive generations needed |
| water 1.26 cm (`water`) | 0.43–0.47 | current-carrying field (0089); baseline 0.31–0.33 in the same session |

- **No rate improvement.** The method gives constant-factor variance reduction at Monte Carlo's $1/\sqrt N$ rate, not faster convergence.
- **Where the noise comes from (thermal lattices).** It is the first flight of the freshly injected add-back states, importance-weighted by their response to the pins. The bank's persistent weight matters little.
- **What sets the injection.** It is the field's defect $K\tilde\psi[Q]-Q$ at those states, plus the noise of the backward lines that estimate it.

**Exactness status.**
- Eigenvalues agree with hashed-seed analog references on g126, g30 and water.
- One open deviation: the fast lattice's production field `cc` reads −52 ± 16 pcm. A sixth RESOLVE iterate of the same lattice reads −17 ± 18. Pins agree everywhere: χ²/dof 1.4–1.5, where about 2× error underestimation in the eight cut pin-surface regions is known.

---

## 2. Repository and patches

| item | value |
|---|---|
| repository | `/home/claude/ommc` (OpenMC fork), remote `origin = https://github.com/mlouis9/openmc.git` |
| branch | `rmc-continuous-forward`, **47 commits ahead of `origin/rmc-continuous-forward`** (through 0090) (origin is at `93a01ab62`, patch ≈0044) |
| first unpushed commit | `928783275` "band field, long-ray residual, exact cancellation kernels, and the T2 studies" (patch 0045) |
| patches | `/home/claude/plan/patches/0046-*.patch … 0090-*.patch`, one per commit, made with `git format-patch -1 --start-number N -o /home/claude/plan/patches` |
| build | out of tree in `build/`; `openmc/lib/libopenmc.so` is the copy the Python bindings load |

**Apply on a fresh clone:** check out `origin/rmc-continuous-forward`, then apply the commits 0045… in order with `git am`. The user has offered this branch as a push target. **Never push without being asked.**

**Commit convention.** Commits end with:

    Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
    Claude-Session: https://claude.ai/code/session_01FzAPB65PndTQidFao44iBR

(Use the attribution of the session you are in.) Each round produces one patch file, numbered consecutively. The next number is **0091**.

Appendix A lists every patch since the last large report.

---

## 3. Environment

**Paths** (all hard-coded under `/home/claude` in the original session; `production/env.sh` makes them variables):

| item | path |
|---|---|
| repo | `/home/claude/ommc` |
| OpenMC install prefix | `/home/claude/install` |
| cross sections, **no inelastic scattering** | `/home/claude/xs_noinel/cross_sections.xml`, built by `examples/rmc/runs/make_noinel.py` |
| standard library (tests only) | `/home/claude/xsrepo/h5_files/cross_sections.xml` |
| work area (`ROOT`) | `/home/claude/vwork` |
| reports and patches | `/home/claude/plan` (LaTeX sources, PDFs, `patches/`) |

**Physics of every benchmark.**
- No inelastic scattering (the library).
- Stationary targets for elastic scattering at all energies (free-gas threshold set very low), and no S(α,β).
- A neutron energy cutoff at the data floor of 1e-5 eV, booked as a loss in analog and RMC alike (patch 0079).

The add-back's elastic-image kernel is complete *only* under these assumptions. Section 11 lists what a realistic LWR would need.

**Environment variables:**

    source examples/rmc/production/env.sh   # sets OPENMC_CROSS_SECTIONS, PYTHONPATH, OMP_NUM_THREADS=1, malloc settings

| variable | values | effect |
|---|---|---|
| `RMC_MODERATOR` | `water` / `fast` / unset (graphite) | selects the lattice |
| `RMC_PITCH`, `RMC_MESH_N` | e.g. `3.0`, `28` | pitch and fuel mesh |
| `RMC_GROUPS=FAST-8` | | fast group set |
| `RMC_CUTOFF` | | overrides the cutoff |
| `RMC_DT_NSUB=1` | | data-term sub-bins (precompute only) |

**Build (C++ changes).**

    cd /home/claude/ommc && source examples/rmc/production/env.sh
    mv openmc/lib/libopenmc.so openmc/lib/libopenmc.so.old_X   # never overwrite the .so in place: a running job maps it
    make -C build -j2 libopenmc                                  # copies the new library to openmc/lib/

Python-only changes need no build.

**Machine limits.**
- 2 cores and a cgroup of about 6.3 GB.
- One production run takes 2.6–3.7 GB, `resolve_cc.py` takes 2.5 GB, and a build takes about 1 GB.
- **Never run two heavy jobs at once.** Use `-j1` for builds while a run is going.
- `OMP_NUM_THREADS=1` keeps the per-core FOM comparison fair against the single-thread analog references.

**Cloud-session caveats (learned the hard way).**
- **Restarts.** The cloud environment restarts every 1–2 hours and kills running jobs. Files persist. Use `production/job.sh` (restart-safe: skips finished runs, resumes nothing but keeps partial per-generation output) and re-launch queues after a restart.
- **Partial output.** `stage8.py` writes one JSON line per generation to `$RMC_ROWS_JSONL` and the pin-tally snapshot to `$RMC_QOI_SNAP` when those variables are set. `job.sh` sets them. `gates/pin_fom.py` reads finished or partial runs.
- **Speed varies.** Machine speed differs by about 15% between sessions and drifts within one. **Compare times only within one session**, ideally back-to-back runs of the same seed (runs are deterministic for a given seed, so a baseline can be rerun cheaply to calibrate the clock).
- **Foreground time limits.** A foreground command may run at most 600 s. Background long jobs with `setsid nohup … &` and poll with `sleep ≤ 590`.
- **Never `sed -i` a running bash script** (bash reads it incrementally). Appending with `>>` is safe. Wildcard `rm` is blocked by the harness, so remove files by name.

---

## 4. Lattices and references

| key | geometry | work dir (`e2e`) | lattice dir | analog k (hashed seeds) | pin reference files | analog time per pin-FOM unit |
|---|---|---|---|---|---|---|
| g126 | UO₂ pin r=0.4096 in graphite, pitch 1.26, h=2, all reflective, 172 FSRs | `e2e/noinel` | `res/` (RESOLVE `res/r2`, field `res/cc3`) | 0.71134 ± 0.00016 (older replicas) | `bandruns/ref_e2e.json` | 0.0743 % per pin in 398 s |
| g30 | same pin, graphite, pitch 3.0, 28×28 mesh | `e2e/g30` | `g30/` | 1.12675 ± 0.00014 (`g30/ana_h`) | `g30/arefc/*.json` | 270 |
| water | same pin, H₂O, pitch 1.26 | `e2e/water` | `water/` | 1.31958 ± 0.00013 (`water/ana_h`) | `water/tq/refc_51*.json` | 100 |
| fast | same pin, fast-spectrum composition, FAST-8 groups | `e2e/fast` | `fast/` | 1.66178 ± 0.00009 (`fast/ana3`) | `fast/tq/refc_91*.json` | 400 |

How references are made:
- Analog runs use 100 000 neutrons per batch, 50 inactive and 150 active batches, with **hashed seeds**. Consecutive small seeds gave related streams and a reference 27 pcm too high on the fast lattice.
- The `a.py`/`run.sh` scripts in each `ana*` directory make them.
- `gates/k_audit.py analog SP…` averages per-estimator analog means.
- The "analog time" in the last column is the per-replica wall time that `gates/pin_fom.py` takes as its second argument.

---

## 5. Precompute pipeline

`production/build_lattice.sh water|g30|fast|g126 [--p1]` runs everything (30–60 min per lattice). The stages:

| stage | script | output | notes |
|---|---|---|---|
| A | `e2e_precompute.py WORK 128 16` | CE model, mesh, exact volumes, MG random ray, base lifts, band tables, `consts.json` | |
| B | `mg_consistent.relift` | collision-matched MG lifts | |
| C | `relift_region.py` | per-region relift `relift/lifts_sweep10.h5`, `relift/splits.npz` | |
| D | `resolve_build.py --b 12 --m 3 --bm …` | RESOLVE low order (`r2/`, `lo.pkl`) | common-basis lanes, lane sweep, eigen solve |
| E | `resolve_cc.py` | the **consistent field** `cc/` | see the file table below |
| E′ | `resolve_cc.py --p1 --p2` | `cc_p1/` | see the file table below |
| — | `gates/make_shadow.py` | `res/shadow_fuel.npz` | fuel elastic-resonance shadow proposal of the add-back |

Files written by stage E (`cc/`):
- `rmc_field.h5`, `rmc_lifts.h5`, `rmc_volumes.h5`;
- `control.npy`, the control at the field's scale;
- `F_sub.npz`, the field's emission per sub-bin;
- the field is the control's own collision, so $T_3+T_4=(\lambda-b)K\tilde\phi$.

Files written by stage E′ (`cc_p1/`):
- everything in `cc/`, unchanged;
- `control_J.npy`: the control's current, [3, R, bands];
- `control_M.npy`: the traceless second moment;
- `q1_sub.npz` with `q1` [3, R, 6000] (first-moment emission $K_1J$), `q2` [5, R, 6000] and `sub` edges.

Built on first use, with long first runs:

| file | option | built | cost |
|---|---|---|---|
| state-importance table (`shi_*.npz`) | `--state-importance FILE` | by `shape_importance.py` | 11–26 s |
| fixed field constants (`const_fixed.json`) | `--const-fixed FILE` | by `stage8.const_fixed`, 1000 draws | g30 19 min, water 37 min |
| cone tables | `--cone 1.0` | cached as `cone_4000_*.npz` in the field directory | |

Delete these when the field changes. A stale `const_fixed.json` silently biases $k$.

---

## 6. One generation, through the code

`stage8.py main()` builds a `Stage8Backend` (subclass of `driver.OpenMCBackend`) and calls `driver.run(backend, cfg, k_mg, n_gen, callback)`. `driver.generation` does:

1. `b = amplitude_rule(a, k)` (`driver.BlendedAmplitudes` with `--amplitudes blend --amp-gamma 0`, a rule fixed before the generation, which removes the matched rule's amplitude random walk).
2. For each tag `s`, `f`: `backend.residual(t, N, a, b, k, seed)` → `Stage8Backend._points_exact`/`_forward_residual` → **`LongRayResidual.generation(a, b, k, seed)`** in `long_ray.py`, which returns particles for both tags:
   - **Rays.** `rmc.long_ray_residual` → C++ `long_ray_residual` (forward.cpp). Long rays carry K lane energies. Sites are drawn on the CE/band/control flux magnitude, and the weights are `w1 = C S (ψ_CE − ψ_b − δψ_hyb)` and `w2 = C S (ψ_b − hyb_psi or ref)`. The fission tag's reference gains the first-moment term with `--lr-fcur`. The outgoing state comes from OpenMC's collision routines. Tally-only energies (`--lr-qoi-k`) score the pins' difference term $D$.
   - **Hybrid add-back.** Outgoing states are drawn from the state proposal (`--hybrid D T1 NZ M`, importance table, shadow and rim batches, defensive floor). At each state, `rmc.backward_residual_s` → C++ `backward_residual_s` (forward.cpp) traces M backward lines of depth D:
     - each line sweeps the band lane and its tangent-linear CE correction;
     - the lattice-model control variate (`--lattice-cv`) removes the lines' angular noise;
     - `cone_line` adds the CE uncollided flux of the control's correction $C$ (cone plus first moment);
     - the state term subtracts $a_sC(z)$.
     The state's weight is the defect over the proposal density. $T_3+T_4$ of tag `s` are absorbed into the states (`--hybrid-t34`).
   - **Placed terms.** $T_3$ (data term on sub-bins, `data_term.py`) and $T_4$ for tag `f` are placed with `_place`.
   - **Fission births of the first-moment part** (`p1_fission_births`, cone.cpp) are appended to tag `f`.
3. `backend.propagate(bank, N_delta, k)`: flights of the bank (C++ flight.cpp), systematic parent selection (`--flight-systematic`), collision-estimated production and loss, and the children.
4. `backend.cancel(cand, b)`: on alternate generations (`--x2-alternate`), grouped fission-birth reweighting and two-collision reweighting (`_two_collision_g` → `rmc.two_collision_sums_g` → correction.cpp `two_collision_group_sums`). Records are ordered by energy key (`--x2-per-decade`), then FSR, in groups of G (`--x2 s_max d_max G`).
5. Balance:
   - $f_n = a\cdot X + P_B$ and $L_n = a\cdot L + A_B$;
   - $X,L$ come from `const_fixed.json`, and the cone and first-moment constants come from `backend.cone_XL()`;
   - $k_{n+1}=\sum f/\sum L$ from `--balance-reset`;
   - the source is normalized and the amplitudes updated.
6. `backend.resample(cand, N_B)`: systematic comb to `N_B` particles.
7. The callback records the row (`W_abs`, times, `cancel` info with `long_ray` diagnostics such as `s_hyb_abs`, `inj_abs` [16 = fuel/moderator × 8 groups], `f_p1_abs`, and `exact2` statistics) and the pin tally (`RayQoi`: `L_gen`, `D_gen`, `B_gen` per generation).

Output JSON (`--out`): `args`, `k_mg`, `fuel_regions`, and `replicas[0]` with:
- `rows`, one per generation;
- `const_balance` (`k_final`, `sigma_c`, `X`, `L`);
- `ray_qoi`, which holds the pins;
- `cone`.

---

## 7. Code map

### C++ (`src/rmc`, headers `include/openmc/rmc`, C API mostly in `correction_capi.cpp`)

| file | key functions | role |
|---|---|---|
| forward.cpp (5.8k lines) | `long_ray_residual` | rays: T1/T2, tally-only energies, `f_cur` first-moment reference (0088) |
| | `backward_residual_s(_range)` | hybrid add-back at common states, with `cone_line` for the correction $C$ |
| | `resolve_sweep` | lane sweep, current and second moment (`resolve_current_on`, `resolve_moment2_on`) |
| | `band_sweep`, `collide_states`, `band_ray_t2(p)`, diagnostics | |
| correction.cpp (3.3k) | `two_collision_group_sums`, `two_collision_density/on_path` | exact cancellation kernels (analytic pincell paths, AVX2 run tests) |
| | `field_first_flight_rates`, `field_production` | field constants |
| | lane kernels | |
| cone.cpp (0.8k) | `ConeTable::eval` = `eval_cone` + `eval_p1` | the control's correction $C$ |
| | `cone_build`, `cone_first_flight` | in-fuel cone (0069) |
| | `cone_p1_set`, `p1_first_flight`, `p1_fission_births` | first/second moment (0089) |
| | `LatticeModel::kpsi` | lattice CV model |
| flight.cpp | | bank flights, records for cancellation |
| tracer.cpp | `CharacteristicTracer` | with the exact fast pin tracer (`--fast-pin`, 0061) |
| field.cpp | `FrozenField` | emission per region and group × lift on fine bins, `evaluate_bins` |
| residual.cpp, backward.cpp, production.cpp, channels.cpp, kinematics.cpp | | earlier estimators, production channels (`ChannelRegistry`, `sample_sampler_route`), cutoff kill, elastic image kinematics |
| path_table.cpp | | precomputed backward paths (unused with the cone/P1, which needs positions) |
| bellman.cpp, mg_control.cpp, mg_tables.cpp | | MG control and tables |

Profiling: `RMC_PROF=1` prints at exit
- `PROF addback ab_trace ab_images ab_sweep flights fl_path long_rays x2_sums … cone_line lattice_cv cone_ff`;
- `X2T first_trace on_path roots od2 …`.

### Python bindings: `openmc/lib/rmc.py` (thin ctypes wrappers; every C function has one)

Recent additions:
- `long_ray_set_fcur`
- `resolve_current_on(on, moment2)`, `resolve_current(n)`
- `cone_p1_set(q1, edges, V, lam, q2)`, `p1_first_flight`, `p1_fission_births`

### Python (`examples/rmc`)

| module | role |
|---|---|
| `stage8.py` (2.7k lines, 190 options, see `production/stage8_options.txt`) | the driver's backend and CLI: `Stage8Backend` (residual, propagate, cancel, field constants, balance, tallies, cone/P1 accumulators), `const_fixed`, `main` |
| `driver.py` | generation loop, amplitude rules |
| `long_ray.py` | `LongRayResidual.generation`: rays, hybrid add-back (proposal, importance, shadow/rim, `hyb_p1` dipole control (rejected)), T3/T4, placement, first-moment births |
| `balance_ctl.py` | `ConstantBalancer` (constants), `RayQoi` (pins L+D+B, adds the cone and P1 first-flight regional rates) |
| `cancellation.py`, `exact_*.py` | particle arrays, records, older kernels |
| `resolve_build.py`, `resolve_lo.py`, `resolve_basis.py`, `resolve_cc.py` | RESOLVE low order and the consistent field (`--p1 --p2`) |
| `band_field.py`, `data_term.py`, `mg_consistent.py`, `relift_region.py`, `fine_lifts.py`, `e2e_precompute.py`, `pipeline.py`, `problems.py` | precompute and problem definitions (`problems.matched_physics`: cutoff) |
| `shape_importance.py`, `state_shape.py` | pin-shape importance table of add-back states |
| `cone_setup.py`, `cone_model.py` | cone table and lattice model |
| `water_h1.py` | hydrogen processing for water |
| `fdiag.py`, `diagnostics.py`, `*_analysis.py`, `*_study.py` | diagnostics |

### Gates and tools (`examples/rmc/gates`, 56 scripts)

| script | what it checks or measures |
|---|---|
| `pin_fom.py REFGLOB T_ANALOG RUN[.json]` | pin FOM (asymptotic and as run), σ per generation, τ, χ²/dof against analog; works on partial runs |
| `k_audit.py analog/rmc` | eigenvalue offsets with batch-means errors, field-only k, bank share |
| `tc2_lab_gate.py`, `lane_gate(_h).py`, `placed_gate.py`, `birth_gate.py`, `x2_group_lab.py` | binned exactness gates of the reweighting kernels |
| `cone_gate.py`, `cone_addback_gate.py`, `hybrid_gate.py`, `backward_gate.py` | known-integrand gates of the add-back and its corrections |
| `p1_field_lab.py`, `defect_split.py`, `defect_pn.py`, `injection_control_lab.py`, `field_lab.py` | defect laboratories (fixed states, many lines): defect structure, P_N fits, current |
| `bsplit_classes.py` (+ `RMC_B_SPLIT`) | lineage split of the bank's pin variance |
| `make_shadow.py` | shadow proposal table |
| `resumable_job.sh` | restart-safe job wrapper (= `production/job.sh`) |

---

## 8. Running

Production wrappers (transcribed from the working session's scripts; smoke-tested for water at 0090; check the others with a 2-generation run before long use):

    bash examples/rmc/production/run_water.sh NAME [--seed-base S] [--active N] [extra]
    bash examples/rmc/production/run_g30.sh   NAME ...
    bash examples/rmc/production/run_fast.sh  NAME ...
    # restart-safe:
    bash examples/rmc/production/job.sh NAME $ROOT/water/tq 50 bash examples/rmc/production/run_water.sh NAME

Typical wall times (one core): water about 35 min for 16+40 generations; g30 about 30 min for 30+120; fast about 33 min for 30+150.

Evaluate:

    python examples/rmc/gates/pin_fom.py "$ROOT/water/tq/refc_51*.json" 100 $ROOT/water/tq/NAME
    # → n, s (σ per generation), tau, t_gen, pin FOM asy/run, chi2/dof
    python examples/rmc/gates/k_audit.py rmc --kref 1.31958 $ROOT/water/tq/NAME.json

Conventions:
- **"pin FOM asy"** $=\mathrm{pinA}^2\,T_a/(s^2\tau/100\cdot 120\cdot t_\mathrm{gen})$. It compares the asymptotic per-generation cost with one analog replica of 120 active batches.
- **"run"** uses the whole wall time including inactive generations.
- 40 active generations give the FOM to about ±35 % (variance ±22 % plus τ). Differences below that are not resolved. Use back-to-back same-session pairs, and a second seed before claiming a gain.

Key options (full list in `production/stage8_options.txt`):

| option | meaning |
|---|---|
| `--variant band_lr` | the residual iteration with long rays |
| `--exact-fission --exact-scatter --exact-general --x2 S D G --x2-label --x2-per-decade N --x2-order fsr` | exact cancellation (two-collision and fission births) |
| `--x2-alternate` | **required for exactness**: every reweighting on alternate generations (chained-reweighting bias otherwise, 0059) |
| `--hybrid D T1 NZ M` | traced hybrid add-back: depth D cm, tangent-linear on, NZ states, M lines |
| `--hybrid-t34 0.5` | absorb T3+T4 of tag s into the states |
| `--hybrid-shadow`, `--hybrid-rim`, `--hyb-floor` | state proposal components (exact) |
| `--state-importance FILE` | pin-shape importance factor of the state proposal (0072/0081) |
| `--lattice-cv Mg --lattice-cv-tau T` | lattice-model control variate of the add-back lines (0069) |
| `--cone 1.0` | in-fuel cone correction of the control (0069) |
| `--field-p1 q1_sub.npz` | current-carrying field (0089); `--field-p1-births`, `--field-p1-emax`, `--field-p1-fuel`, `--field-p2` |
| `--lr-fcur control_J.npy` | first-moment control of the fission tag's T2 (0088) |
| `--lr-qoi-k 32`, `--lr-qoi-fissile`, `--qoi-mix` | tally-only energies of the pins' difference term (0068/0082/0084) |
| `--resolve-field DIR --fixed-control control.npy` | the consistent RESOLVE field (0058) |
| `--const-fixed FILE` | fixed field constants (0083) |
| `--amplitudes blend --amp-gamma 0` | fixed amplitude rule (0063) |
| `--N-B`, `--N-delta` | bank size and flights per generation (300k for water, 100k for the cheap g30/fast generation; 0050s "flight count" finding) |
| `--flight-systematic` | systematic parent selection |
| `--inactive`, `--balance-reset`, `--active` | eigenvalues on thermal lattices need ≥ 30 inactive generations (start-up transient, audit addendum); the water pin studies used 16 |

Environment-variable diagnostics:

| variable | effect |
|---|---|
| `RMC_PROF` | profile printed at exit |
| `RMC_ROWS_JSONL`, `RMC_QOI_SNAP` | partial output |
| `RMC_B_SPLIT` | lineage split of the bank's pin variance |
| `RMC_HYB_DUMP`, `RMC_HYB_DUMP2` | dump add-back states |
| `RMC_INJ_DIAG` | injection components |
| `RMC_X2_DUMP` | dump two-collision candidates |
| `RMC_DIAG_ZERO_ADDBACK` | biased diagnostic only |
| `RMC_XL_BACK` | backward check of the constants |
| `RMC_CV_GOUT` | lattice CV output |
| `RMC_TRACEMALLOC` | memory snapshot |

---

## 9. Exactness checklist (read before changing anything)

Every one of these was violated once and found only by comparison with analog. A change is not done until its run agrees with a hashed-seed analog reference (k within errors, pin χ²/dof ≈ 1.4–1.5 like the baseline) and any new kernel passes a binned gate.

1. **Controls and proposals fixed before the generation's samples.** Running estimates must be lagged (built from earlier generations only). Constants used only to *score* may include the current generation.
2. **The same control amplitude everywhere.** λ in T2's subtraction equals λ in T3/T4 and in the add-back.
3. **Every component of the field reaches every consumer.** A correction $C$ added to the field's emission (cone, first moment, any future scalar correction) must appear in all of these:
   - the add-back lines' integral of its uncollided flux;
   - the state term $-a_sC$;
   - its first-flight production and loss constants;
   - its regional fission rates in the pin tally;
   - **the fission births of its flux**, injected as tag `f`.
   Without the births, the balance stays right but 1.2 % of water's fission source took the field's shape (pin χ² 1.85, patch 0089).
   The add-back carries elastic scattering only, so $C$ must vanish where other scattering channels exist (inelastic, S(α,β)). This is why `--field-p1-emax` is 40 keV and why the library has no inelastic data.
4. **Reweighting chains.** The mixture reweighting kernels assume the intermediate particle between record and candidate carries its analog weight. Run every reweighting on alternate generations (`--x2-alternate`), or carry the intermediate's ratio (about 10× the cost). The bias was 0.3× the field's eigenvalue error on poor fields (0059).
5. **Smooth-parent kernels group by quantities fixed before the parents' own sampled variables.** Grouping births by their own energy biased the mixture (0080).
6. **Physics domain.** Analog and RMC must kill neutrons below the field's energy floor identically (0079). Neutrons below the floor were missing from the binned terms: +1250 pcm on water (0066).
7. **Placed particles must not be marked as placed** (`pk=1`) unless their law is "uniform in the region, flat in the cell, isotropic, constant weight". Add-back states and births use `pk=0`.
8. **Start-up transient.** The offset after N inactive generations is about field error × $e^{-N/\tau}$, with τ ∝ collisions per neutron. g30 needs 30–40 inactive generations, which explains its old −57 pcm.
9. **References** from hashed seeds and runs long enough for batch means. Errors from 24 generations were understated about 3×.
10. **Fixed files follow the field.** Rebuild `const_fixed.json`, the cone tables and the importance tables when the field changes.
11. **Code edits in the add-back's T3/T4 block.** A block inserted between `terms['s'] = ()` and `self._hy_t34 = None` made runs without it place *and* absorb tag-s T3+T4 (0088 round). After any edit there, check `s_T3_abs`, `s_T4_abs` and the eigenvalue.

---

## 10. Status by lever (details and numbers in the synthesis report)

Adopted (in the production wrappers):
- consistent RESOLVE field;
- traced hybrid add-back (d = 16) with shadow and rim;
- lattice CV and cone;
- importance-weighted state proposal;
- tally-only ray energies;
- fixed constants and fixed amplitude rule;
- 300k flights (water);
- alternate-generation exact reweighting with x2 (6, 9, 32) at 40 bins per decade;
- defensive proposals (fast);
- fission-tag current;
- current-carrying field with births (water).

Rejected or neutral, with the reason:

| lever | outcome | reason |
|---|---|---|
| binned netting | rejected | biased |
| T2 controls (P1, linear, tables) | rejected | ≤ 14 % |
| telescoped tally (`fresh_cv.py`) | rejected | needs ~1e9 particles |
| per-lineage phase bit | neutral | weaker than alternation |
| larger banks | neutral | |
| splitting heavy points | neutral | |
| residual-proportional sites alone | neutral | |
| analog completion region | rejected | bank weight ×3 on g30 |
| importance-scored eigenvalue estimator | neutral | gain 0–1.5 |
| add-back first-moment dipoles (`--hyb-p1`) | rejected | dipoles return more weight than they remove |
| P2 field part | rejected | no injection reduction, χ² 2.4 untraced |
| current-carrying field on graphite 3.0 cm | neutral | injection −4 %, pin FOM 1.41 → 1.49 in one session (within noise), time +10 % |
| scale 1.5 on the first moment | rejected | worse |
| parameter scans (x2 order, depth, states) | neutral | within noise |

---

## 11. Open threads (ordered by expected value)

1. **Add-back line noise in water.** With the first moment in the field, the noise of the 16 lines per state is a larger share of the fresh states' second moment (it was 0.41 before). Candidates:
   - more lines on the importance-heavy thermal states only (state-dependent M);
   - an analytic first-collision estimate of $K\tilde\psi[C_1]$ (the correction is a known table, so its line integral can be a deterministic quadrature over a few directions).
2. **Scalar correction of the field per region and coarse energy** (lever for g30 and fast, where the first moment is 0.1 % of the emission and removes only 4 % of the g30 injection). Use the same correction slot as the cone and the first moment, with all consumers including births (§9.3). Learn it from the inactive generations' add-back states and freeze it before the active ones.
3. **Fast-lattice offset −52 ± 16 pcm** on field `cc` only. Build a zero-emission gate: field amplitudes 0, so T2's control part plus T3+T4 have expectation zero. Compare the control in the rays with the control behind the placed terms.
4. **Cheaper two-collision cancellation.** A third of water's time, and 87 % of that is the on-path density integral (`X2T on_path`). Tabulate or bound that integral, and enable every-generation reweighting if it gets cheap.
5. **Self-consistent current in RESOLVE.** The lane sweep's current is that of the scalar field. A P1 fixed point (anisotropic sources in the sweep) would make $Q_1$ consistent and might gain more.
6. **Realism.** S(α,β) thermal scattering and inelastic scattering need add-back kernels for non-elastic laws (the backward image construction assumes elastic two-body kinematics), and full-core scale needs per-material tables instead of per-region ones.
7. **Pushing.** The 47 local commits are not on GitHub. Ask the user before pushing.

---

## 12. Working with the user

- **Exact, unbiased methods only.** Any gain must be shown together with an analog comparison. Be honest: correct earlier claims explicitly when new data contradict them (the user values this).
- **Reports.** Formal LaTeX in the established style. The template header is in any `/home/claude/plan/RMC_*_Report.tex`.
  - **Prose:** flowing, few semicolons, no colon-then-explanation constructions, no short negating sentences ("It is not."), short formal section titles (no results in titles).
  - **Tables:** quantities as rows, methods or problems as columns.
  - **Abstracts:** the last third or more on practical implications.
  - **Conclusions:** concepts and takeaways for developing algorithms, not a restatement.
- **Deliverables each round:**
  - compile the PDF (`pdflatex` twice);
  - upload the `.tex` to the project under `claude/` (Projects `project_write` with `local_path`);
  - send the PDF and the patch file to the user;
  - add guide notes;
  - commit and format the patch.
- **Memory** of this project lives under `/projects/019f22b0-058c-750c-b63f-20c319d75ef8/`. `learnings-and-principles.md` there holds the user's established limits and preferences.

---

## Appendix A. Patches since the last large report (Methods and Limits, patch 0050)

| patch | content |
|---|---|
| 0046 | fast backward trace with control-variate roulette, paired backward source estimator |
| 0047 | matched field amplitudes, per-tag production constants, backward weight-tail gate |
| 0048 | hybrid forward control (depth-limited band and tangent-linear T1 controls, common-state add-back) |
| 0049 | carve-out backward, lifted and cosine-importance birth states, sign-balanced groups |
| 0050 | flight diagnostics (lineage, age, clustering), systematic flights, residual site densities, adaptive lane energies |
| 0051 | load-balanced field constants, active QOI averages, MG field (relift, collision-matched control, MG adjoint) |
| 0052 | field lab (injection by term, binned residual norm), per-region MG control splits |
| 0053 | per-(lane, region) CE/band/flat production tallies, `tally_lab.py` |
| 0054 | paired (bidirectional) long rays sharing lane energies, lane production constants |
| 0055 | incident-first near part with rotation and reflection symmetrization, mass-proportional site counts |
| 0056 | T3+T4 absorbed into the hybrid add-back, direction-ordered x2 records, chord-exponential sites |
| 0057 | expected-value and track-length bank tallies for regional rates, RESOLVE low order (common-basis lanes, lane sweep, eigen solve, field) |
| 0058 | consistent field from the RESOLVE control (`resolve_cc.py`, sub-bin T4, `--fixed-control`), hybrid lane kernel |
| 0059 | exact alternate-generation reweighting (`--x2-alternate`) |
| 0060 | traced-hybrid add-back studies: all-image add-back, resonance-shadow proposal |
| 0061 | exact fast tracer for axially invariant single-pin cells (`--fast-pin`) |
| 0062 | surface-shell batch for the add-back (`--hybrid-rim`) |
| 0063 | blended amplitude rule (`--amplitudes blend --amp-gamma`) |
| 0064 | per-lineage phase bit (`--x2-bit`) |
| 0065 | noise-source diagnostics and estimator variants |
| 0066 | water-moderated pincell and the neutron energy cutoff |
| 0067 | defect diagnostics for the field's representation |
| 0068 | tally-only ray energies for the pins' difference term, martingale control of analog histories |
| 0069 | in-fuel cone correction of the control, lattice-model control variate of the add-back |
| 0070 | lattice model collided emission (`kpsi`), eigenvalue error ingredients, defect laboratories |
| 0071 | bank lineage-class split of the pin tally (`RMC_B_SPLIT`) |
| 0072 | pin-shape importance table for the add-back proposal |
| 0073 | path-tally cross-section cache, transposed lifts, monotone root search, split add-back line, conditional bank tally |
| 0074 | two-collision kernel: analytic pin-cell paths, per-record runs, Newton roots |
| 0075 | two-collision kernel: AVX2 run tests, reuse of micro cross sections |
| 0076 | two-collision gate on the production path |
| 0077 | lattice pitch and mesh by environment, compact MG band split, randomized lift SVD |
| 0078 | analog completion region (exact iteration above E_c, analog below), field cut tool |
| 0079 | data-floor cutoff for every problem (`RMC_CUTOFF`) |
| 0080 | fission births and signed table laws as smooth parents, completion-entry controls |
| 0081 | importance-weighted add-back on other pitches, telescoped-tally constants, run snapshots |
| 0082 | fissile-only tally records, smoothed importance table, defensive importance mixture |
| 0083 | fixed field constants (`--const-fixed`), cone constants in k_final, FAST-8 and the fast lattice |
| 0084 | defensive proposals (`--qoi-mix`, `--hyb-floor`, `--ray-floor`) |
| 0085 | current tally in the lane sweep, first-moment elastic tables, `resolve_cc --p1`, `p1_field_lab` |
| 0086 | eigenvalue audit gate (`k_audit.py`), hashed-seed fast reference |
| 0087 | backward-only constants check (`RMC_XL_BACK`) |
| 0088 | fission-tag current control (`--lr-fcur`), add-back first-moment control (`--hyb-p1`), resumable runs, scan notes |
| 0089 | current-carrying field (`--field-p1`) through add-back, constants and fission births, second-moment option |
| 0090 | this guide, the `production/` wrappers and the options reference |

## Appendix B. Reports since the last large report (project `claude/` namespace)

These were written in chronological order, one per round.

| reports | topics |
|---|---|
| Improvements | the importance-scored eigenvalue |
| Field_Lab_Findings, Control_Split, Pairing_Clustering, Proposals_Theory | MG field, controls and proposals |
| Bank_Weight, Pins_Resolve, Consistent_Lane, Chain_Exactness | RESOLVE, the consistent field, the alternation fix |
| Injected_Weight, Fast_Tracer, Addback_Clustering, Amplitude_Split, Noise_Budget, Noise_Sources | traced hybrid, shell, amplitude rule, noise budget |
| Water_Benchmark, Field_Defect, Martingale_Control, Lattice_Control, Path1_Assessment | water, defect floor, cone, lattice CV |
| Efficiency_Theory, Flight_Count, Unit_Cost, Cancellation_Kernel, Kernel_Floor | the efficiency theory, the flight count, costs |
| Exactness_FOM, Spectrum_Dependence, Floor_Completion, Convergence_Completion (local only) | exactness, spectra, the cutoff, completion |
| Birth_Pairing, Importance_Addback, Difference_Term, Spectrum_Range, Tail_Coverage, Field_Current | importance proposal, fast lattice, current |
| Eigenvalue_Audit (+ Addendum), Current_Controls_Scans, Current_Field, Synthesis | |

The synthesis report is the one to read first.
