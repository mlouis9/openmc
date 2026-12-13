# Residual Monte Carlo in the OpenMC fork: guide for a continuing agent

**Branch `rmc-second-moment` (this workspace): state at patch 0108 (13 December 2026); read §10i–10l first for the Phase A variance theory and the agreed next step.** Base text: state at patch 0094 (8 December 2026). Updated after patches 0091–0093 (correlated statepoints, the twin, RQMC and line allocation); the new material is in §1, §2, §8, §9 (items 12–16), §10, §11, §13 and the appendices. This guide replaces `RMC_Continuation_Guide.md` as the entry point. The older guide is kept for its round-by-round notes on patches 0083–0089 and for the history before patch 0044.

Read this guide in order the first time. Sections 1–3 tell you what the method is and where it stands. Sections 4–8 tell you how to rebuild and run everything. Section 9 is the exactness checklist, which you must not skip. Sections 10–12 cover what is open and how to work with the user, and §13 is the workflow for differences between compositions (correlated statepoints, the twin). The scientific synthesis of patches 0051–0089 is `claude/RMC_Synthesis_Detailed_Report.tex` (54 pp, the most complete) and its shorter version `claude/RMC_Synthesis_Report.tex` in the claude.ai project ("Improving Convergence of MC"). Patches 0091–0093 are in `RMC_Correlated_Statepoints_Report.tex`, `RMC_Correlated_Statepoints_II_Report.tex` and `RMC_RQMC_Lines_Report.tex`.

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
| water 1.26 cm (`water`) | 0.43–0.47 before 0093, about ×1.2 more with the line allocation (0093) | current-carrying field (0089); baseline 0.31–0.33 in the same session |

- **No rate improvement.** The method gives constant-factor variance reduction at Monte Carlo's $1/\sqrt N$ rate, not faster convergence. Randomized QMC states were tested in 0093 and do not change the rate (slopes −1.07 independent, −0.96 scrambled).
- **Differences between compositions** (sensitivities, depletion steps) are where the largest gains are: one population carrying two weights (the twin, 0092) gives a pin-shape difference 38× lower in variance than two independent runs at 2.4–2.5 runs' cost (14–17× analog), and a Δk gain of 2–11 (§13).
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
| branch | `rmc-continuous-forward`, **pushed to `origin` on 8 December 2026** through patch 0094 and the report sources (`dede23012`); before that origin was at `93a01ab62` (patch ≈0044) |
| first unpushed commit | `928783275` "band field, long-ray residual, exact cancellation kernels, and the T2 studies" (patch 0045) |
| patches | `/home/claude/plan/patches/0046-*.patch … 0094-*.patch`, one per commit, made with `git format-patch -1 --start-number N -o /home/claude/plan/patches`; the user also has them as a zip (`RMC_patches_reports_0094.zip`) because the project's knowledge store is near its size limit |
| build | out of tree in `build/`; `openmc/lib/libopenmc.so` is the copy the Python bindings load |

**Fresh clone:** `origin/rmc-continuous-forward` holds every commit through 0094, so no patches need applying. The patch files remain as a record. **Never push without being asked.**

**Commit convention.** Commits end with:

    Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
    Claude-Session: https://claude.ai/code/session_01FzAPB65PndTQidFao44iBR

(Use the attribution of the session you are in.) Each round produces one patch file, numbered consecutively. The next number is **0096**.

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
| correlated-statepoint runs (0091–0092) | `/home/claude/vwork/crn` (band partition `bp_node.npz`, constants `cr_*.json`/`ct_*.json`, run rows, analysis in `ana2/`) |
| RQMC and line runs (0093) | `/home/claude/vwork/rq` (laboratory outputs `lab*.npz`, state dumps `lab*_dump.npz`, two-collision dump `x2dump_w.npz`, queue scripts) |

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
| `RMC_NUC_SCALE` | e.g. `U235:1.02` | multiplies a nuclide's atom density in the fuel (the perturbed composition of §13) |
| `RMC_BAND_PARTITION` | `.npz` path | freezes the band partition (the reference material per group otherwise depends on composition, 0091) |
| `RMC_KEYED=1` | | lineage keys for flights, comb and reweighting groups (0092) |
| `RMC_SHARE_SAVE` / `RMC_SHARE_LOAD` | directory | save / load the lagged proposal statistics at each synchronization point (0092) |
| `RMC_TWIN`, `RMC_TWIN_CONST` | `U235:1.02`, constants file | the twin composition carried as a second weight (0092, §13) |
| `RMC_TWIN_PAIR=0` | | disables pairing of the twin's residual sites with the reference's (on by default) |
| `RMC_TWIN_LINEAR=1` | | linear twin: the reference's normalization for the twin (0093) |
| `RMC_LINE_VAR=1` | | per-state line variances recorded without the allocation |

**Build (C++ changes).**

    cd /home/claude/ommc && source examples/rmc/production/env.sh
    mv openmc/lib/libopenmc.so openmc/lib/libopenmc.so.old_X   # never overwrite the .so in place: a running job maps it
    make -C build -j2 libopenmc                                  # copies the new library to openmc/lib/

Python-only changes need no build. The working session used `cd build && make` (all targets) followed by `cp lib/libopenmc.so ../openmc/lib/`, always after moving the old library aside.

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
| | `backward_residual_s(_range)` | hybrid add-back at common states, with `cone_line` for the correction $C$; per-state line counts, rotations and line-variance output through `lineopt()` (`LineOptions`, 0093), `stratified_directions_u` |
| | `resolve_sweep` | lane sweep, current and second moment (`resolve_current_on`, `resolve_moment2_on`) |
| | `band_sweep`, `collide_states`, `band_ray_t2(p)`, diagnostics | |
| correction.cpp (3.3k) | `two_collision_group_sums`, `two_collision_density/on_path` | exact cancellation kernels (analytic pincell paths, AVX2 run tests) |
| | `field_first_flight_rates`, `field_production` | field constants |
| | lane kernels | |
| cone.cpp (0.8k) | `ConeTable::eval` = `eval_cone` + `eval_p1` | the control's correction $C$ |
| | `cone_build`, `cone_first_flight` | in-fuel cone (0069) |
| | `cone_p1_set`, `p1_first_flight`, `p1_fission_births` | first/second moment (0089) |
| | `LatticeModel::kpsi` | lattice CV model |
| flight.cpp | | bank flights, records for cancellation; lineage-keyed flight streams (`flight_keys`, 0092); the twin (`TwinSpec twin()`, likelihood ratio $\rho_\nu e^{-\Delta\tau}$, twin records `f_dt/f_pt/f_at`, outcome loss `f_x` and nuclide `f_nuc`, twin EV pin tally `region_nf_ev_t`) |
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
- `set_flight_keys`, `set_twin`, `twin_records`, `twin_extra`, `flight_records` (0092)
- `set_line_options(n, count, rot, want_var)` (0093)
- `long_ray_set_fcur`
- `resolve_current_on(on, moment2)`, `resolve_current(n)`
- `cone_p1_set(q1, edges, V, lam, q2)`, `p1_first_flight`, `p1_fission_births`

### Python (`examples/rmc`)

| module | role |
|---|---|
| `stage8.py` (2.7k lines, 190 options, see `production/stage8_options.txt`) | the driver's backend and CLI: `Stage8Backend` (residual, propagate, cancel, field constants, balance, tallies, cone/P1 accumulators), `const_fixed`, `main` |
| `driver.py` | generation loop, amplitude rules (`BankFeedbackAmplitudes`, 0093), keyed resampling, dispatch to the twin |
| `crn.py` | lineage keys (`mix`, `unit`, `injection_keys`, `child_keys`), keyed comb (`resample`), keyed groups, sharing of lagged statistics (`share`, with a sentinel for absent attributes) |
| `twin.py` | `Twin` (second composition: densities, constants, cone, `RayQoi`), `generation` (both residuals, pairing of residual sites, mixture flights, mixture comb, separate or linear normalization), `k_final` |
| `long_ray.py` | `LongRayResidual.generation`: rays, hybrid add-back (proposal, importance, shadow/rim, `hyb_p1` dipole control (rejected)), T3/T4, placement, first-moment births; RQMC points (`_rqmc_points`), line allocation (`_line_counts`, `_line_stats_update`, `_line_key`), `generation_index` |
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
| `crn_pair.py rmc R1 T1 [...] / analog DIR E_R E_T / twin RUN.json` | gains of a correlated difference against independent runs ($\Delta k$, pin shape), per-generation correlations; `crn_scripts/` holds the run and analysis scripts of 0091–0092 (`twin_run.sh`, `base_run.sh`, `q_ks.sh`, `comp.py`, `twcomp.py`, `table.py`) |
| `analog_crn.py` | analog pairs with shared seeds |
| `rqmc_lab.py OUT --at G --tests rate,seq,dump --modes iid,sys,rqmc,rqmcL,iidA,iid32,iidmuJ -- <stage8 args>` | fixed-field laboratory of the add-back's fresh states: rate against state count, sequences over generations, line allocations, per-state dumps with line variances and responses; `rq_scripts/` has `lab.sh`, `alloc.py` (allocation analysis of a dump) and `cmp.py` (per-run pin noise, τ, k error, time) |
| `x2_bench.py WORK DUMP OUT --sub N --fast-pin ...` | offline timing and sums of the two-collision kernel on a dumped generation (`RMC_X2_DUMP`, `RMC_X2_DUMP_GEN`) |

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
| `--hybrid-lines R MMIN MMAX START` | line counts per (material, energy cell of 4 per decade) ∝ $l^{R/2}$ from lagged importance-weighted line variances, mean M of `--hybrid`; `1 4 64 4` in the water production wrapper since 0093 |
| `--hybrid-rqmc gen|seq` | scrambled Sobol' add-back states and line rotations (exact, no gain; not with the twin's snapshots, whose deep copy skips the Sobol engine) |
| `--amplitudes bankfb --amp-gamma G` | fixed rule plus G × the bank's signed tag sums (exact, no measured effect) |
| `--mu-is J` | cosine importance of the add-back lines (no gain in water) |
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
| `RMC_X2_DUMP`, `RMC_X2_DUMP_GEN` | dump two-collision candidates of the N-th reweighting call |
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
12. **Frozen band partition for any change of composition.** The band partition chose its reference material per group by the largest Σt range, so a 1–2 % U-235 change switched it and the step's injection rose from 0.23 to 7.9 (0091). Use `RMC_BAND_PARTITION` from the node.
13. **Twin records book the complete collision outcome.** The bank's net loss is absorption less the gain of multiplying scatterings plus the weight killed below the cutoff. The first twin run booked $\Sigma_a/\Sigma_t$ only and read $k$ 185 ± 48 pcm low (0092). The likelihood ratio of a collision is $\rho_\nu e^{-\Delta\tau}$ and multiplies every booked term.
14. **Twin support.** The flights are sampled under the node's composition, so a nuclide present in the step and absent at the node (Xe, Pu after a fresh-fuel step) has no support. A depletion twin needs flights under a defensive composition that contains every nuclide of both.
15. **Shared or allocated quantities are lagged.** Shared proposal statistics (`RMC_SHARE_LOAD`) are exact because the node's statistics of generation n depend only on earlier generations. Line counts must be fixed before a state's lines are drawn: a count chosen from the state's own lines biases its mean.
16. **The twin's constants.** The twin runs use `--const-fixed` for both compositions (`RMC_TWIN_CONST` for the step), no `--exact-fission` and no P1 field (`crn_scripts/twin_run.sh`). The constant sampling does not depend on the run seed, so constants are a common error of all seeds.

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
- current-carrying field with births (water);
- line allocation per (material, energy cell) (water, 0093);
- for differences between compositions: the twin with paired residual sites (0092, §13).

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
| randomized QMC states and line rotations (0093) | no gain | slopes −1.07/−0.96, line noise iid per state, integrand rough |
| line counts ∝ σ/|D| (first allocation rule) | rejected | wrong optimum, halves the FOM; use $\sqrt{l}$ |
| cosine importance of the lines (`--mu-is`) in water | no gain | line noise unchanged |
| bank-feedback amplitudes (`bankfb`) | no effect | k error 27/50/22 vs 48/29/23 pcm |
| self-consistent current, scalar field correction | not built | oracle bounds: current already equals the best P1 fit; scalar removes 2 % in water |
| run-level CRN (shared seeds only) | small gain | pins 1.3–1.4; add-back states and bank decorrelate |
| shared proposals + lineage keys (two runs) | adopted for two-run differences | pins 2.5–2.6 at no cost |
| twin with separate residual particles | superseded | gain 1.8–1.9 |
| linear twin | inconclusive | Δk errors 18/14 vs 9/28 pcm |

---

## 10b. Second-moment budget (patch 0095)

`bash production/run_g30_sm.sh NAME` then `python gates/sm_budget.py $ROOT/g30/tq/NAME.json --lags 8`.
- The population's importance $M=\sum w g$ is booked after injection, flights, reweighting, normalization and comb; the increments telescope to the pin shape for any $g$ (diagnostic only, runs are bit-identical with and without it).
- Tables: two independent half-tables (192 histories per region and energy bin and half, 8-fold symmetry pooling, 547 s on g30); covariances are cross-table, which removes table noise. A single 48-history table had a Bellman slope of $-0.89$ and is useless. $V$ must be the collision tally of whole histories: `propagate_aux`'s `region_nf_ev` covers only part of a multi-flight history ($k_F$ 0.016).
- The residual's amplitude term $(a_n-b_n)Q$ is the largest per-generation increment and telescopes ($d_{n+1}\propto$ the previous normalization error); `sm_budget.py` regresses it out before the white budget.
- g30 (rebuilt from NNDC ENDF/B-VII.1 in this round): flights 66 %, rays' D 25 %, add-back state sampling 14 % (0.29 × iid), comb 2 %, reweighting 0 exactly; white asymptotic 4.59e-5 vs measured 4.4–5.0e-5. Doubling N_B, N_delta: predicted 0.69–0.73, measured 0.88–0.93; half of the flights' term is injection-bound (most likely fresh states' direction, which the isotropic table cannot resolve). FOM ×0.87.
- `gates/pin_fom.py` clamps τ ≥ 1, which overstated g30's asymptotic variance by 13 % (pin series lag-1 autocorrelation +0.05).
- Next: two direction bins (toward/away from the pin) in the table; split the flight increment by parent age; the same budget on water.

## 10c. Second-moment theory and design study (patch 0096)

`python gates/sm_design.py $ROOT/g30/ana/analog_summary.json RUN.json ...` gives σ²_∞ (batch means ± SE that keeps the pins' correlation, Sokal unclamped), t/gen, FOM vs analog, white budget, control results. `gates/sm_lookahead.py RUN.json` re-books the bank with the expected pass (needs `--sm-control J`).
- Analog g30: 17 replicas, 20k × 100 active, relvar 6.755e-6, 173.5 s active, k 1.12642 ± 0.00013. Production FOM 2.20 ± 0.22. One run's σ²_∞ has ~10 % SE, so FOM differences < 25 % are not resolved; use the white components and record predictions before runs (`$ROOT/g30/tq/results_variants.txt`).
- Bank control (children or full flight, `--sm-control 4`): unbiased, variance ×1.21–1.22, FOM ×0.65. Given the bank's directions the flights carry 0.30e-5; the flight term is the bank's direction composition (formation 3.44e-5).
- Direction diagnostic (env `RMC_SM_ANTI=FILE.jsonl`, `RMC_SM_ANTI_J`, with `--sm-control`): per distinct state, isotropic-direction variance of the look-ahead value. g30: composition 4.43e-5 = fresh add-back 2.39 (3600 states, comb concentration ΣW_s²/Σw² = 6.9, odd fraction 0.65 → antithetic ×0.69) + aged scattered 2.03 (odd 0.49, no antithetic gain).
- Variants (FOM ratio to baseline): no state importance ×0.077 (!); no lattice CV ×0.49 (flight ∝ (Σ|w|)²); 3000×32 states ×0.69; 12000×8 ×0.86; 500 rays ×0.85 (D halves); 64 tally energies ×0.98; no cone ×0.93; N_B 2e5 ×0.87. Add-back sampling ∝ 1/N_z (line noise negligible).
- `gates/sm_state_prop.py` + `--state-importance FILE` with `region_table`: the all-generation, direction-averaged importance halves add-back sampling but FOM ×0.84; the proposal must follow |r| sqrt(E_Ω m²) (the production one-generation table does, implicitly).
- Water: precompute rebuilt (`$ROOT/water`), but production at N_B 3e5 spent 365–527 s per alternate generation in `two_collision_sums_g`, and N_B 1e5 had Σ|w| rising 5 → 8.4 through the inactive phase; neither finished. The water sm table had k_F 1.41 vs k 0.92 (table builder's history response wrong on water). Both must be fixed before the water budget.
- Next: antithetic add-back directions; a proposal table of E_Ω m² per region/bin; K directions per add-back position with M/K lines (bound: half the variance).

## 10d. Variational double residual (patch 0097)

`bash production/run_g30.sh NAME --vr-adjoint $ROOT/g30/vr/u_cap_p1.npz [--vr-J 16] [--vr-trace 2 2]` then `python gates/vr_analyze.py $ROOT/g30/tq/NAME.json --C0 $ROOT/g30/vr/C0_plain.json [--active N]`.
- Response: fuel capture per neutron produced, Z = C - R P. `vr_adjoint.py` builds the low-order generalized adjoint (source Sigma_c 1_fuel - R nuSigma_f, orthogonal to the rays' forward flux; <u, Q_0> = 0 fixes the fundamental part and removes the amplitude term) on 600 fixed rays (forward eigenvalue, GMRES, current sweep; P1 u1 = -3 J / V), 84 s. Built at startup if the file is missing (`--vr-build-only` to stop there).
- Scoring changes no particle (diag['vr']): expected pass per bank particle (P1/P0 tables in one pass, capture + nu-fission tally mode 'both'); children's directions get the reflection sign flips of the segment (before the fix the P1 part was biased); `--vr-trace M J` traces u along lines (7.4 s/gen, no gain).
- Add-back = u-sum of the injected particles => variational = plain + bank increments in u-units (telescoping closes to 1e-17). g30 results (x1e-5, per gen): plain 7.1-7.3 (tau 7-9), variational 3.3-5.3 (tau 2-4), paired ratio 0.52 +- 0.29 over 400 gens; with u in the add-back proposal (`--state-importance $ROOT/g30/vr/state_u.npz`, gates/vr_state_prop.py) variational 2.1. Per particle no cancellation: sum w^2 s^2 / sum w^2 a^2 = 1.22-1.28 (J=16 and traced u don't help): s = (a_CE - a_MG) - (B_MG - B_CE)^T u with u ~ 10 a. Needs a CE-consistent adjoint.
- R_0 (frozen field's CE capture) is the bottleneck: per-point CV ~25 (resonances x direction); 80M points (2989 s, `--vr-r0 OUT 1600 50000`) give 0.27 %. The lifted control's quadrature L_c is off its sampled mean by 7 sigma: do not use the controlled value (C0_plain.json holds the plain one).
- Analog capture (gates/analog_capture.py, $ROOT/g30/anacap): R 0.456744 +- 0.000076, relvar 4.70e-7 per replica, 162 s. FOM of the correction alone 0.09 (plain) to 0.16-0.26 (variational); with R_0 < 0.01.

## 10e. Tandem lane adjoint and U-238 capture (patch 0098)

`python vr_resolve.py --work $ROOT/e2e/g30 --mg-lifts $ROOT/g30/relift/lifts_sweep10.h5 --resolve $ROOT/g30/r2 --out $ROOT/g30/vr2/u_resolve.npz` (env of run_g30.sh, 240 s), then `bash production/run_g30.sh NAME --qoi-capture U238 --qoi-alloc 8 256 --const-fixed $ROOT/g30/const_fixed_u238.json [--vr-adjoint $ROOT/g30/vr2/u_resolve.npz --vr-J 4]` and `python gates/vr2_analyze.py $ROOT/g30/tq/NAME.json` (analog: `gates/analog_u238.py`, $ROOT/g30/anau238, needs RMC_PITCH=3.0).
- Tandem adjoint: `resolve_sweep_tandem` runs a backward pass on the forward pass's recorded segments (transposed crossings, same factors); forward unchanged to 6e-15, bilinear 7.6e-4 (dead zone), +0.39 sweep per adjoint. GPT adjoint of Z = C_U238 - R P deflated <u, E_F> = 0, fundamental for the deflation; u on regions x 6000 fine bins.
- Capture QOI: `--qoi-capture NUC` switches the rays' tally-only records (field pq), RayQoi tables, the bank's EV path tally, completion and cone regional rates, xs_capture and the expected pass to the nuclide's absorption - fission. Needs `--bank-tally ev` and its own const-fixed file (1000 samples, 900 s). L (MG lifts) is 5.6 % high in the resonances, D restores it; L + D = 0.35384 vs lanes 0.35459.
- `--qoi-alloc KMIN KMAX`: K* = sqrt(v1 C_B / (V_B c1)) per generation (V_B by batch means after 40 gens), c1 from `long_ray_qoi_seconds` (0.028 s per energy). Equalizes D's variance and cost shares (0.23-0.26).
- g30 results (x1e-5 per gen; analog R 0.351184 +- 0.000069, relvar 6.13e-7, 160 s): production plain 4.91 (FOM 0.11, agrees with analog to 0.03 sigma), D term 2.2 (45 %). Variational unbiased everywhere but 2.1x plain in production; helps only with a noisy bank (0.41-0.59). Per particle s^2/a^2 = 0.84 (fresh 0.50, aged 1.26); s-term tau 4-9 = coarse adjoint inconsistency. `--vr-addback-imp` (|u| importance) and `--vr-bank-prop 0.3` raise the bank term to 15.4 / 8.5 (43 together): keep the pin-shape importance.
- Next: control-consistent adjoint (CE adjoint collision of the lane adjoint on the rays' energies); lane low part for the capture QOI; pin-resolved capture.

## 10f. Lanes on the rays and the directional lane trial (patch 0099)

Rebuild `vr_resolve.py` (it now writes `u_resolve_lanes.npz`: lane adjoint source, projections, basis U, grids). Production with lanes: `bash production/run_g30.sh NAME --qoi-capture U238 --qoi-alloc 8 256 --const-fixed $ROOT/g30/const_fixed_u238.json --qoi-lanes $ROOT/g30/r2 $LN --qoi-lanes-primary`; analysis `gates/ql_plain.py RUN.json`. Variational: add `--vr-adjoint u_resolve.npz` (flat) and optionally `--vr-lane $ROOT/g30/r2 $LN --vr-lane-mj 2 2 --vr-lane-sub 1e9 --vr-lane-inj 1e9`; `gates/vr3_analyze.py RUN.json --lane --r0 lane`. Long runs: set RMC_ROWS_JSONL / RMC_QOI_SNAP (the container restarted once mid-run); `--snap` reads them.
- Lanes on the rays (`qoi_lanes`): the frozen field's RESOLVE lanes swept on each long ray; records get sum_l U_l(E) int psi_l / E per tag; L_l = S Phi_lane with S = int Sigma U_l / E dE. D_l -0.6 % of L (MG lifts -5.6 %), variance 0.28 vs 4.7e-5 at the same records, K 25 vs 239, plain FOM 0.26 vs 0.11 (run F1). Default for depletion tallies.
- Lane line (`lane_line_u`): lane adjoint along a line, crossing matrices, per-lane roulette; matches P T^T phid / V to 1e-4 (`gates/lane_line_check.py`). The stored iterated u differs from that transpose by 2.5-8.6 % per group (coarse correction).
- F2: flat variational with lanes 1.91e-5 (ratio 0.42 +- 0.35, tau 8 -> 0.8, FOM 0.27); directional 2.80 (0.62 +- 0.54), fresh s/a 0.30 but aged 1.42, lines 37 s/gen. Floor <u,r> on injected 2.2e-5 (add-back 1.9). Fresh field states for the frozen part: ~30x noisier per state than injected; dropped.
- The vr lane pass changes the main random sequence (F1 and F2 diverge after the inactives); not yet found.
- Next: joint frozen part on the rays, tally of h + C_CE^dag u~ (table per region and fine bin) with u~ the clean transpose so the lane low part cancels.

## 10g. The variational control under replicas (patch 0100)

`python gates/vr_telescoped.py RUN.json [--r0 lane]` (telescoped form, increments, boundary) and `python gates/rep_spread.py rep1.json ... rep6.json` (run-to-run spread; runs `$ROOT/g30/tq/rep1..6`, seeds 95000-100000, lane low part + flat --vr-adjoint).
- Joint frozen part on the rays is not feasible: <|u|,Q0> = 13.1 per unit production against <u,r> = -0.004, so the lane low part would need the CE kernel's lane integrals to ~1e-5; only the residual's own paired sampler estimates <u, BQ0 - Q0>.
- y + c = y - increments + (M_N - M_0)/N exactly (closure 7e-18); M is slow (lag-1 0.98, ~15 gens) at 4 % of R, so the boundary is +-(2-10)e-4 relative at 120 gens. Batch means of y + c cannot see it; telescoped series is never below plain.
- Six replicas: plain sd 2.18e-4 (batch-means 2.41e-4), variational 1.61e-4 (ratio 0.55, not significant), paired shift -8.7 +- 3.8e-5; pooled children increment +1.5 +- 0.6e-4 of R (pass's expected children importance vs realized). Variational control not for production until the offset is found.

## 10h. Response atlas, research program Phase A (patch 0101)

Data and scripts in `$ROOT/g30/atlas` (dump.sh, chain*.sh, measured.json, gate_a.json, maps.npz). Trace nuclides: `RMC_TRACE=Pu239:1e-10,Pu240:1e-10,Pu241:1e-10,Xe135:1e-10,Sm149:1e-10` (problems.materials; no-inelastic copies added to `/home/claude/xs_noinel`). Dumps: `RMC_INJ_DUMP=PREFIX RMC_INJ_DUMP_GENS=36,...` (driver.generation: injected population and the flying bank). Laboratory `gates/atlas.py tables|states|flights|directions|comb|predict`, analog `gates/analog_atlas.py SEED OUT.npz` (~395 s each with the tallies), table `gates/atlas_gate.py ATLAS_DIR measured.json OUT.json`, maps `gates/atlas_report.py` (maps()).
- Library: `rmc.atlas_set(names, kinds)` scores EV (mode 0) or collision (mode 1, `atlas_mode`) rates of several nuclides along every flight (history mode) or the one flight; `atlas_per_site(fpos, Q)` + `atlas_get_sites` keep them per site (batched flights 0.67 ms per EV history, 0.10 collision; per-call Bank creation costs 4 ms, so never fly states one by one).
- Importance per state from two whole-history realizations + birth table (deflated, births / lambda). Fundamental rates agree with analog to 0.1-0.8 %. The sm table (`sm_g30_ab.npz`) is in the production field's region numbering, not r2's: do not compare per-pin values across fields.
- Independent-state identity overpredicts production by 17 (pin) and 4.3 (U-238 capture): do not rank levers with it in long-history lattices. Martingale budget (x1e-5 per gen): pin inj (strata) 0.22, bank flights 2.27, comb 0.35, D 1.30 -> 4.15 vs 4.58 measured (FOM 2.46 vs 2.23): Gate A passes. Capture 0.26 + 0.17 + 0.41 + 0.28 = 1.11 vs 5.0 (six replicas): fails by 4.5x; candidate missing term the x2 reweighting increment within 40/decade energy keys that span U-238 resonances.
- Where: pin shape's injection term is 88 % thermal near the fuel surface, inward; its flights term 95 % thermal, 74 % aged >= 3. Capture's injection term 70 % in 4-100 eV moderator states. Direction conditioning keeps 0.30 (pin) / 0.86 (capture) of the injection term -> Phase B conditioned injection gains at most ~20 % for pin shape on g30.
- Next: measure the reweighting increment with resolved importance on a dumped generation; run the atlas on water before building Phase B; for pin shape, the thermal aged bank's flights (--ev-rb, Phase C thermal field).

## 10i. The missing capture term (patch 0102)

Tools: `RMC_RW_DUMP=PREFIX RMC_RW_DUMP_GENS=...` (children with analog and final weights, stage8 propagate), `gates/atlas.py reweight`; `RMC_ATLAS_BOOK=OUT.npz RMC_ATLAS_BOOK_FROM=G` (identities + importance sums at every fixed point, `atlas_book.AtlasBook`, 36 s/gen), `gates/atlas_book_analyze.py`; `RMC_BANK_BOOK=OUT.npz RMC_BANK_BOOK_FROM/EVERY/R` (bank marks, own rate and production apart, `atlas_book.BankBook`, 60 s per mark with R 8), `gates/bank_book_analyze.py`. Wrappers `$ROOT/g30/atlas/{rwdump,book,bbook}.sh`. `atlas.Flyer.fly_raw` / `tables_in_session` build the birth table in a production session (2 s).
- Reweighting moved importance (capture) 7.7 +- 4.7e-5 per active gen, pin ~0: unresolved (two realizations too noisy; a mixture reweighting should only remove variance).
- Full booking telescopes to 1e-17 but per-gen products are realization-noise dominated (~4e-3 for capture injection): useless below 1e-3 without many realizations.
- Bank marks (bb2): analog importance of the production bank does not predict the bank tally (corr -0.04, mean +15 % of R vs tally -0.5 %/gen); correcting blocks with it multiplies their variance by 15-27. The atlas (analog) importance is not the production estimator's importance; patch 0101's pin-shape Gate A pass is not confirmation. Do not build end/variational corrections on analog importance.
- Water in this workspace: k 0.927 vs analog 1.320, bank weight drifting; repair before any water atlas.
- Next: lineage-keyed production importance (descendants' scores in every estimator term), then redo the budget.

## 10j. The normalization loop (patch 0103)

`RMC_ATLAS_BOOK_R=16` (two halves of eight realizations; 280 s per booked generation), `RMC_ATLAS_BOOK_TO=G`, and the children's analog weights (`backend._w_an_last`) give per-step increments resolved per generation: `flight_an` (analog flight) and `rw` (reweighting) beside inj/flight/cancel/scale/comb. Runs `$ROOT/g30/atlas/book2.npz` (damping 1), `d0.npz` + `$ROOT/g30/tq/d0.json` (damping 0).
- U-238 capture per gen: injection 1.97e-3 (!), analog flights 3.3e-5, reweighting 3.7e-6 (not the missing term), comb 7e-6, lag 1-4 covariance -5.7e-3.
- The injection importance is the amplitude loop: corr -1.00 with a_s, slope -26 (U-235 fission +4). a_n = b / f_{n-1}, so each generation injects (a_n - b) Q0 (78 units of emission) and the bank carries it back; f sd 0.20 %, lag-1 -0.44.
- --damping 0: injection variance 2.8e-7, but the lane estimator is unchanged (2.6 vs 2.2e-5; B 1.2 vs 2.0e-5, L - R f 1.3e-5 with tau 5.9). The normalization decides which term carries f's noise.
- f split (patch 0104 notes): in the F1 configuration the field's production already comes from const_fixed, so f's noise (0.20 %) is all the bank's collision production P_B; more field-production points cannot help.
- --ev-rb 4 (F1 config, run evrb4): lane estimator 1.77 +- 0.61e-5 vs 2.17 +- 0.68e-5, bank B term 2.05 vs 1.98e-5, FOM 0.33 vs 0.26 at equal cost: no resolved gain; the bank term is not first-flight direction noise.
- Booked analog-flight increment for capture (book2) 3.3e-5 is within its own noise (halves disagree in sign); the lab's 0.17e-5 and the booked value are not yet reconciled.

## 10k. Capture replica baseline (patch 0104)

Fourteen replicas of the F1 configuration ($ROOT/g30/tq/rep1-6, vr3F1, erb1-6, evrb4; queues $ROOT/g30/atlas/repq.sh, repfk.sh), compared with `gates/replica_compare.py NAME=a.json,...`.
- Pooled: mean -0.15 sigma vs analog, var/gen 1.0e-4 [0.53, 2.6e-4], FOM 0.055 [0.021, 0.105]. Batch means underestimate by ~2x (pooled bm 5.7e-5): single-run capture FOMs (F1 0.26) are optimistic. Use replicas.
- --ev-rb 4: pooled batch-means ratio 1.2 +- 0.3, not a lever.
- All replicas share a slow profile (+-0.2 % of R over the active window) carried by the bank tally, with the balance k's start-up transient (cumulative from reset 39) and the bank net weight sum_s (-0.60 -> -0.76 -> -0.62). Run means correlate 0.67 with mean sum_s; removing it cuts variance 40 %.
- `--k-update fixed --k-fixed K` (new): k at the analog 1.12648 removes the k transient but the net weight still wanders (fk1: -0.39 to -0.91, bm 1.3e-4); queue stopped after fk1.
- The net-weight feedback already exists: `--amplitudes bankfb --amp-gamma G` (0093). Patch 0105 adds `--amp-gamma-f` (fission-tag share). G = 1 on both tags is unstable (b_f +0.17, W_abs 4 -> 15 by gen 32: the fission tag's field mass is small). G_s 0.3, G_f 0 (run bfs1) is stable (W_abs 3.95) and moves the mean net weight from -0.70 to -0.47 with a smaller wander, but the block swings of the estimator remain (+-1.5e-3), batch means 5.1e-5 vs the pooled baseline 5.7e-5, and the run mean is +2 sigma of the base spread: no replicas run yet.

## 10l. Linear-noise variance theory (patches 0106-0107)

`gates/lnm.py` models the active iteration as a linear system in the bank's signed sums per cell (`RMC_CELLS=fine`: 2 tags x 19 energy bands x 10 radial classes = 380 cells), the amplitudes and the eigenvalue, driven by per-step residuals measured jointly from one production run's cell log (`RMC_CELL_LOG`, script `$ROOT/g30/atlas/clog.sh NAME` with `CELLS=fine SEED=...`). Transfer `Ka` from analog child weights (production per-parent ratios lose ~20 % to netting), scores from the atlas (`mode 2`: EV for nuclides, collision for nu-fission/absorption kinds 2-3), injection law regressed on (a_s, k) only. `simulate(..., k_mode='balance'|'fixed', K_override=k_hybrid(bf, clog, r=8), lane=True)`.
- Step equations close exactly on the cell log (scaling, comb, next bank); the open-loop pieces are right.
- Fixed k (6 replicas fk1-6, k 1.12648): var/gen 9.8e-5 vs base 1.06e-4 (ratio 1.08 [0.17, 3.9]). The model without the lane term predicted 3.2e-5: falsified.
- Cause 1 (dominant): the lane low part Ll uses the QOI-lane flux accumulated over all 150 generations (`balance_ctl.low_lane`, `long_ray.ql_I`), so its noise is a run-level offset invisible inside a run. Run-mean sd 1.87e-4 of R (as large as the bank tally's), independent of k. Patch 0107 logs each generation's own lane low part (`Ll_own_gen`); one run (cl3) predicts the offset sd 1.68e-4.
- Cause 2: the flight residual children - Ka bank carries memory along K's subdominant modes (lag-1 0.7-0.85; shuffling cl2's residuals drops the net-weight lag-1 from 0.81 to 0.31, replaying them in order restores it). The cell-averaged transfer misses the bank's within-cell composition. `k_hybrid` replaces Ka in the leading r POD directions of the logged bank by the least-squares transfer of the logged pairs.
- Full model (cl3 noises, lane term, k_hybrid r 8-20): balance 0.70-0.91 of replicas, fixed 0.79-1.02; with Ka 0.69/0.78; without the lane term 0.37/0.42. Predicts fixed ~ balance, as measured. Gate A passes for the total.
- Remaining: the model's bank+difference part is 1.3x high (2.40 vs 1.86e-4 run-mean sd) and its correlation with the lane offset +0.13 vs +0.62 measured; single-run noise estimates differ by ~2x between cl2 and cl3 without the lane term.
- Practical: about a third of the capture variance is the lane flux's statistical error over the whole run (250 rays/gen x 150 gens); it scales with the total lane ray budget, not with the active generations alone.
- Control bound: `lnm.simulate(..., proj=P)` records each step's bank innovations projected on P plus the P/L/B/D score noises in `res['zp']`; regress the run mean on their sums weighted by 1, t, t^2 (fit on half the simulated replicas, test on the other half). Bank-part variance kept: slow-subspace control with 4/8/16 POD directions 0.99/0.82/0.61; B and D white noise alone 0.82; all channels 0.46 (ceiling of any cell-resolution control or production adjoint). With a lane prior (removes ~90 % of the lane third) the best case is capture FOM ~0.15. Not built.
- What the slow mode is (cl3 cell log, POD of the bank): mode 0 (59 % of the bank's fluctuation) is the net weight of tag-s neutrons at 100 eV-100 keV in the graphite (radial classes 0.8-10 cm); modes 1-3 (32 %) are the same population with other energy shapes. It is slowing down advecting in lethargy (carbon xi = 0.158, ~44 collisions from 100 keV to 100 eV, so lambda ~ 1 - 1/44), not a decaying eigenmode. Coarse bands smear the advection, which is why the cell-averaged Ka gives 0.81-0.94 where the run shows 0.98-0.99.
- Mechanism (why analog does not have it): production RMC is a power iteration over collisions. Each collision generation normalizes by f_n (sd 0.16-0.2 %, all from the bank's P_B); the amplitudes a = b/f turn that noise into injected source (a-b)Q0 (~80 net weight per unit a_s, +-0.13 per generation); that weight slows down for ~50 generations; its capture (resonances) and its fission (thermal) land in different generations; the fission re-enters f. Analog integrates slowing down inside one fission generation, normalizes a positive population and scores capture and production in the same history. Pin shapes cancel the mode (it moves all fuel regions together); capture per production is a spectral index and does not.
- Why adjoints did not help: the variance is an artificial dynamics of the collision-generation loop, so the relevant importance includes normalization feedback, cancellation and comb. Analog/RESOLVE adjoints miss it (0102: corr -0.04), and the long-run importance of a mode with 1-lambda ~ 0.02 is ill-conditioned (an error delta-lambda is amplified ~1/(1-lambda)). Coarse deterministic transport of the bank's projection is the forward dual of the same control and would need |delta-lambda| << 1-lambda on that subspace (fine lethargy in the moderator; carbon's elastic kernel is exact in this library).
- Variance against analog at 120 generations (from FOM and costs): g30 pin shape 0.08, water pin shape 0.055, g30 capture 1.4; an RMC generation costs 10-40x an analog batch. Single-run pin FOMs may be optimistic (lane run-level noise); check with replicas. Other branch, patch 0095: fission-driven rates gain (fast 6-10), resonance capture 0.003-0.06, twin differences 11-46. The user's interest is in design QOIs (pin powers and per-pin rates in an assembly, worths, depletion differences), not intra-pin shapes; an assembly test is open.
- **Agreed next step (not started): fission-generation (history-based) flights for the residual bank**, so normalization and amplitudes act once per fission generation on a population whose slowing down is complete. The user prefers physics-motivated fixes over engineering around the mode. Intermediate test: m collisions per generation for tag-s particles (lambda -> lambda^m), m = 4 and 16. Measure W_abs (does the two-collision cancellation still find partners at the same collision stage?), exactness against analog (the 1/f scaling and alternate-generation reweighting must be re-checked, §9 item 4), and replica capture variance. Predict with lnm (k_hybrid, lane=True) first. The lane prior (FOM x1.4-1.5, straightforward) may be assumed; the slow-subspace control is deprioritized.

## 11. Open threads (ordered by expected value)

1. **Residual sampled at common points for the twin.** About 30 % of the step's injected weight comes from residual sites whose sampling density depends on the cross sections, so the two compositions draw different points from the same numbers. Draw the ray sites and the add-back emission from a composition-independent density and weight them by each composition's source. This should lift the Δk gain toward the pin gain (the unpaired third drives a slow drift of the bank's net weight, τ ≈ 15).
2. **Small core with vacuum boundaries** (3×3 or 5×5 assemblies): per-assembly amplitudes, a burnup-like multi-nuclide step with a defensive composition, the dominance-ratio effects that the pincell cannot show. The full-core projections of the 0092 discussion (pin-power differences ~5× analog, worths ~1–2×) rest on this.
3. **Line noise of thermal moderator states.** They carry 69 % of the fresh states' second moment, 75 % of it line noise. A per-state allocation would gain 2× but needs a rule independent of the state's own lines; a smoother line estimator (deterministic quadrature of the slot, analytic thermal kernel integration) is the route.
4. **Fast-lattice offset −52 ± 16 pcm** on field `cc` only: zero-emission gate.
5. **Realism**: S(α,β) and inelastic kernels for the add-back and the two-collision kernel.
6. **Cancellation kernel**: path tracing 21 %, pair evaluation 67 % of its time (0093 profile); micro-optimization worth ≤10 % of a generation. The densities must stay exact.
7. **Pushing.** Everything through 0094 is on `origin/rmc-continuous-forward`. Push later rounds only when the user asks (the session needs the repository attached with push access).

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

## 13. Differences between compositions (correlated statepoints)

**Two runs with shared randomness** (0091–0092). Node and step run separately with the same seed, `RMC_BAND_PARTITION` frozen from the node, `RMC_KEYED=1`, and the node saving its lagged statistics (`RMC_SHARE_SAVE=DIR`) for the step to load (`RMC_SHARE_LOAD=DIR`, with `RMC_NUC_SCALE=U235:1.02` for the step). The step must run after the node. Gains against two independent runs: pin shape 2.5–2.6, Δk 4–10 (noisy). Script: `gates/crn_scripts/q_ks.sh`.

**The twin** (one run, two weights). `RMC_TWIN=U235:1.02 RMC_TWIN_CONST=ct.json RMC_KEYED=1`, run with `gates/crn_scripts/twin_run.sh NAME SEED ACTIVE CONST_R CONST_T NSAMP` (constants are sampled on first use, 200 draws ≈ 7 min each). Each particle carries $w$ (node) and $\tilde w$ (step), is flown once with $|w|+|\tilde w|$, and the step's weight takes the likelihood ratio $\rho_\nu e^{-\Delta\tau}$; the comb acts on the mixture magnitude, and the two-collision reweighting computes both numerators over the mixture's denominator. The step's residual is computed in-process with the fuel densities switched and the long-ray state restored, and its sites are merged with the node's where they coincide (≈70 % of its weight). Cost 2.4–2.5 single runs. Measured (U-235 ×1.02, two seeds): pin-shape difference gain 38 (14–17× analog), Δk +527 ± 28 and +535 ± 9 pcm (gains 1.8 and 11.4) against analog +478 ± 65. Analysis: `crn_pair.py twin RUN.json`, `crn_scripts/twcomp.py`.

**Linear twin** (`RMC_TWIN_LINEAR=1`): the step takes the node's normalization; Δk errors 18/14 pcm vs 9/28, inconclusive.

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
| 0091 | correlated-statepoint tools: frozen band partition (`RMC_BAND_PARTITION`), nuclide scaling (`RMC_NUC_SCALE`), `gates/analog_crn.py`, `gates/crn_pair.py` |
| 0092 | shared lagged proposals, lineage keys (flights, comb, groups), the twin (`twin.py`, C++ `TwinSpec`), paired residual sites, twin outcome loss terms, `crn_pair.py twin` |
| 0093 | RQMC states (`--hybrid-rqmc`), per-state line counts/rotations/variances (`set_line_options`), line allocation (`--hybrid-lines`, water production default), `bankfb` amplitudes, linear twin, `gates/rqmc_lab.py` |
| 0094 | this guide updated |
| 0095 | second-moment budget of the production estimator: `sm_importance.py` (two symmetry-pooled half-tables of the deflated future pin tally), `--sm-importance`/`--sm-build`, `diag['sm']` hooks in `driver.generation`, `gates/sm_budget.py`, `production/run_g30_sm.sh`; g30 data-term fix in `build_lattice.sh` |
| 0096 | second-moment theory and design study: `FlightPropagator::expect_multi` expected tally, `--sm-control`, direction diagnostic `RMC_SM_ANTI`, region tables in the state proposal, `gates/sm_design.py`, `sm_lookahead.py`, `sm_state_prop.py`, `production/run_water_sm.sh`  |
| 0097 | variational double residual: `vr_adjoint.py` (generalized adjoint + P1 on shared rays), `--vr-adjoint/--vr-trace/--vr-r0`, diag['vr'], expected-pass P1/capture modes with reflection rule, `expect_trace`, field-tally capture/sub-box/lifted control, `trace_dir`, `xs_capture`, `gates/vr_analyze.py`, `vr_state_prop.py`, `analog_capture.py` |
| 0098 | tandem lane adjoint (`resolve_sweep_tandem`, `vr_resolve.py`), `--qoi-capture` (one nuclide's capture through records, tables, bank tally, cone), `--qoi-alloc` (variance-optimal tally-only energies), RESOLVE mode of `--vr-adjoint`, `--vr-addback-imp`, `--vr-bank-prop`, `gates/vr2_analyze.py`, `analog_u238.py` |
| 0099 | RESOLVE lanes on the long rays as the QOI low part (`--qoi-lanes`), lane adjoint line (`lane_line_u`, `--vr-lane`), children flat control, frozen part at field states (`--vr-lane-q`), `gates/lane_line_check.py`, `ql_plain.py`, `vr3_analyze.py` |
| 0100 | `gates/vr_telescoped.py`, `gates/rep_spread.py`: telescoped control and six-replica check |
| 0101 | response atlas (Phase A): `rmc.atlas_*` (flight.cpp), `RMC_TRACE`, `RMC_INJ_DUMP`, `gates/atlas.py`, `atlas_gate.py`, `atlas_report.py`, `analog_atlas.py` |
| 0102 | missing-term tools: `RMC_RW_DUMP`, `atlas_book.py` (`RMC_ATLAS_BOOK`, `RMC_BANK_BOOK`), `gates/atlas.py reweight`, `atlas_book_analyze.py`, `bank_book_analyze.py` |
| 0103 | booking with R realizations, analog children (`_w_an_last`), `RMC_ATLAS_BOOK_TO`; normalization-loop finding |
| 0104 | `--k-update fixed --k-fixed`, `gates/replica_compare.py`; capture replica baseline |
| 0105 | `--amp-gamma-f` (per-tag share of the bank-feedback amplitudes) |
| 0106 | linear-noise model `gates/lnm.py`, cell log `RMC_CELL_LOG`, atlas modes and absorption kind |
| 0107 | per-generation lane low part `Ll_own_gen`, lane run-level term and subspace-corrected transfer in `lnm.py` |
| 0108 | control bound (`proj` in `lnm.simulate`), guide notes on the slow mode, its mechanism and the next step (next 0109) |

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
| Eigenvalue_Audit (+ Addendum), Current_Controls_Scans (local name Field_Current_Scans), Current_Field, Synthesis | |
| Synthesis_Detailed | the 54-page synthesis of patches 0051–0090 with every algorithm |
| Correlated_Statepoints, Correlated_Statepoints_II | run-level CRN, shared proposals and keys, the twin |
| RQMC_Lines | RQMC, line allocation, amplitude feedback, linear twin, cancellation profile |

The detailed synthesis report is the one to read first, then the three reports of 0091–0093.
