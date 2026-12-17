# Residual Monte Carlo in the OpenMC fork: guide for a continuing agent

State at patch 0106 (13 December 2026). Updated after patches 0091–0093 (correlated statepoints, the twin, RQMC and line allocation), 0095–0096 (depletion step, design synthesis) and 0104–0105 (conditioned injection); the 0104–0105 material is in §1, §2, §8, §10, §11 and the appendices. **Patches 0097–0103 were made on branch `rmc-second-moment` in another workspace and are not in this branch or this guide**; see the reports Response Atlas Phase A, Synthesis and Research Directions, Normalization Loop and Atlas Missing Term the user holds. This guide replaces `RMC_Continuation_Guide.md` as the entry point. The older guide is kept for its round-by-round notes on patches 0083–0089 and for the history before patch 0044.

**Start with `RMC_Living_Synthesis.md`** (project `claude/RMC_Living_Synthesis.md`). It is the maintained overview of what is established, the variance theory, what has been tried, and the recommended program, with every claim tagged and sourced. This guide covers how to build and run.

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
- **Where the noise comes from (thermal lattices).** It originates in the freshly injected add-back states, importance-weighted by their response to the pins, and is carried forward by their descendants. Only part of it is *scored* on the first flight (0104 lineage split, per-generation pin-shape variance): water $D$ 28 %, first flight 28 %, ages ≥ 1 34 %; graphite 3.0 cm $D$ 48 %, first flight 30 %, ages ≥ 1 27 % (covariances make up the rest). Only the first-flight share is reachable by conditioning the injection.
- **What sets the injection.** It is the field's defect $K\tilde\psi[Q]-Q$ at those states, plus the noise of the backward lines that estimate it.

**Exactness status.**
- Eigenvalues agree with hashed-seed analog references on g126, g30 and water.
- One open deviation: the fast lattice's production field `cc` reads −52 ± 16 pcm. A sixth RESOLVE iterate of the same lattice reads −17 ± 18. Pins agree everywhere: χ²/dof 1.4–1.5, where about 2× error underestimation in the eight cut pin-surface regions is known.

---

## 2. Repository and patches

**Agents without GitHub access, or working in Matthew's folder:** read `AGENT_WORKFLOW.md` (where to write, the worktree path fix, how Matthew pushes).

| item | value |
|---|---|
| repository | `/home/claude/ommc` (OpenMC fork), remote `origin = https://github.com/mlouis9/openmc.git` |
| branch | `rmc-continuous-forward`, **pushed to `origin` on 13 December 2026** through patch 0106 (`956e3259e` and this note); earlier pushes: 8 December through 0094 (`dede23012`); before that origin was at `93a01ab62` (patch ≈0044) |
| first unpushed commit | `928783275` "band field, long-ray residual, exact cancellation kernels, and the T2 studies" (patch 0045) |
| patches | `/home/claude/plan/patches/0046-*.patch … 0094-*.patch`, one per commit, made with `git format-patch -1 --start-number N -o /home/claude/plan/patches`; the user also has them as a zip (`RMC_patches_reports_0094.zip`) because the project's knowledge store is near its size limit |
| build | out of tree in `build/`; `openmc/lib/libopenmc.so` is the copy the Python bindings load |

**Fresh clone:** `origin/rmc-continuous-forward` holds every commit through 0106 (0097–0103 are on `rmc-second-moment`), so no patches need applying. The patch files remain as a record. **Never push without being asked.**

**Commit convention.** Commits end with:

    Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
    Claude-Session: https://claude.ai/code/session_01FzAPB65PndTQidFao44iBR

(Use the attribution of the session you are in.) Each round produces one patch file, numbered consecutively. The next number is **0111** (cf-0109 frozen lane flux, cf-0110 designed rays and the corrected capture budget). The two branches separated after 0094 (`0c4625dbc`), so the numbers 0095–0096 and 0104–0106 collide; write cf-NNNN or sm-NNNN (see `RMC_Living_Synthesis.md` §0.1). Both lines are now merged on rmc-continuous-forward (merge commit after cf-0106), the sm line is also kept unchanged on branch rmc-second-moment, and its guide is `RMC_Agent_Guide_rmc-second-moment.md` beside this one.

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
| `--ff-cond 1` | books each fresh (age 0) entry's first flight by its expected regional νΣf before the comb (`rmc.ev_first_flight`) and flies the combed copies untallied (`rmc.set_ff_skip`); exact, −19 % (water) / −9 % (g30) first-flight variance, FOM unchanged (0104) |
| `--hybrid-dirs K` | K directions per sampled add-back position and energy (randomly rotated spherical set); exact, loses FOM (0104) |
| `--hybrid-fan J δ` | J energies per position within ±δ in lethargy, exact summed-density weights; loses FOM and is heavy-tailed on g30 (0104–0105) |
| `--flight-systematic` | systematic parent selection |
| `--inactive`, `--balance-reset`, `--active` | eigenvalues on thermal lattices need ≥ 30 inactive generations (start-up transient, audit addendum); the water pin studies used 16 |

Environment-variable diagnostics:

| variable | effect |
|---|---|
| `RMC_PROF` | profile printed at exit |
| `RMC_ROWS_JSONL`, `RMC_QOI_SNAP` | partial output |
| `RMC_B_SPLIT` | lineage split of the bank's pin variance; with `--ff-cond` the booked first flight replaces the age-0 class (`ff` array in the npz). The split has no row for generation 0: align active generation n with row `n + n_inactive − 1` (`examples/rmc/cond_injection/ana.py`) |
| `RMC_FF_DIAG=PREFIX` | with `--ff-cond`: when a generation's booked absolute score exceeds 2.5× the running median, bisect its fresh entries and write the entries carrying the worst region's score (`PREFIX_gNNN.npz`) (0105) |
| `RMC_HYB_DUMP`, `RMC_HYB_DUMP2` | dump add-back states |
| `RMC_INJ_DIAG` | injection components |
| `RMC_X2_DUMP`, `RMC_X2_DUMP_GEN` | dump two-collision candidates of the N-th reweighting call |
| `RMC_DIAG_ZERO_ADDBACK` | biased diagnostic only |
| `RMC_XL_BACK` | backward check of the constants |
| `RMC_CV_GOUT` | lattice CV output |
| `RMC_TRACEMALLOC` | memory snapshot |
| `RMC_FUEL_COMP=file.json` | fuel atom densities {nuclide: atoms/b-cm} (problems.materials; depletion states) |
| `RMC_TWIN_COMP=file.json` | the twin's whole fuel composition (replaces `RMC_TWIN=NUC:f`; every nuclide must be in the node's fuel) |
| `RMC_TWIN_TABLES=DIR` | the step's band tables and data term (`twin_tables.py`), required for any twin that changes the kernel |
| `RMC_DATA_TERM_TAG` | tag of the twin's data term (default `1_2_8`, must match `--lr-data-term`) |
| `RMC_RESPONSES="U235:f,U238:a,...,flux"` | microscopic reaction-rate responses of the fuel (f, a, nf, flux), L+D+B+cone per region (`responses.py`) |
| `RMC_MG_PRIOR=file.npz`, `RMC_MG_PRIOR_SEED` | precomputed multigroup flux of the low part (with `--mg-prior-rays N`; built and saved if missing) |
| `RMC_RESP_PROP=1`, `RMC_RESP_PROP_NORM=0/1` | tally-energy proposal with half weight on the responses (each normalized with NORM=1) |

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
14. **Twin support.** The flights are sampled under the node's composition, so a nuclide present in the step and absent at the node has no support. Depletion twins start from a burned node that contains every chain nuclide (0095).
15. **Shared or allocated quantities are lagged.** Shared proposal statistics (`RMC_SHARE_LOAD`) are exact because the node's statistics of generation n depend only on earlier generations. Line counts must be fixed before a state's lines are drawn: a count chosen from the state's own lines biases its mean.
16. **The twin's constants.** The twin runs use `--const-fixed` for both compositions (`RMC_TWIN_CONST` for the step), no `--exact-fission` and no P1 field (`crn_scripts/twin_run.sh`). The constant sampling does not depend on the run seed, so constants are a common error of all seeds.
17. **The twin's kernel tables (0095).** T3 and T4 come from the band tables and the data term of the material, built for one composition. A twin must swap in the step's (`RMC_TWIN_TABLES`, `twin_tables.py`), or its collided emission is the node's. The 0092–0094 twins (U-235 ×1.02) did not: Δk was right (constants are live), but the step's spectrum and pin shape were largely the node's; the pin-shape gain of 38 is withdrawn. The twin's RayQoi σ_rg must also be built under the step's composition (now in `Twin.__init__`).
18. **Run-level noise.** The low part uses Φ accumulated over the run; its noise is common to all generations and invisible to per-generation errors (water: true pin variance 3–4× the per-generation estimate). Use between-seed spreads, or precompute Φ (`RMC_MG_PRIOR`), which also removes the noise.
19. **Responses and the first-moment field.** `RMC_RESPONSES` with `--field-p1` is refused (the p1 part has no response tally). The cone's response rates come with the fixed constants (`cone_Rx`); constants files without them are refused.
20. **Data-term quadrature.** T3 is a quadrature (2 Gauss points per union-grid interval, 8 χ nodes per group, elastic within-bin shape at fine-bin level). Unexplained offsets remain (graphite node k +79 ± 23 pcm, fast −37 ± 24, thermal one-group σ ±0.1 %); 4 Gauss points and 32 χ nodes did not change the graphite k.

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
| expected-value first flight (`--ff-cond`, 0104) | neutral | first-flight variance −19 % water / −9 % g30 on paired histories, cost equal to the gain; pin FOM 0.455 vs 0.459, 1.282 vs 1.280 |
| direction / energy clusters of add-back states (`--hybrid-dirs`, `--hybrid-fan`, 0104) | rejected | at fixed state count a cluster of K multiplies the between-position variance by K; FOM −4…−9 % water, −30…−76 % g30; energy cluster repeats rare thermal-in-fuel tail states K-fold (0105) |
| more rays on g30 / water (allocation check, 0106) | neutral | rays take 30 % / 14 % of the generation against 48 % / 28 % of the variance; optimum ≈ 1.5× rays, predicted gain 3–4 % |

---

## 11. Open threads (ordered by expected value)

0. **Resonance capture (0095).** U-238 absorption (Pu-239 production) is 0.003–0.06× analog on every lattice: its D term is sampled at tally energies proposed for fission. The response-aware proposal helped in water (U-238 a ×2.3, Pu-240 ×2.6) but the plain mean over responses let Xe-135 dominate in the fast lattice; see the depletion report. Also: per-nuclide kernel tables combined per material (per-material tables cost 8–25 min each), the twin's three-way cancellation kernel (≈ half of a generation), the Gd pin (analog done, RMC needs ~2.5 GB of disk for the 28×28 mesh).
1. **Residual sampled at common points for the twin.** About 30 % of the step's injected weight comes from residual sites whose sampling density depends on the cross sections, so the two compositions draw different points from the same numbers. Draw the ray sites and the add-back emission from a composition-independent density and weight them by each composition's source. This should lift the Δk gain toward the pin gain (the unpaired third drives a slow drift of the bank's net weight, τ ≈ 15).
2. **Small core with vacuum boundaries** (3×3 or 5×5 assemblies): per-assembly amplitudes, a burnup-like multi-nuclide step with a defensive composition, the dominance-ratio effects that the pincell cannot show. The full-core projections of the 0092 discussion (pin-power differences ~5× analog, worths ~1–2×) rest on this.
3. **Line noise of thermal moderator states.** They carry 69 % of the fresh states' second moment, 75 % of it line noise. A per-state allocation would gain 2× but needs a rule independent of the state's own lines; a smoother line estimator (deterministic quadrature of the slot, analytic thermal kernel integration) is the route.
4. **Fast-lattice offset −52 ± 16 pcm** on field `cc` only: zero-emission gate.
5. **Realism**: S(α,β) and inelastic kernels for the add-back and the two-collision kernel.
6. **Cancellation kernel**: path tracing 21 %, pair evaluation 67 % of its time (0093 profile); micro-optimization worth ≤10 % of a generation. The densities must stay exact.
7. **After conditioned injection (0104–0105).** Integrating the fresh states' first flight over direction or a narrow energy window is closed as a lever at a fixed bank size (between-position variance dominates, and each integration node costs a residual evaluation). The remaining options: a directional factor and finer radii in the importance table (Difference Term report estimated 1.35–1.8× lower injection second moment in water, in sample), sharing one position's line evaluations across its directions (makes integration nodes cheap), and a lower per-ray variance of $D$ on graphite, where $D$ is half the variance and the ray allocation is already near its optimum.
8. **Pushing.** Everything through 0106 is on `origin/rmc-continuous-forward` (pushed 13 December 2026); 0097–0103 live on `rmc-second-moment`. Push later rounds only when the user asks (the session needs the repository attached with push access).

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

**Depletion step** (0095, `examples/rmc/depletion/`, report `RMC_Depletion_Campaign_Report.tex`). Burned nodes (10 MWd/kg; Gd pin 1 MWd/kg) and 2 MWd/kg steps from `burn.py` (23-nuclide chain), node precompute `build_node.sh` (1.3–2 h plus the step tables), twin runs `twin_dep.sh` with 27 responses, analog replicas `ana_dep.py`, analysis `dana.py`/`wf.py`/`rings.py`. FOM vs analog: differences 19–44 (pin shape), 11–46 (regional rates), 4–14 (Δk); statepoints water 0.06–0.17, graphite 0.7–2.4, fast 1.4–6; U-238 absorption 0.003–0.06; end-of-step densities fast 6–10 for fission-driven nuclides, < 1 for Pu-239 everywhere and for all in water. Analog nuclide tallies cost 2.2–3.4× analog transport. Cloud speed changes between sessions: normalize times (`dana.speed_factor`).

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
| 0095 | pincell depletion step (responses, multi-nuclide twin with the step's kernel tables, precomputed low-order flux) |
| 0096 | design synthesis report |
| 0097–0103 | on branch `rmc-second-moment`, another workspace (response atlas, normalization loop); not in this branch |
| 0104 | expected-value first flight (`--ff-cond`, C++ `ev_first_flight`, `ff_skip`), direction clusters (`--hybrid-dirs`), conditioned-injection report and scripts (`examples/rmc/cond_injection/`) |
| 0105 | booked first-flight bisection diagnostic (`RMC_FF_DIAG`), energy-cluster tail located |
| 0106 | this guide updated |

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
| Depletion_Campaign, Design_Synthesis | depletion step; the advisor-meeting synthesis of all designs |
| Conditioned_Injection | expected-value first flight, direction and energy clusters, lineage split by flight, the energy-cluster tail |

The detailed synthesis report is the one to read first, then the three reports of 0091–0093.

## cf-0109. Frozen QOI-lane flux (program S1)

`--ql-frozen NPZ [--ql-frozen-gens 600]` (needs `--qoi-lanes`): if NPZ is missing the run builds it from lane-only long rays (250 per block, seeds 8e8+7919 i, checkpoint NPZ.part.npz every 20 blocks, eight full-generation checks) and exits; otherwise the lane low part uses it and the summary also reports `Ll_acc_gen` (the run's own accumulated lane flux on the same particles). Queue `$ROOT/g30/s1/all.sh`, analysis `gates/ql_frozen_compare.py RUNS --frozen NPZ`. Result (8 replicas): frozen/accumulated variance 0.16 [0.05, 0.41], FOM 0.41 vs 0.065; the lane sweep is 14.4 s per 250 rays and lane rays alone are FOM 0.10 of analog, so the file pays only when reused. Next: randomized-QMC lane-only tracks. Data: `$ROOT/g30/ql_g30.npz`, `const_fixed_u238.json`, `vr2/u_resolve_lanes.npz` (u_resolve.npz deleted for disk space; rebuild with vr_resolve.py).

## cf-0110. Designed long rays, raw lane logging, corrected capture budget

`--lr-lhs` bits: 1 LHS energies, 2 LHS directions, 4 randomized Halton starts+directions, 8 randomly rotated Fibonacci directions (12 = Fibonacci directions + Halton starts; recommended for lane/MG controls). Every ray stays marginally uniform/isotropic, so all estimators stay exact. Lane-only block variance at 250 rays: iid 3.8e-5, design 12 4.3e-6 (×0.11), constant factor at 1000 rays. Runs with `--qoi-lanes` now write `lane_I_gen` [g, tag, QOI region] (S-contracted), `lane_length_gen` [g, QOI region], `lane_V` (inactive generations included) in `ray_qoi`, the predictive-theory lane contract. `gates/capture_replicas.py` compares replica sets and reconstructs the lane flux from the logs. **Capture budget (14 iid replicas):** variance/gen 9.5e-5 (FOM 0.041), lane ≈ 1/3, non-lane ≈ 60% with a heavy tail; cf-0109's 85% lane share was a quiet draw. Next: the slow mode (macrosteps, normalization), per the predictive-theory package. Data: `$ROOT/g30/tq/{s1r,iidr,d12r}*.json`, `$ROOT/g30/s1/final_stats.txt`.
