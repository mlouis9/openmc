# RMC Living Synthesis

This document is the maintained overview of the residual Monte Carlo (RMC) project. It records what is established, how each claim is known, what is still open and what to do next. It does not replace the agent guide, which covers how to build and run the code, or the reports, which hold the evidence. Started 13 December 2026, from the project reports through the variance calculus, both branches' code and the two long project chats.

---

## Standing against analog (maintained ledger; updated 2 January 2027)

One place for the current answer to "how does RMC compare with analog Monte Carlo". Update it after every round, and keep corrections here explicit.

**Problem and reference.** g30 graphite pincell, U-238 (n,γ) per neutron produced (0.3511), whole fuel and the 60 fuel regions of the 28 × 28 source-region mesh. Analog reference: OpenMC eigenvalue on Bitterroot at the same load as RMC (12 runs per node), relvar 1.747×10⁻⁴ per generation at 2.33 s, FOM 2457 (round 10). RMC: 36 replicas × 480 active generations, 12 per node. FOM = 1/(relvar per generation × seconds per generation); the ratio RMC/analog below.

| step (cumulative) | whole fuel | per region (median) | source |
|---|---|---|---|
| baseline (iid long rays, production field, no control) | 0.22 | ≈ 0.6 | iidL, round 2 |
| + designed long rays (`--lr-lhs 12`) | 0.43 | 0.78 | d12L, round 2 |
| + exact injection control (table from independent iid runs of the same field) | 0.63 | 0.78 | rounds 6, 10 |
| + current-carrying field (replacing the production field) | **0.89** | **0.85** | d12P1L, rounds 7–8, 10 |
| + frozen lane flux file, file counted free (a measurement of the ceiling, not a method) | 1.25 | **1.58** | d12P1F{A,B}L, round 13 |
| same, file cost shared by 36 runs | 1.15 | 1.45 | round 13 |
| same, a file per run (its own build) | 0.30 | 0.38 | round 13 |
| **+ geometric control lanes, own rays, single run (proxy means from 107 other replicas; a geometry file in production)** | **1.01** | **1.54** | d12P1GLGC, round 15 |
| same at 120 long rays | **1.17** | **1.91** | d12P1r120GLGC, round 15 |
| **+ geometry file (production setting) and round 14's allocation: R 60, K 12, s 24, 12 000 add-back states** | **2.20** | **2.34** | c16cGF, round 16 (36 replicas) |
| same, 108 replicas (round 17); without / with the whole-fuel control | **0.99 / 1.78** | **2.15 / 2.35** | c16cGF, round 17 |
| same at 10 MWd/kgHM (field rebuilt there), no whole-fuel control | 0.79 | 1.75 | round 17 part 3 |
| + balanced injection (six bands, law from replicas: mechanism test) | 3.6 | 2.6 | bhi, round 25 |
| + snapshot lanes, comb and children balanced (no replica law) | 2.0 | 3.0 | bh_s, round 26 |
| + balanced injection in thirty bands (bhj_s; law from replicas) | 4.6 | 3.4 | round 27 (48 replicas) |
| same with the law from sweeps and four sub-bins (bhj_s_d): **biased**, capture −0.018(3)% | 4.2 | 2.9–3.8 | round 29 (96 replicas) |
| converged field with both moments, all balanced, 64 lines (no gain with the present evaluator) | 3.2–4.1 | 3.3–4.1 | round 28 |
| all three devices with the residual scaled to 0.3 (emulation) | 25 | 19 | round 26 |
| **fast residual, graphite, fresh fuel (96 replicas)** | **128** | **41** | round 31 |
| same, all responses: graphite fresh / burned (12 responses) | 46–246 / 65–344 | 41–193 / 45–241 | round 31 |
| same, all responses: water fresh / burned | 19–68 / 15–78 | 18–44 / 15–56 | round 31 |
| **same with the preparation (1300–1800 process-seconds) and the start counted**, slowest response: pin total to 0.01% / 0.03% / 0.1% | graphite 23 / 4 / 0.4, burned 71 / 12 / 1.2, water 10 / 2 / 0.2, burned 33 / 7 / 0.7 | | round 31 |
| same, median region to 0.03% / 0.1% / 0.3% | | graphite 18 / 2.6 / 0.3, burned 91 / 13 / 1.5, water 10 / 1.5 / 0.2, burned 35 / 7 / 0.9 | round 31 |
| fast residual, version of 2 January, run alone, median region (**local, two seeds, factor of 2**) | | water fresh 45–165, graphite fresh 80–380 | local; round 33 measures it |
| same with its preparation (65–80 core-seconds), fissions and absorptions, median region to 0.1% / 0.05%, predicted | | water fresh ≈ 8–15 / 30–40, graphite fresh ≈ 10–35 / 35–90 | prediction for round 33 |

**Single-run speedup on both whole fuel and regions with the production setting (round 16: geometric control lanes with the per-lattice geometry file, allocation from round 14): 2.20 whole / 2.34 median region.** Round 15 first reached 1.17 / 1.91 at 120 rays. Before that, round 13's regional speedup was conditional on a shared lane file: removing the run-level lane error takes the median region to 1.6× analog at 250 rays and 1.8× at 90 rays; with its own lane flux a single run is still below analog (0.89 / 0.85). Round 12 (19 Dec) refuted the fewer-rays route: with the current-carrying field and control, 120 rays give whole 0.75 and regions 0.71, 60 rays 0.87 and 0.47 (production 250 rays: 0.89, 0.85). Ray count sits near an interior optimum at production's 250 (round 11 showed more rays lose too), so it is not a lever.

**Corrections that moved these numbers** (all in §0.5): (1) 18 Dec, the analog reference had been all-nuclide fuel capture timed elsewhere (FOM 10 196), so every earlier "FOM against analog" (0.05–0.2) was ≈ 3.4× too low; (2) the predicted regional advantage of ≈ 3× assumed independent analog regions, but analog's per-region variance is 9× its whole-fuel variance, not 56×; (3) residual class shares from the POD design measure (74% epithermal moderator, 66% thermal moderator) were withdrawn for production's own measure.

**Levers tried and their measured worth** (whole-fuel unless stated): designed rays ×1.9; exact control ×1.45 (none per region); current-carrying field ×1.4; 2048 lattice-control directions ×1.0–1.4 (two replicates); 4× add-back states ×1.1 (regions ×0.9); 4× bank ×1.0; more long rays < 1 (≈ 30 ms per ray per generation); fewer long rays < 1 (round 12: the bank term grows as rays fall, not only the lane term); macrosteps 0 (and biased). Not yet built: a region-resolved importance control in the field's span (laboratory: information per injected state ×8–11, 27 Dec; gate P1), a basis stored in the field (≈ 0.28 of the remaining injected weight, round 9), same-point pairing with coupled continuations (ceiling ×1.2–1.35 on the injection term in production's present field), multi-pin supercells.

## 0. How to use and maintain this document

**Status tags.** Every claim has an identifier (C1, C2, …) and one tag.

- **[M] measured.** Comes with its source, the run configuration and the precision (replicas, or a single run).
- **[D] derived.** An exact identity or a proof, given here or cited.
- **[I] interpretation.** A reading that is consistent with the measurements but has not been tested on its own.
- **[P] prediction.** Untested. Says what would confirm it or refute it.

**Rules for anyone editing.**

1. Append rather than rewrite. When a claim changes, strike the old text with `~~…~~` and add the new claim with a date and a source.
2. Every number needs a source: a report and its table, or a run directory and the script that analyzed it.
3. For capture-type responses, quote variances from replicas only. Single-run batch means underestimate them by about 2× (C21).
4. Qualify patch numbers by branch (Section 0.1).
5. Add a line to the changelog (Section 12) for every edit.

### 0.1 Branches and patch numbering (a collision to know about)

| item | rmc-continuous-forward ("cf") | rmc-second-moment ("sm") |
|---|---|---|
| where it lives | origin (mlouis9/openmc), pushed through `cde35ac7e` on 13 Dec | the user's machine only (`Claude outputs/patches_0103-0108/`); not on origin |
| common history | patches ≤ 0094 (`0c4625dbc`) | branched after 0094 (`0c4625dbc`) |
| own patches | cf-0095 pincell depletion step; cf-0096 design synthesis; cf-0104 conditioned first flight and direction clusters; cf-0105 first-flight bisection diagnostic; cf-0106 guide | sm-0095 second-moment budget; sm-0096 second-moment theory and design study; sm-0097 variational double residual; sm-0098 tandem lane adjoint and U-238 capture QOI with allocation; sm-0099 RESOLVE lanes on the long rays as the QOI low part; sm-0100 telescoped variational control and replica-spread gates; sm-0101 response atlas (Gate A); sm-0102 atlas missing term; sm-0103 resolved step booking and normalization loop; sm-0104 capture replica baseline and `--k-update fixed`; sm-0105 per-tag bank feedback (`--amp-gamma-f`); sm-0106/0107 linear-noise model and lane run-level term; sm-0108 control bound |
| guide | `examples/rmc/RMC_Agent_Guide.md` (project `claude/RMC_Agent_Guide.md`) | `examples/rmc/RMC_Agent_Guide_rmc-second-moment.md` (section 10l) |

Numbers 0104–0106 mean different things on the two branches. Always write cf-NNNN or sm-NNNN. The next free number on both branches is 0109.

### 0.2 Source abbreviations

| tag | source |
|---|---|
| VC | RMC_Variance_Calculus_Report (13 Dec, theory for sm at 0107) |
| VT | RMC_Variance_Theory_Report (sm-0106/0107) |
| RB | RMC_Replica_Baseline_Report (sm-0104) |
| NL | RMC_Normalization_Loop_Report (sm-0103) |
| MT | RMC_Atlas_Missing_Term_Report (sm-0102) |
| AT | RMC_Response_Atlas_Phase_A_Report (sm-0101) |
| SR | RMC_Synthesis_and_Research_Directions (10–12 Dec, 76 pp) |
| SD | RMC_Synthesis_Detailed_Report (patches 0051–0090) |
| DS | RMC_Design_Synthesis_Report (cf-0096) |
| CI | RMC_Conditioned_Injection_Report (cf-0104/0105) |
| GF | Generating_Functions_Poles_Residues_RMC (7 Dec, slab proxies only) |
| DC | RMC_Depletion_Campaign_Report (0095) |
| FC, CC, BP | Floor_Completion, Convergence_Completion, Birth_Pairing reports (0078–0080) |
| MC | RMC_Martingale_Control_Report (0068) |
| ET, DT, IA | Efficiency_Theory (0071), Difference_Term (0082), Importance_Addback (0081) |
| chat-BT | chat "OpenMC residual backtracing implementation" (1–23 Nov), line numbers in the exported markdown |
| chat-AC | chat "Monte Carlo analytic continuation for fixed source" (4–13 Dec), line numbers in the exported markdown |
| Guide | RMC_Agent_Guide.md at cf-0106 |

---

## 0.5 Status at 15 December 2026 (read first)

- **Branch state.** `rmc-continuous-forward` on origin holds cf-0095/0096, the merged sm-0095–0108, cf-0109 (frozen lane flux) and cf-0110 (designed long rays, raw lane logging, corrected capture budget), head `5a7689e34`.
- **Capture budget (g30 U-238 capture, F1 configuration, 14 iid replicas).** Variance/gen $9.5\times10^{-5}$, FOM 0.041 at 24.9 s/gen. Lane term ≈ 1/3 (in-run delta method from logged `lane_I_gen`/`lane_length_gen`), non-lane ≈ 60% with a heavy tail (single replicas $3\times10^{-3}$ low). Free lane flux ⇒ FOM ≈ 0.07. Designed rays (`--lr-lhs 12`) cut lane-only block variance ×0.11 at equal cost and the in-run lane error 5.0→1.8×10⁻⁴, with capture FOM 0.045 over 6 replicas (not resolvable from iid).
- **Superseded numbers.** cf-0109's "lane ≈ 85%, non-lane 14%, free-lane FOM 0.41" came from 8 quiet replicas and is withdrawn. The local predictive-theory package (`RMC_PROJECT_SYNTHESIS.md`, `s1_lane_projection.json`, `lane_gate.py` defaults `lane_variance_fraction=0.85`, `current_capture_fom=0.065`) quotes those numbers and should use lane fraction ≈ 0.32–0.35 and current FOM ≈ 0.041.
- **Lane gate in the theory's format.** `cf-0110 outputs/g30_lane_block_gate.npz` (schema `rmc.predictive.lane-block-gate.v1`, 60 blocks per method, per-block ratio with length 1, unpaired runs) and `g30_lane_gate_result.json`: lane variance gains iid 1, LHS directions 6.1, Halton 4.8, Fibonacci 4.5, Fibonacci+Halton 7.5 (9.0 against all 600 iid blocks).
- **Priority.** The non-lane slow mode (normalization loop, tag-s 100 eV–100 keV) is the capture ceiling; the predictive-theory package's macrostep and normalization path (its steps 2–4: joint operation logs, calibrate and freeze, corrected non-lane baseline, then macrosteps 4 and 16) is the next program, with the designed rays as the default lane estimator.

- **History macrostep (15 Dec, cf-0111, `--macrostep m`).** Normalization, eigenvalue and amplitudes act only every m generations; inside a block the transport is unnormalized, so $a=b$ and the $(a-b)BQ^F$ injection vanishes (exact: every choice precedes the generation's samples; toy fixed point unchanged for m = 1, 4, 16). Pilot, one g30 capture run at m = 16 [M, single run]: stable, $k=1.12662$ (analog 1.12648), tag-s net-weight wander sd 0.069 against 0.145–0.175 in four iid runs (variance ×0.2), W_abs 3.8 against 4.0–4.1, same cost per generation, R = 0.351145. Capture variance needs replicas: sets C (m4) and D (m16) of the local campaign (`examples/rmc/campaign/RMC_Local_Campaign_Guide.md`).

- **Slow mode with and without macrosteps (15 Dec, cell log, `gates/slow_mode.py`) [M, single runs, descriptive].** Paired seeds, g30 capture F1. The leading direction of the bank's signed cell weights is the scattering tag at 10 keV–1 MeV in the moderator (with fuel and >1 MeV fuel components), 58–60% of the state variance in both runs. Standard run: mode lag-1 0.79, τ 23; capture score correlates +0.47 with it; capture τ_y 12.8, per-generation var(y) 2.4×10⁻⁵. Macrostep 16: the mode persists (lag-1 0.95, τ 33) but decouples from capture (corr −0.27); τ_y 2.2, var(y) 1.2×10⁻⁵. Within-run var(y)·τ_y: two m16 runs 2.6 and 4.5×10⁻⁵ against six iid runs 1.5×10⁻⁵–3.6×10⁻⁴ (heavy tail, median ≈ 10⁻⁴). This excludes the lane offset and is suggestive of a ×2–4 reduction; the local replica sets C/D decide.

- **Macrostep scan and first local replicas (15 Dec) [M].** Local campaign set A, first 15 iid replicas: capture variance/gen $9.65\times10^{-5}$ $[5.2, 24]\times10^{-5}$, lane $3.0\times10^{-5}$ (31%), non-lane $3.8\times10^{-5}$, mean $-0.38\sigma$ from analog, which reproduces the cloud's 14 iid replicas ($9.5\times10^{-5}$). Single paired-seed runs here, per-generation capture variance var(y) and correlation time τ_y: m = 4: 1.29×10⁻⁵, 4.2; m = 16: 1.17×10⁻⁵, 2.2 (and 1.13×10⁻⁵, 4.0 in the earlier pilot); m = 32: 1.33×10⁻⁵, 6.8; m = 16 with designed rays: 1.74×10⁻⁵, 5.8. Against 22 iid runs (median var(y) 1.64×10⁻⁵, τ_y 8.0, var·τ 1.3×10⁻⁴) the five macrostep runs sit in the lower tail of var(y) (one-sided Mann–Whitney p = 0.05) with τ_y median 4.2, i.e. within-run var·τ about ×2.4 lower. m = 32 is not better than 16, consistent with the m → ∞ limit (damping 0, C36) being unstable. Replica sets C/D decide.

- **Coarse controls do not reach the capture variance (15 Dec, `gates/control_cv.py`) [M, 16 local iid replicas, 2-fold CV over 200 splits].** With the bank's signed weight in 24 coarse cells (tag × 6 energy bands × fuel/moderator), a frozen coarse martingale control on the residual injection, on the flights (linear one-collision proxy) or on both gives test-replica variance ratios with medians 0.89–1.33 for horizons 20–80 generations, and even in-sample at most ×0.89; the same-generation innovations explain 1% (injection) and 9% (flights) of var(y). The capture noise is not visible linearly in coarse cell weights, consistent with MT ($G\neq g$, correlation −0.04): the coarse-acceleration lever (step 3 of 15 Dec) is withdrawn, and the macrostep (which removes the injection at its source) plus the formulation changes of §8 are what remain.

- **Coupling pre-study for the multilevel paradigm (15 Dec, `mlmc_toy/cpl.c`, `cpl2.c`) [M, toy].** Infinite C + U-238 mixture (7 single-level Breit–Wigner resonances, 200 b/U background), source 1 keV, capture before 1 eV ($p\approx0.59$); variance per history of the coupled difference (common random numbers) over the CE estimator:

| low fidelity | analog decisions | implicit capture (weights) |
|---|---|---|
| MG, 20 groups (flux-weighted) | 1.47 | 0.95 |
| MG, 100 groups | 1.00 | 0.56 |
| MG, 1000 groups | 0.22 | 0.058 |
| CE, background +1% | 0.028 | 0.020 |
| CE, background +5% | 0.13 | 0.10 |
| CE, background +50% | 0.78 | 0.64 |

  An energy-coarse low fidelity couples no better than no coupling, because paths part at every resonance collision (the path form of the floor $\kappa_j$, C14–C16). A low fidelity that is exact in energy and approximate only in the smooth variables couples well, with difference variance linear in its error when collision choices are discrete and lower with weight-based choices. **Design principle for the reformulation: keep the resonance energy structure exact in both levels and put the approximation in space and angle.** Cost then has to come from a deterministic spatial treatment along the shared energy path (a path-level conditional expectation, close in spirit to the RESOLVE lanes), not from cheaper energy physics.

- **Spatial coupling fails when the low fidelity is a different random process (15 Dec, `mlmc_toy/slab.c`) [M, toy].** Periodic 1D fuel/moderator slab, same CE resonances in both levels; high fidelity = slab transport, low fidelity = two-region rational collision probabilities driven by the same uniforms (flight uniform → region, nuclide and energy uniforms shared), implicit capture. Region choices disagree on 24–43% of steps and the coupled difference has 1.7–1.9× the variance of the high fidelity alone. Together with the energy study: **coupling is low-variance only when the low fidelity is a perturbation of the high-fidelity operator evaluated along the same path (weights), as in the twin**, not when it is a separately sampled cheaper process. This leaves the twin/depletion hierarchy (one absolute statepoint, coupled step differences) as the multilevel structure that works, and the absolute statepoint to the iteration itself (macrostep, open-loop formulation).

- **Macrostep plus bank feedback (15 Dec) [M, single paired run].** m = 16 with `--amplitudes bankfb --amp-gamma 0.3 --amp-gamma-f 0` (scattering-tag net weight moved into the field amplitude every generation): var(y) 1.89×10⁻⁵, τ_y 7.5, var·τ 1.4×10⁻⁴, and the capture score re-couples to the slow mode (corr +0.50), against m = 16 alone 1.17×10⁻⁵, 2.2, 2.6×10⁻⁵. Feeding the bank's estimated net weight back reintroduces the loop the macrostep removes (C37, C11); the share-1.0 run was stopped.

- **Macrostep scan is not resolved by single runs (15 Dec) [M].** Adding m = 8 to the paired-seed scan gives var·τ 2.3×10⁻⁴ (m = 4: 5.5×10⁻⁵, m = 16: 2.6×10⁻⁵, m = 32: 9.0×10⁻⁵, iid: 3.1×10⁻⁴), which is not monotone in m. Against 27 local iid replicas (median var(y) 1.58×10⁻⁵, τ_y 7.9, var·τ 1.2×10⁻⁴, interquartile 4.1×10⁻⁵ to 2.5×10⁻⁴, minimum 1.6×10⁻⁵), the m = 16 value sits at the 11th percentile and m = 4 at the 33rd. The within-run τ estimate is too noisy to rank configurations, so the decision on the macrostep rests on the across-replica variance of R (27 iid replicas: relative variance 1.35×10⁻⁶, R = 0.351186 ± 4.1×10⁻⁴ per replica), which sets D (m = 16) and C (m = 4) of the local campaign will supply. Six extra cloud m = 16 replicas (cm16r1–6, seeds 851000–856000) are queued.

- **S2 done empirically; the open loop does not help, an injection control halves capture's variance (15 Dec) [M, 27 local iid replicas].** `gates/openloop_model.py` fits the iteration's linear blocks from cell logs and snapshots alone (children = K m, injection law in (a_s, k), P_B, loss and capture scores linear in the bank, all residuals resampled jointly), using the identities scaled = (inj + children)·s and bank₊₁ = combed, which hold to 1e-14.
  - **Validation.** The burned-in closed-loop model gives relative variance per generation 1.15–1.20×10⁻⁴, against 1.61×10⁻⁴ measured over 27 replicas (9.0×10⁻⁵ over the 16 used in the fit).
  - **Slow mode.** The fitted K has five eigenvalues of modulus 0.99–0.998, all in tag-s cells. The leading one (0.998) is the net signed scattering weight, which graphite absorbs at about 0.2% per collision. Its capture-to-production ratio is 0.43 against R = 0.351, so it carries importance, and its memory (~600 generations) exceeds a run. The same mode puts 23% of the variance into the state at generation 30, and it explains why in-run τ estimates cannot rank configurations.
  - **Open loop.** The open-loop variant (fixed a, k, no 1/f) gives 1.4×10⁻⁴: no gain, because the variance is persistence of a physical mode, not feedback. Deflating the leading eigenvector biases R (it is not the fission fundamental) and, once booked exactly, equals the undeflated form. C17/C40's prediction that an open-loop formulation brings capture to its linear budget is not supported for g30; the budget is set by noise injected into the slow scattering mode.
  - **Budget.** In the model, cell-level injection noise is about half of the variance (no injection noise: 5.5×10⁻⁵), comb noise about 8%, white scores 12%, and flights the rest.
  - **Exact control.** `gates/impulse_control.py` linearizes the closed-loop model to get g[n, j] = ∂R/∂(innovation in cell j at generation n), then subtracts Z = Σ g·e_inj, where e_inj is the replica's injection about a law fitted on the other half of the replicas (2-fold cross-fit, β = 1, nothing fitted on the replica itself). On the 27 replicas: corr(R, Z) +0.77, variance ratio 0.488 (cross-fitted β: 0.446), mean shift +0.03 sd. That is FOM ×2.0 at no transport cost. Comb and flight controls add nothing.
  - **Exactness** needs an injection law independent of the run (a precomputed frozen injection table, like the frozen lane flux), since a law fitted on the same replica set adds a shared error.
  - **Cost.** The residual step is 83% of a generation's time (20.5 of 24.7 s), so the next test is whether a cheaper residual keeps its variance once the control is applied (HPC phase H4: `nz3k`, `n10k`).

- **HPC replica campaign (16 Dec) [M, 72 replicas per configuration, Bitterroot].** Replica relative variance of capture R per active generation (`campaign/hpc/summarize.py`, report in the hand-off): iid 1.03×10⁻⁴ (16.7 s/gen under full-node load), m4 0.92×, m8 1.18×, m16 1.10×, m32 0.92× (all 90% intervals contain 1), d12 0.75× [0.49, 1.18], m16d12 0.48× [0.30, 0.77], nz3k (half the add-back states) 1.60× at 0.87× the time (FOM 0.72), n10k 0.98× at unchanged time (`--N` is not the cost of the residual step).
  - **Macrostep: no variance gain, and a likely small bias.** The macrostep variants' mean R exceeds the non-macrostep configurations' by 7.4×10⁻⁵ (2.1×10⁻⁴ relative, Welch t 2.85, p 0.004). m8 alone is +3.7×10⁻⁴ relative (p 0.02). The single-run gains of 15 Dec were noise, as the per-run check predicted. The macrostep is withdrawn, and its exactness claim (toy fixed point) does not carry over to the finite-population iteration.
  - **Designed rays.** d12 is consistent with cf-0110's lane gain. m16d12's lower variance than d12 (0.64×, F-test p 0.06) is not resolved, and with the macrostep's bias it is not pursued.
  - **Injection control on every configuration** (`gates/hpc_control.py`, 2-fold cross-fit within each configuration, β = 1): ratios 0.54–0.70 (iid 0.63, d12 0.67, m16d12 0.54), mean shifts within ±0.5 sd. That is FOM ×1.6 on iid and ×2.0 for d12 with the control, against uncontrolled iid, the 27-replica local estimate (0.49) shrinking toward ≈0.63 with 72 replicas per set.
  - **Next.** An independent frozen injection table (expected per-cell injection as a linear law in a_s and k, precomputed from many residual draws at fixed amplitudes) makes the control exact in production. The candidate production configuration is d12 + control (FOM ≈2 over iid). nz3k shows the add-back count cannot be cut, and the control does not rescue it (controlled 1.5× controlled iid).

- **Round 2: production length (16 Dec) [M, 36 replicas × 480 active generations each, Bitterroot].**
  - **Per-generation variance holds at length.** iidL 1.16×10⁻⁴ and d12L 6.09×10⁻⁵ per active generation, against 1.03×10⁻⁴ and 7.64×10⁻⁵ at 120 generations, so the replica variance falls as 1/N. Consecutive 120-generation blocks within a run are uncorrelated (|corr| ≤ 0.2). The empirical model's 0.998 scattering-weight eigenvalue (≈600-generation memory) therefore overstates the persistence: its fitted slow modes carry little variance at block scale, and the 23% start-state share of 15 Dec should be read as model-internal. d12 at length keeps 0.53 of iid's variance.
  - **Exact injection control.** The model, law and impulse response were fitted on round 1's 72 iid replicas only and applied with β = 1 to the independent round-2 sets. iidL keeps 0.570 (mean shift 0.00 sd), d12L keeps 0.632 (−0.21 sd), and cross-fitting within the sets gives 0.63 and 0.67.
  - **Net.** d12L with the exact control: 3.85×10⁻⁵ per generation at 15.4 s, FOM ×2.8 over production iid and 0.17 of the analog reference for g30 U-238 capture (iid: 0.06). The control and designed rays close about a third of the gap to analog on a log scale; capture remains below analog efficiency.

- **Step 0 of the 16 Dec strategy (field lever and multi-pin question) [M, round-2 packs, 36 × 480 generations].**
  - **Stored-field ceiling already measured.** The Field Defect report found the stored field's defect is about 90% of the injection floor (CE-versus-low-order physics about 0.04 of 0.36). Point energy adds nothing beyond sub-bins, P₂ or linear-space terms remove about half, and per-group models make it worse. The Lattice Control report showed that what remains is the pointwise defect. A finer stored field is therefore capped near a variance factor of 3. The open field lever is a continuously evaluated control (collided emission of a continuous low-order solution), which is where slowing-down kinematics enters.
  - **Where the sign mixing sits.** Bank absolute weight 4.0. About 2.3 is scattering-tag weight above 10 keV, mostly moderator, with absolute/|net| of 40–60 above 1 MeV. The 4–100 eV band carries about 0.46, with strong mixing only at the fuel rim (57).
  - **What drives capture through the injection.** Covariance shares of the exact control Z by cell: the injection drives about a third of capture's replica variance. About 0.21 of it is fission-tag injection in the fuel above 10 keV; scattering-tag resonance cells give 0.01–0.02 each.
  - **Capture noise is common-mode.** The median per-region capture variance is 3.5× the whole-fuel value (5.1× with d12), against about 56 for independent regions; mean inter-region correlation is +0.21. Per-region FOM ≈ 16× whole-fuel FOM, consistent with the regional 0.7–2.4 of the depletion campaign.
  - **Prediction [P].** If this common mode spans several pins, per-pin RMC variance stays near the whole-fuel value while analog's grows with the pin count, so per-pin parity is reached at about 20 pins today and about 6 with d12 and the injection control. A graphite reflective supercell tests this in the strongly coupled regime; the weakly coupled regime (system much larger than the noise's correlation length) needs a larger system.

- **Collided-residual ceiling (16 Dec, `gates/collided_g30.py`, `gates/collided_g30_analyze.py`) [M, lab at production add-back states].**
  - **Method.** At 400 of the production add-back's 5920 states (g30, cone and lattice control on), the injected scattering residual r was compared with its value after one CE flight and exact elastic collision, (B r)(z). B r is estimated with nested production add-backs at the incident points: 32 stratified incident directions, every elastic image, 64 lines.
  - **Overall.** |r| = 0.333 per unit scattering source, the known floor. |B r| = 0.095, ratio 0.285; this is an upper bound, because the nested estimate's own noise (0.073) inflates it.
  - **Weighted by capture's coarse injection importance:** ratio 0.292.
  - **By band.** 100 eV–10 keV: 0.15–0.19. Above 1 MeV: 0.03–0.21. Thermal moderator: 0.32. 4–100 eV moderator: 0.74, the one band one collision does not smooth.
  - **Cheap nested budget** (8 directions, 16 lines, about 26× a production state's line work): ratio 0.36, noise 0.13 of 0.37.
  - **Reading.** One collision cancels about 70% of the residual's absolute weight, much more than mixture reweighting removes (19–42%). So a control equal to the collided emission, or injection of the collided residual, would lower the injected absolute weight about threefold. That is worth about ×8 on the bank term, but only if B r can be evaluated with noise well below its size at a cost near one production state. At the tested budgets the nested estimator's noise is comparable to |B r|.
  - **Next lab.** A cheap, low-noise evaluation of B r: the lattice model's on-the-fly collided emission as a control inside the nested estimate, and stratified collision distances.

- **Collided-residual result read correctly (16 Dec).** The 0.29 ratio of the collided-residual lab is the full-eligibility ceiling of the exact cancellation that mixture reweighting already performs (19–42% removed today, about 70% in the limit), not a new mechanism. Every node of a nested evaluation costs a residual evaluation, the limit that closed conditioned injection (C29), so the collided-control evaluator is not built. The cheaper route to that headroom is the Unit Cost report's lever (larger reweighting groups, a cheaper pair kernel).
- **Reduced-basis (POD) representation lab (16 Dec, `gates/pod_defect_g30.py`, `gates/pod_defect_analyze.py`) [M, lab].**
  - **Snapshots.** 200 snapshots of the production residual at add-back states (g30, production configuration). Each snapshot covers 2 positions in the state's region × 12 local-frame directions × 12 energies across its field group (common design per group), with two independent 64-line evaluations.
  - **Fit.** POD basis per material class and group from the other half of the snapshots (2-fold). Coefficients are fitted on half of each test snapshot's points; the error is measured on the other half against the independent evaluation.
  - **Results, as fractions of the current residual's absolute value (floor) on the test points:**

| quantity | flat weight | capture-importance weight |
|---|---|---|
| one coefficient per region and group | 1.14 | 1.23 |
| one coefficient per energy point (unlimited energy resolution, isotropic, flat) | 0.88 | 0.77 |
| POD, 2 modes per group | 0.51 | 0.53 |
| POD, 4 modes per group | 0.43 | 0.42 |
| POD, 8 modes per group | 0.44 | 0.43 |
| line noise of one evaluation (included in every row) | 0.31 | 0.30 |

  - **Reading.** Removing the line noise in quadrature leaves about 0.3 of the residual's signal with 4 shared modes per group, about a threefold cut in absolute weight. More modes overfit at 9–30 training snapshots per class and group.
  - **Where the weight sits.** It is moderator states 4 eV–5.5 keV (flat share 0.67, capture 0.37; 4 modes leave 0.38–0.43 with noise 0.25–0.30) and the cold thermal moderator below 0.058 eV (capture share 0.46; 4 modes leave 0.26 with noise 0.14). Fuel states are 6–9% of the add-back's weight at these states.
  - **Caveats.** The coefficients are the best fit per snapshot; a consistent-field (Galerkin) solve may do worse. Only add-back states are covered (about 80% of the injection). The mode count is limited by the snapshot count.
  - **Next.** More snapshots, then the basis inside the consistent field (`resolve_cc` with the modes as extra lanes) and production replicas.

- **Round 3 (16 Dec, Bitterroot) [M].**
  - **Analog supercells (`campaign/hpc/analog_supercell.py`).** n × n reflective graphite supercells, 20 000 particles per pin per batch, 48 replicas each. The table gives per-pin relative variance per replica, U-238 (n,γ) per neutron produced.

| quantity | n = 1 | n = 2 | n = 3 |
|---|---|---|---|
| per-pin U-238 (n,γ) relative variance | 1.94e-6 | 1.01e-6 | 0.97e-6 |
| whole-supercell capture relative variance | 1.24e-6 | 0.27e-6 | 0.16e-6 |
| time per replica (s) | 219 | 894 | 2013 |
| per-pin FOM relative to n = 1 | 1 | 0.47 | 0.22 |

    At fixed histories per pin, the per-pin variance does not grow with the pin count. It halves from n = 1 to 2 and then saturates, because in graphite every pin's capture integrates histories from the whole supercell (migration length much larger than the pitch). The per-pin FOM falls with cost (∝ n²) only. **The 16 Dec multi-pin prediction (analog per-pin variance growing with the pin count, parity at about 20 pins) is withdrawn for this strongly coupled regime.** Per-pin RMC against analog in graphite needs an RMC supercell run; the effect predicted there needs a weakly coupled system.
  - **Reduced-basis snapshots pooled (4800 snapshots, 64 lines).** Totals relative to the floor, with line noise of one evaluation in brackets:
    - flat weight: 4 modes 0.436 (0.347), 8 modes 0.462, 16 modes 0.579;
    - capture weight: 4 modes 0.374 (0.301);
    - moderator 4 eV–5.5 keV (flat share 0.73): 0.47 (0.36);
    - cold thermal moderator (capture share 0.39): 0.11 (0.10), i.e. nearly all of its signal;
    - fuel 4 eV–5.5 keV: point energy alone 0.35 (0.32).
  - **Why more modes look worse.** With ten times more snapshots, more than 4–8 modes still raise the error. The limit is the noise of the per-snapshot coefficient fit (m coefficients on 144 noisy points), not the basis. Round 4 repeats the snapshots with 256 lines.

- **Round 4 and the rest of round 3 (17 Dec, Bitterroot) [M].**
  - **Analog 5 × 5 supercell.** Per-pin U-238 (n,γ) relative variance 0.91e-6 (n = 1, 2, 3, 5: 1.94, 1.01, 0.97, 0.91 × 10⁻⁶) at 5530 s per replica. The per-pin FOM relative to n = 1 is 0.085, falling with cost only.
  - **Population scaling** (32 replicas each, 120 active generations; FOM against analog):

| quantity | iid | iidN4 | d12 | d12N4 |
|---|---|---|---|---|
| bank and add-back draws | 1× | 4× | 1× | 4× |
| relative variance per generation | 1.03e-4 | 6.65e-5 | 7.64e-5 | 2.94e-5 |
| s per generation | 16.7 | 25.5 | 16.7 | 25.8 |
| FOM against analog | 0.057 | 0.058 | 0.078 | 0.129 |

    Four times the bank and add-back draws cuts iid's variance only 1.55× at 1.53× the cost; the 6000 add-back states and the long rays do not scale with these arguments. With designed rays the cut is 2.6×, so FOM ×1.65, which makes d12N4 the best production setting without the control (with the round-2 control ratio about 0.63, an estimated FOM about 0.2 of analog).
  - **Reduced-basis snapshots with 256 lines** (4800 snapshots). The two evaluations agree to correlation 0.996, but the evaluation-to-evaluation difference in the moderator 4 eV–5.5 keV band stays at 0.35 of the floor, as with 64 lines. That component is not line noise; it comes from another sampled part of the add-back evaluation (inner energy draws J, roulette, CE correction).
    - Flat weight: 4 modes 0.427, 8 modes 0.424 (difference 0.327).
    - Capture weight: 4 modes 0.363, 8 modes 0.368 (difference 0.287).
    - Moderator 4 eV–5.5 keV (flat share 0.74): 0.46 (0.35).
    - Cold thermal moderator: 0.10 (0.09).
    - Fuel 4 eV–5.5 keV: point energy alone 0.24 (0.20).
  - **Reading.** The basis removes about 70% of the residual's reproducible part, but this evaluator noise, which is injected with the residual, is then the floor: about 0.3 of today's injected absolute weight. A shared basis is therefore worth about 2.5× in injected weight unless that noise is also reduced. Its source is the next cheap lab.
- **Theory book Vol. I and slab-lattice laboratory (17 Dec, another agent; `reports/book/`, `theory_lab/`) [D, L].** Variance law $\mathrm{Var}_{RMC}/\mathrm{Var}_A = |r|_1^2\,\langle \hat r, M_j\rangle/\langle q, M_j\rangle$ per sample with analog continuation, $|r|_1=\rho_r N_{em}$; weak–strong norm gap; cancellation as coupling and same-point paired injection (Track C1). Production-dependent claims in it (|r|₁ ≈ 1 in g30, a ×10 routing price, the rim as the main residual) are inferences to be checked against the measurements below and in §0.5.
- **Same-point pairing ceiling on production residuals (17 Dec, `gates/samepoint_pairing.py`) [M, 4800 round-4 snapshots, 144 energy–direction points per position within one field group].** Fraction of a position's residual that is one-signed (unbiased, R1·R2): moderator 4 eV–5.5 keV 0.009, fast moderator ≈ 0, cold thermal moderator 0.23; absolute-mass gain $\sum|r|/|\sum r|$ per position: 4.8, 6.1 and 1.05, the same with one noisy evaluation as with the mean of two (the evaluator noise also cancels at a point). Weighted by the coarse capture injection importance of the empirical model, the cold thermal moderator carries 66% of the unpaired injection second moment and pairing does nothing there, the 4 eV–5.5 keV moderator carries 28% and pairing cuts it ×6.6, so capture's injection term gains only ×1.35 in all. **Reading:** the two levers split the residual cleanly. The thermal moderator residual is one-signed at a point but reproducible (4 POD modes leave 0.10), so a better field removes it; the epithermal moderator residual is zero-sum at a point but noise-floored for any basis (0.35), so pairing removes it. Together they bound capture's injection second moment at about 0.1 of today's (thermal ×100 by the basis, epithermal ×6.6 by pairing, the rest unchanged); the transport term needs coupled continuations, which graphite's energy-flat $\Sigma_t$ in this band makes exact for the first flight. Ceilings only: coarse 84-cell importance, pairing restricted to one field group, design-point measure rather than the add-back's.

- **Theory book Vol. I revised against this record, and laboratory v2 (17 Dec, `reports/book/`, `theory_lab/rmc_lab/angular.py`, `angular_diag.py`, `run_angular.py`) [D, L].**
  - **Book.** The four production inferences are retagged [I]: $|r|_1\approx1$ in g30, the ×10 routing price (withdrawn), the rim as the main residual (replaced by the measured split), and the lab–production agreement at 30 histories per state. The variance law gains the evaluator-noise term, $N\,\mathrm{Var}=\sum_z (r^2+\sigma^2)M_j/p-\delta R_j^2$, and the shared-error term $\mathrm{Var}_\omega\langle g_j,\hat r_\omega\rangle$, which does not fall with the number of states. Cost is split into fixed, average and marginal; the population-scaling fit gives a drawn share of the per-generation variance of 0.47 (iid) and 0.82 (d12), a fixed 82% of the time, $N^\star\approx2.1$ (iid) and 4.5 (d12), and from nz3k a marginal add-back state at about a third of the average [I]. Track C is reordered (C1 same-point pairs, C2 coupled first flight, C3 thermal-group POD field, C4 frozen injection control, C5 hard cases, C6 open loop last; rim lift deprioritized), and the ruled-out list is recorded.
  - **Lab v2.** A 1D slab with the g30 pin's mean chord (fuel half-thickness 0.205 cm) and moderator ratio (3.28 cm). Stationary-target elastic scattering runs to the 1e-5 eV cutoff with no thermal pool; 12 direction bins carry the exact elastic energy–angle kinematics; fields are consistent CASMO-8 with per-region lifts. Identities hold to 1e-12. The "production-like" field is a P0 collapse with merged regions.
  - **Against the round-4 gates.** It reproduces the sign structure: the epithermal moderator is zero-sum at a point (one-signed share 0.04 against 0.009; mass gain 2.6 against 4.8) and the cold moderator is one-signed (mass gain 1.02 against 1.05). The cold residual is one-signed *only* with a region-level isotropic field error; on the exact isotropic field it is directional (mass gain 3.1). The total injection pairing gain with the coarse importance is 1.33 (production 1.35). It does **not** reproduce the 74% epithermal mass share: the lab has 0.26, with 0.24 in the moderator above 0.82 MeV, and its 14 resonances stop at 300 eV.
  - **New readings, all [L]:**
    - (i) The thermal share is a normalization effect. With plain capture importance the thermal moderator carries 1.5% of the injection term; with capture per neutron produced it carries 42% (exact importance).
    - (ii) A coarse ($|r|$-weighted, 6 bands × 7 radial classes) importance overweights it: thermal 0.42 → 0.57, cold group 0.28 → 0.38, fuel epithermal 0.26 → 0.16. Production's 66% is probably high [I].
    - (iii) Pairing needs the field first. The full-estimator bound with annihilating same-point pairs is 1.48 on the production-like field and 7.0 on the exact isotropic field; with independent members it is 1.17 and 1.9.
    - (iv) Epithermal pairs share directions. 0.97 of the pairable epithermal-moderator mass pairs within a direction bin, so coupled first flights apply. The fast and thermal residual of the exact isotropic field pairs only across directions.
    - (v) For capture per production the continuation is 0.77 of the unpaired variance in every field, so injection-only ceilings need an Amdahl factor.
    - (vi) The exact isotropic field still leaves $|r|_1=0.22$ per source neutron (production-like 0.40, coarse 1.26).
  - **Cheap checks proposed (book Track B), each with a prediction:**
    - B1: measure $|r|_1$ and the transport fraction.
    - B2: same-direction share from the round-4 snapshots (> 0.8 in the epithermal moderator).
    - B3: `samepoint_pairing.py` with `RMC_CELLS=fine` (cold share from 66% toward about 50%).
- **Round 5 and the laboratory campaigns (17 Dec, Bitterroot) [M, L].**
  - **d12N4L, production length** (36 replicas × 480 active generations): relative variance per generation 4.68×10⁻⁵ [3.08, 7.97]×10⁻⁵ at 23.7 s, FOM 0.088 against analog, against d12L's ≈ 0.10 at one quarter of the bank. Four times the bank buys nothing at production length; the 120-generation d12N4 figure (0.129) was a favorable draw. With the exact injection control (table from iidN4): ratio 0.536, FOM ≈ 0.16, the same as d12L with its control (0.17).
  - **Control table noise.** The controlled mean moved −2.34 sd of the replica mean. All replicas share one table, whose estimation error adds a common offset. Measured by refitting the round-1 table on random subsets of the 72 iid runs and applying it to iidL, the offset's sd is ≈ 1.4×10⁻⁵ for tables of 2160–4320 generations (a lower bound, since the subsets overlap), against 1.7×10⁻⁴ for one 480-generation run: about 1% of a single run's variance, so a single run keeps the control's gain, while a 36-replica pooled mean (sd ≈ 2.9×10⁻⁵ for iidL) understates its ± by roughly 10–25%. Counting both parts, the d12N4L shift is ≈ 2.3σ: not explained, not decisive. Round 6 applies one large independent table (iidL2, 72 × 480) to four configurations to test it. Same-subset refits keep the per-replica controlled ratio at 0.57–0.58 for tables of 18–72 runs. Linear budget on iidL/d12L with that table (book B1): corr(R, Z) for the injection innovations +0.68/+0.61, flights +0.25/+0.14, comb −0.05/+0.33; together they carry about half of Var(R) linearly, injection most of it, and the other half is not linear in the 84 coarse cells.
  - **Same-direction share (book B2, round-4 snapshots).** Fraction of a position's pairable residual that pairs within the same direction bin (12 local-frame directions × 12 energies): moderator 4 eV–5.5 keV 0.26 (within the same energy 0.92), moderator 5.5 keV–0.8 MeV 0.55, thermal moderator 0.75, fuel 4 eV–5.5 keV 0.99. The book's prediction (> 0.8 in the epithermal moderator, from the angular lab) fails: in production the epithermal moderator residual changes sign across direction at fixed energy, an angular defect of the field, so a coupled first flight with a shared direction serves only a quarter of it, and the field's angular representation in that band is the more direct lever.
  - **Evaluator noise variants** (`noise_*`, 600 states each, moderator 4 eV–5.5 keV, noise as a fraction of |r|): base 0.37, no CE correction 0.37, no cone 0.34, no lattice control 0.54. The J256 and no-roulette variants are identical to the base to every digit: in the hybrid add-back (hyb_d > 0) `backward_residual_s` returns before the J cosine quadrature and the roulette, so neither parameter is used in production and those two variants tested nothing. With the 64 → 256 line result (noise unchanged), the noise is not ordinary per-line noise of the tested components; the leading hypothesis is a heavy-tailed per-line contribution (rare backward lines from the moderator that cross the fuel at a resonance), whose mean absolute error falls much slower than $M^{-1/2}$. Test: per-line values at fixed states for M = 16, 64, 256, 1024.
  - **Lab A1 sweep** (132 of 168 cases): strong-norm exponent β in $|r|_1\propto G^{-\beta}$ on the fine mesh 0.5–0.65 (water), 0.3–0.4 (graphite), ≈ 0.05 (fast); on the coarse mesh with a material or rim lift β ≈ 0, $|r|_1$ stuck at 0.68 (water): spatial resolution, not groups, sets that floor.
  - **Lab A2 pairing Monte Carlo** (166 of 256 tasks; the rest ran out of memory at 96 workers per node): maximal-coupling pairs gain per evaluation 3.5 (capture), 2.5 (fission), 1.5 (rim capture) in graphite with 30% coalescence, 2.9, 6.1, 1.8 in water with 65%, flat across an 8× range of energy-grid resolution. The book's prediction that the gain falls with refinement is not borne out, but the test cannot show the continuous-space obstruction it was meant to probe: the lab's positions are flat-source cells (two members in one cell coalesce for free) and refining the lethargy grid refines both members' kernels together, so their total-variation overlap is grid-independent. A test of the obstruction needs continuous positions and the elastic energy–angle constraint.

- **Gate B2 reconciled; production's epithermal residual is a radial current; theory book Vol. II begun (17 Dec, `gates/angular_moments.py`, `theory_lab/run_angular_pl.py`, `theory_lab/lab_design.py`, `reports/book/vol2/`) [M, L, D].**
  - **B2 failed as predicted, for a resolution reason.** The book's > 0.8 came from the lab's 2400 fine bins per group. On production's design (12 energies × 12 directions per position), the lab gives a same-direction share of 0.51 (production-like field) and 0.35 (exact isotropic field) against production's 0.25. Same-energy shares are 0.87 and 0.91 against 0.91.
  - **Angular decomposition of the round-4 snapshots (9600 snapshots, 256 lines; noise-free power from R1·R2).**
    - Moderator 4 eV–5.53 keV (0.748 of the mass): power l = 0 0.06, l = 1 0.71 (radial 0.99), l = 2 0.14, remainder 0.09; noise/signal power 0.06. Absolute residual left after removing l ≤ 0, 1, 2 at each position and energy: 0.94, 0.61, 0.35.
    - Cold moderator (0.129) and fuel 4 eV–5.53 keV (0.059): 98% l = 0.
    - Reading: the field's isotropic emission is right in the epithermal band; it misses the radial current of the resonance shadow, $Q_1=\int K_1(E'\to E)\,J(E')\,dE'$, whose kernel is sign-alternating in lethargy. Carbon's mean |μ_lab| is 0.50 although its mean μ_lab is 0.056.
  - **Angular floors in lab v2 (g30 slab, capture per neutron produced, analog relative variance 2.58 per history).**
    - Exact P_L fields: $|r|_1$ = 0.224, 0.048, 0.015, 0.009 for L = 0–3; variance per state 0.124, 0.0058, 0.0006, 0.0002; FOM at zero cost 41, 1190, 12 400, 30 500.
    - Exact isotropic part + region-averaged P1: 0.065, FOM0 594, which is about 8 at 30 histories per state and 25 at 9.
    - Production-like isotropic part + P1 (+P2): 0.404 → 0.327 (0.312); variance ×1.5 (×1.7). The current pays only once the isotropic part is resolved.
  - **Readings [I].**
    - Field first: a current-carrying field (production's `cc_p1`: q1, q2 per region and sub-bin) for the epithermal moderator, and POD for the cold moderator. These are disjoint parts.
    - Pairing then handles the evaluator noise and the l ≥ 2 remainder. The current is the structure pairs couple worst (opposite directions).
  - **Predictions for test T1 (g30 with `--p1 --p2`) [P].** Epithermal moderator mass to 0.6–0.75 (P1) and 0.4–0.55 (P1+P2); total injected weight to 0.7–0.8 and 0.55–0.7; capture variance ×1.3–2. Refuted if the epithermal mass falls by less than 15% with P1.
  - **Corrections to Vol. I:**
    - §6.5 and §8.5: the same-direction share depends on energy resolution.
    - §10.3: the population fit is withdrawn at production length (d12N4L 0.088 against d12L ≈ 0.10).
    - Ch. 16: A2 is uninformative on continuous space, because positions are cells.
    - Vol. II Ch. 3: in 3D a pair's state laws become absolutely continuous only after two flights and two collisions (3k ≥ 2d). A slab needs one, so a continuous lab must be 3D in state. Two-step maximal coupling is computable through a 1D root sum; lab v3 is designed.
- **Round 6 (18 Dec, Bitterroot) [M].**
  - **The evaluator noise is the lattice control's mean.** Line scan on fixed states (12 runs × 100 states, 16/64/256/1024 lines): moderator 4 eV–5.5 keV noise 0.51, 0.40, 0.365, 0.362 (slope −0.08, kurtosis 27), and the 256-line mean differs from the 1024-line mean by the same 0.37; fast moderator 1.30 → 1.16; fuel 4 eV–5.5 keV 0.78 → 0.16 (slope −0.38, ordinary line noise). In `backward_residual_s` every per-state draw is per line except one: the lattice control variate's independent mean, $4\pi\langle g\rangle$ over `lm.Mg` stratified directions (`--lattice-cv 128` in production), drawn once per state from the cone stream. Its quadrature error is a per-state noise that no number of lines reduces, so the moderator floor is the 128-direction estimate of $K_{el}\tilde\psi$; at production's 16 lines it is about half of the noise. Round 7 scans 512 and 2048 directions. (Round 5's "removing the lattice control raises the noise to 0.54" is consistent: the control still removes more line noise than its mean adds at 64 lines.)
  - **Add-back states at production length** (36 × 480, designed rays): 12 000 states FOM 0.103, 24 000 states 0.111, against d12L ≈ 0.10; 4× the states lowers the variance 1.6× at 1.38× the time.
  - **Exact control with a large table** (iidL2, 72 × 480): ratios iidL 0.60, d12L 0.69, d12S12kL 0.64, d12S24kL 0.67; mean shifts −0.51, −0.73, −1.02, −0.81 sd, all in one direction as a shared table's offset should be, each well within its own spread. The d12N4L −2.34 is not repeated with this table. Controlled FOM against analog: iidL ≈ 0.09, d12L ≈ 0.14, d12S12kL ≈ 0.16, d12S24kL ≈ 0.17. iidL2 alone: FOM 0.068 uncontrolled.
  - **Book T1 is executable without a build at snapshot level**: production already has the current-carrying field (`resolve_cc.py --p1 --p2`, `--field-p1`, patch 0089), carried by the add-back's lines and state term; g30's `cc_p1` was never transferred to Bitterroot, so round 7 builds it. At production length the first-moment part's first flight books fission and absorption constants but not its own capture, so round 7's d12P1L capture mean is compared with d12L's as the bias check.
- **Round 7 (18 Dec, Bitterroot) [M].**
  - **Book T1, snapshot level** (same 1200 states, 64 lines). With the first angular moment (`--field-p1`, g30's `cc_p1` built on Bitterroot): moderator 4 eV–5.5 keV residual mass 0.77 of the production field's (prediction 0.6–0.75), its $l = 1$ share of signal power 0.67 → 0.06 and its noise-free power 0.37 of before, so the radial current is removed and what remains is $l = 0$, $l = 2$ and evaluator noise (noise/mass 0.40 → 0.52); moderator 0.14–4 eV 0.68–0.81; thermal moderator 0.98 ($l = 1$ 0.032 → 0.001); fuel unchanged; total mass 0.984 (the thermal moderator and the fuel carry most of the flat mass). The second moment (`--field-p2`) adds nothing (0.79) (void: the option was wired wrongly, see the correction of 30 Dec).
  - **Lattice-control mean directions** (same states as round 6): moderator 4 eV–5.5 keV noise at 64 lines 0.40 (128 directions) → 0.22 (512) → 0.19 (2048), at 16 lines 0.49 → 0.37 → 0.35, confirming round 6's diagnosis; fast moderator mass 0.50–0.70 of before (noise-dominated there).
  - **Production length** (36 × 480, designed rays), capture FOM against analog, uncontrolled → with the exact control (iidL2 table): d12L 0.10 → 0.14; 512 directions 0.087 → 0.138 (ratio 0.63); 2048 directions 0.081 → **0.215** (ratio 0.377, corr(R, Z) 0.82, 1.31× the time per generation); current-carrying field 0.115 uncontrolled (relvar 5.29×10⁻⁵ at 16.1 s, the best uncontrolled so far).
  - **A control table must come from the same field.** d12P1L with the production field's table shifted −15.5 sd (R_c 0.35081 against 0.35111): the field changes the injection's conditional mean, so the law fitted on another field gives the control a nonzero mean. Earlier tables crossed only rays, population or seeds, which leave that mean unchanged. Round 8 builds matching tables.
  - **The current-carrying field's capture tally.** d12P1L's uncontrolled capture mean 0.351111 ± 1.9×10⁻⁵ against d12L's ≈ 0.351115: no shift at 8×10⁻⁵ relative, so the first-moment part's first-flight capture (not booked separately) is below this precision.
  - **Lab A2 complete** (256 of 256): unchanged from the partial reading in round 5 (maximal-coupling pairs gain per evaluation 3.5 graphite capture, 2.9 water capture, 1.5–1.8 rim capture, flat in grid resolution).
- **Analyses of the round-7 snapshots (18 Dec, `gates/injected_weight.py`, `gates/region_basis.py`) [M].**
  - **Production's own measure overturns the snapshot-design class shares.** From the add-back dumps (72 026 states: w = D/dens, evaluator noise included), production-field run: moderator 4 eV–5.5 keV carries 0.40 of $\sum|w|$ and 0.21 of the capture-importance-weighted $\sum (wg)^2$; fuel 4 eV–5.5 keV 0.14 and 0.10; fast moderator (> 5.5 keV) 0.26 and 0.17; thermal moderator (< 0.625 eV) 0.10 and 0.30. The earlier figures (74% of the mass in the epithermal moderator; 66% of capture's injection term in the thermal moderator) came from the POD design, whose energies are log-uniform across each group and so weight the thermal group's low tail (10⁻⁵–10⁻³ eV, where the residual is largest) far above where states sit. Every snapshot-based share above (POD, pairing, angular) is in the design measure and is a statement about structure, not about production's weight. The current-carrying field lowers $\sum|w|$ per state by only 5%.
  - **Pairing after the current-carrying field**: ceiling on capture's injection term 1.37 → 1.23 (epithermal moderator 5.5 → 3.7).
  - **Region-level basis**: one fixed shape per region and group (what a stored field term can carry) removes little: thermal moderator 0.94 left, epithermal moderator 0.69 (0.58 with the production field), fuel epithermal 0.46; per-snapshot POD (4 modes) leaves 0.14, 0.68 and 0.36. The thermal moderator's residual is low-rank per state but changes amplitude and sign from state to state within a region (sum over the design per run −13.6 to +6.8), so no stored shape captures it.
  - **Regional FOM, RMC side** (round 2 packs, 60 fuel regions): per-region relative variance per generation, median, 4.0×10⁻⁴ (iidL, 3.5× the whole) and 3.1×10⁻⁴ (d12L, 5.1×), inter-region correlation +0.21/+0.12. If analog's regions were independent (median per-region variance ≈ 56 × 6.13×10⁻⁷ per generation at 160 s), d12L's regional FOM would be ≈ 1.05 of analog, uncontrolled. Round 9 measures analog's regional variance directly.
- **The analog reference was the wrong quantity (18 Dec) [M]. Every "FOM against analog" above is about 3.4× too low.** `summarize.py`'s reference (relvar 6.13×10⁻⁷ at 160 s, FOM 10 196) came from `gates/analog_capture.py`, which tallies all-nuclide fuel capture (absorption − fission, 0.457 per neutron produced), while production's response is U-238 (n,γ) (0.3511). Bitterroot's own analog pincell (round 3, 48 replicas at 48 per node) gives FOM 4741 for the all-nuclide capture and **3034 for U-238 (n,γ)** (relvar 1.747×10⁻⁴ per generation at 1.89 s); round 9's 96-per-node analog gives 2260 (3.28 s per generation: the node's load slows analog 1.7×). Against the 48-per-node U-238 reference, multiply every earlier FOM/analog by 3.36: d12L 0.34 uncontrolled, 0.47 controlled; d12P1L 0.39, **0.72 controlled with its own table (round 8)**; d12mg2048L 0.72 and its replicate 0.51 controlled; d12P1mgL 0.52 controlled. RMC runs 12 per node, so the like-for-like reference is analog at 12 per node, which round 10 measures. Relative comparisons between RMC configurations are unaffected.
- **Round 8 (18 Dec) [M]** (36 × 480, capture FOM on the old reference, controlled with tables from the same field): d12P1mgL 0.066 → 0.156 (ratio 0.42); d12P1L with its own table (iidP1L) ratio 0.538, mean shift +0.69 sd (the −15.5 sd of round 7 was the mismatched table; the 2048-direction P1 table gives the same +0.69, so the lattice control's directions leave the injection's mean unchanged); d12mg2048L2 (replicate) 0.073 → 0.151 (ratio 0.48, against 0.377 in the first set, so 0.215 was partly a favorable draw; pooled ≈ 0.18). Combining the two fixes does not add: 2048 directions cost 1.35–1.45× the time per generation, and the field already removes part of what they remove.
- **Round 9 (18 Dec) [M].**
  - **Analog's regional noise is not independent**: per-region U-238 (n,γ) variance (median over the 60 fuel regions) 10.7× the whole (independent regions would give ≈ 56), mean inter-region correlation +0.05. RMC: 5.1–6.6× (designed rays). The regional advantage is therefore ≈ 2×, not 11×: per-region FOM against round 9's (slower) analog, median by share rank, iidL 0.80, d12L 0.89, d12S24kL 0.85, d12mg2048L 0.62, d12P1L 0.92 (whole fuel 0.25–0.52), i.e. ≈ 0.66–0.69 for d12L/d12P1L against the 48-per-node analog, uncontrolled.
  - **The whole-fuel control barely helps regions**: on d12L it cuts the whole-fuel variance to 0.63 but each region's only to 0.94 (median); regional rates need regional controls (an impulse response per region, from the same 84-cell model).
  - **Clean snapshots** (current-carrying field, 2048 directions, 256 lines, 4800 states): noise 0.11 in the moderator 4 eV–5.5 keV band (0.35+ before); injected weight per state 4.38×10⁻⁵ against 5.74×10⁻⁵ for the production field (−24%); a region-level basis now leaves 0.49 there (8 radial bins) and 0.34 in the fuel's 4 eV–5.5 keV, nothing in the thermal moderator (0.94). Weighted by production's measure (0.31 and 0.18 of $\sum|w|$), a stored basis could remove ≈ 0.28 of the remaining injected weight.
- **Regional controls and the parts of per-region variance (18 Dec, `gates/region_control.py`, `gates/region_parts.py`) [M].**
  - **Every region's own exact control** (an impulse response per region from the same 84-cell model, table from round 1's iid runs): whole fuel 0.63 (d12L) and 0.57 (iidL), as the whole-fuel control; per region, median 0.95 and 0.89 [0.77–1.05]; no bias (mean shift −0.02/+0.02 sd). Each region's noise is local and is not predicted by the coarse injections.
  - **Per-region variance by part** (median over the 60 regions, relvar per generation): d12L total 3.10×10⁻⁴ = bank collisions B 1.33×10⁻⁴ + lane term L 1.43×10⁻⁴ + add-back D 0.23×10⁻⁴ (parts uncorrelated); d12 (120 generations) 2.93×10⁻⁴ = 1.55 + 1.15 + 0.14. The lane term carries the rate itself (its mean is the region's whole capture; B and D average near zero) and is estimated from the 250 long rays per generation: designed rays took its share of the whole-fuel variance from 0.32 to 0.05 but left each region's at 0.44, so the per-region lane term is ray noise at the region's own scale. Four times the bank (d12N4L) leaves B and L per region nearly unchanged (1.18, 1.37×10⁻⁴), so B follows the injected weight, not the bank's particle count; four times the add-back states lowers the total 19% (d12S24kL 2.52×10⁻⁴).
  - **Round 11** scans the long rays (500, 1000, 2000 per generation) to price the lane term per region.
- **Rounds 10–11 (18–19 Dec) [M]. Like-for-like analog reference and the price of long rays.**
  - **Analog at RMC's load** (12 per node, 48 replicas, round 9's seeds): U-238 (n,γ) relvar 1.747×10⁻⁴ per generation at 2.33 s, FOM 2457 (round 3 at 48 per node: 3034; round 9 at 96 per node: 2260); per-region variance 9.1× the whole (mean inter-region correlation +0.06). **Whole-fuel / per-region (median) FOM against it**: d12L 0.43 / 0.78; d12L + control 0.63 / 0.78; current-carrying field + control **0.89 / 0.85** (by share rank 0.72); 2048 directions + control 0.89 and 0.62 (two replicate sets) / 0.58 and 0.50; 24 000 add-back states + control 0.69 / 0.70; field + 2048 directions + control 0.65 / 0.65. Regional controls: per-region ratio 0.91–0.97 in every configuration.
  - **Long rays** (d12, 36 × 120): 250 / 500 / 1000 / 2000 rays per generation take 15.4 / 23.2 / 37.4 / 65.6 s (≈ 30 ms per ray per generation, so production's 250 are about half of each generation's time); the lane part of per-region variance falls as expected (1.43 / 0.62 / 0.27 / 0.17 ×10⁻⁴) while the bank part stays ≈ 1.4×10⁻⁴, so regional FOM falls (0.78 / 0.69 / 0.56 / 0.34) and whole-fuel FOM with it (0.43 / 0.32 / 0.28 / 0.16). The round-12 plan with 1000 rays was not run; round 12 tests fewer rays (120, 60) instead, which should raise the whole-fuel FOM (lane term ≈ 5% of its variance) at the regions' expense.
  - **What bounds the regions now** is the bank's collision term (≈ 1.4×10⁻⁴ per region per generation), unchanged by the bank's size (×4), the add-back states (×4: −19% in total) or the injected weight per state (−24% with the current-carrying field and 2048 directions, no change per region).
- **Volume III test V2: in-run regional error bars (19 Dec, `gates/lane_error.py`, d12L) [M].** The regional lane term multiplies every generation by one lane flux accumulated over the run's rays (`ql_flux` = 4πV ΣI/Σℓ), so its error is shared by the run's generations. Each run's own per-generation integrals predict that error correctly: in-run delta-method variance of the ratio over the replica variance of the accumulated flux, median 0.96 (tag 0) and 1.06 (tag 1). Batch means alone see 0.70–0.75 of a region's replica variance; with the accumulated-flux term added, 1.09 [0.85, 1.71] with 20 batches (1.21 with 10). Production's regional uncertainties should add this term; the replica-based FOMs in the ledger are unaffected.
- **Volume III test V1: analog per-region variance against region size (19 Dec, `gates/analog_size.py`, 48 analog replicas an_n1ml12, 28×28 U-238 (n,γ) mesh, fuel in the central 8×8 bins) [M].** After dividing each region by its replica's whole-fuel capture (removing the common mode), the analog regional relvar falls exactly as counting noise, slope −1.01 in share across 1×1 to 7×7 blocks, with shape-relvar × share ≈ 0.27 of the whole-fuel relvar at every size. The raw (undivided) relvar has a common floor on top, fit relvar ≈ 2.7e-6 + 2.3e-7/share, so the raw single-size slope (−1.27 at 1×1) is not a clean exponent. The whole-fuel relvar is itself dominated by that common mode (relvar × share / whole ≈ 0.3 for small regions, far below the independent-counting value 1). For RMC d12L over its 60 fuel field regions (share 0.0025–0.023) the slope is steeper, −1.38 raw and −1.46 shape-only, so RMC's regional standing against analog worsens as regions shrink, roughly as share^0.4 in this range; whether that is size or rim location is not separated by this data. Consequence: whole-fuel and pin-level FOM ratios do not transfer to sub-pin depletion tallies, and the lane term's per-region error (the shared ray-accumulated flux of V2) is the first suspect for the extra steepness.
- **Volume III test G1: within-region gradient share of the residual (19 Dec, `gates/region_gradient.py`, round 9's 4800 clean snapshots, current-carrying field, 2048 directions) [M]. Refuted.** Field regions are the 28×28 mesh cells (785 in the snapshots, a few snapshots each). With R1·R2 products (noise-free) and a radial gradient vector over the 144×2 design states shared within one or three radial bands, the within-region gradient explains 0.03 (chance 0.015) or 0.07 (chance 0.045) of the thermal moderator's within-region power, which is itself 0.43 of that class's residual power, so about 1–3% of the thermal residual after chance; epithermal moderator and fuel are at chance (≤ 0.01), the fast moderator 0.03–0.04. Volume III's refutation threshold was 0.2 for the thermal moderator. Most of each class's residual power is the region-mean energy-direction shape (0.57 thermal, 0.93 epithermal, 0.95 fuel), not within-region variation. The earlier radial-bin fit that seemed to credit a gradient with 18% of the epithermal L1 at one bin was a between-region radial trend (the region-mean shape changes with radius), which the 28×28 field already resolves. A linear-source field is not the next term at this mesh. Caveat: snapshot design measure, and thermal moderator sampling is thin (66 within-region degrees of freedom).
- **Volume III test Z1: zero-sum share of evaluator noise (19 Dec, `gates/zero_sum_noise.py`, round 7 mg512/mg2048 × 16/64 lines, round 9 clean) [M]. Premise refuted.** With noise n = R1 − R2 over a position's 144 outgoing states, the ratio Σ(Σn)²/ΣΣn² is 1 for noise independent across the states and 0 for zero-sum noise. Measured 0.92–1.07 in the epithermal and fast moderator and the fuel at every direction count, and 0.88–1.57 in the thermal moderator (positive correlation at 16 lines). There is no zero-sum excess to fall with the directions. The "evaluator noise cancels at a point" reading of the 17 Dec pairing gate (and Ed. 2 §11.5) is ordinary averaging: independent noise summed over P = 144 states keeps 1/P of its power relative to the sum of the parts, so the L1 gain looked the same with one noisy evaluation as with the mean of two. Volume III §5.4's quadrature-constraint mechanism is not needed, and the pairing ceiling's statements about the noise should be read with the 1/P baseline.
- **Round 12: fewer long rays (19 Dec, hpc_out10, 36 replicas each, analog an_n1ml12) [M]. Volume III model A refuted.** FOM against analog, whole fuel / median region, with the exact control (tables iidL2, iidP1L):

| | 250 rays (d12P1L) | 120 rays (d12P1r120L) | 60 rays (d12P1r60L) | 120 rays, production field (d12r120L) |
|---|---|---|---|---|
| time per generation | 16.1 s | 12.6 s | 10.8 s | 11.3 s |
| whole fuel | 0.89 | 0.75 | 0.87 | 0.86 |
| median region | 0.85 | 0.71 | 0.47 | 0.64 |
| per-region B / L / D (×10⁻⁴ relvar per generation) | 1.16 / 1.64 / 0.30 | 1.54 / 3.03 / 0.30 | 1.45 / 6.59 / 0.30 | 1.98 / 2.69 / 0.27 |

Model A predicted whole fuel 1.04 at 120 rays with the current-carrying field and was to be refuted below 0.85: measured 0.75. The cut in time (−22% at 120 rays) is eaten by the bank term B rising 33%, as well as the lane term L, which scales as 1/rays as expected (×1.85 at 120, ×4.0 at 60). That is model B: the rays also drive the injection, through the lane-flux constants the add-back sees, so the long rays are not a separable cost. The regional prediction (0.66, refuted outside 0.5–0.8) holds at 120 rays (0.71, and 0.64 with the production field). With round 11, the ray count has an interior optimum near production's 250, and the best configuration stays d12P1L + control. Volume III's routing for model B (include the rays in A1, the factorial) applies.
- **Round 13 queued (19 Dec): Volume III test L1, the regional ceiling with a frozen lane flux [P].** Two independent files (A, B; about 6 runs' lane rays each) of the current-carrying field; d12P1L with each file at 250 and 90 rays, 18 replicas per cell, paired with the same runs' accumulated lane flux. Volume III's predictions with the file counted free: regional FOM 1.6–2.1 at 250 rays and 2.4–3.0 at 90; whole fuel at 90 rays 0.75 under model B (round 12 measured model B). Refuted if the regional FOM at 250 rays stays below 1.2. Our files carry about 0.6 of the 10× rays Volume III assumed, so the file term is about 1/6 of one run's lane term rather than 1/10. If L1 holds, the production route is a cheaper lane estimator (track lattice, L0/L2), since a file is a measurement of the accounting, not a method.
- **Round 13: frozen lane flux files A and B (19 Dec, hpc_out11, 18 replicas per cell, Volume III test L1) [M]. Confirmed: the regional deficit is the lane term.** Each file is 3000 lane-only blocks of 250 rays (≈ 6 runs' lane rays) and cost 7.13 process-hours (8.6 s per 250-ray block, about 1.2 in-generation rays per lane-only ray). Results, controlled, against round 10's analog (A / B / pooled):

| | 250 rays | 90 rays |
|---|---|---|
| whole fuel | 0.99 / 1.70 / 1.25 | 0.89 / 1.15 / 1.00 |
| median region | 1.52 / 1.64 / 1.58 | 1.92 / 1.78 / 1.84 |
| per-region lane term L (×10⁻⁴) | 0.002 / 0.001 (from 1.64) | 0.002 / 0.004 |
| per-region bank term B (×10⁻⁴) | 1.67 / 1.15 (from 1.16) | 1.70 / 2.02 |
| accumulated / frozen variance, same runs (paired) | whole 1.09, regions 2.01 | whole 1.45, regions 3.23 |
| file term / one replica's within-file variance | whole 0.05, regions 0.03 | whole 0.0005, regions 0.03 |

Against Volume III: regional FOM at 250 rays 1.58 inside the predicted 1.6–2.1 at its lower edge (refutation threshold 1.2 cleared); at 90 rays 1.84, below the predicted 2.4–3.0, because the bank term rises as the rays fall (model B again). Whole fuel at 90 rays 1.00, between model B's 0.75 and model A's 1.35. A and B differ by 1.7× in whole-fuel FOM, inside the χ² spread of 18 replicas (mean A − B −1.4 sd, file term 5%), so the pooled numbers are the ones to quote. Costs: shared by 36 runs the file adds 1.4 s per generation (×0.92); a file per run costs ≈ 3 runs and loses (×0.2). **Reading:** with the lane error removed, RMC beats analog per region for the first time, and the bank term is now the whole remaining regional variance. A frozen file is worth it wherever many runs share one field (replicas, branches, sensitivities on a fixed state). For single runs and depletion steps (a new field each step), the lane flux needs an estimator ≈ 10× cheaper at equal variance: the track lattice (L0, then L2) is next, and Volume III's L0 prediction (regional exponent −1.5 or steeper) is the gate.
- **After round 13: theory and two labs (19 Dec, `RMC_Amortization_Theory.md`, `theory_lab/lane_lab`).** (a) **B has no run-level part** [M]: on the file-A/B packs, batch means recover 0.92–1.32 of B's replica variance, lag autocorrelation 0.20/0.08/0.06/0.02 at lags 1/2/5/20; the lane term was the only shared error. B fell ×0.87 with the current-carrying field as the injected |w| fell ×0.87, consistent with B ∝ W·Ŵ (strong norm times importance-weighted strong norm) when the removed weight has low importance. (b) **Track lattice, toy (Lab A) [M, toy]:** the lane variance is directional; stratified directions give ×1.6 fuel / ×2.5 moderator at exponent −1.0 (production's designed rays); a Fibonacci lattice of starts per direction steepens the exponent to −1.4/−2.0 but loses ×5–14 at 250 rays, so Volume III's L0 prediction fails in this reading; a 25 cm dead zone gains ×1.2 at an e⁻¹⁰ start-up bias. (c) **Geometric control lanes (Lab B) [M, toy]:** three cheap one-group proxy channels on the same segments, with exact means from a per-lattice geometry file, remove 99% of the lane variance for thermal- and fast-like lanes with flat sources and 80–95% for thermal/resonance lanes with graded sources; fast lanes with graded sources need graded proxies (×0.5–0.74 with flat ones). This is the candidate single-statepoint lane estimator (needs a C++ change). (d) **Depletion amortization algebra [D]:** with a fixed base field, rolling (causal) accumulation of the lane flux over steps gives per-step lane variance V_L·H_T/T (0.29 at T = 10) at no cost, pooled (non-causal) V_L/T; a shared file is the worst for inventories (its error does not average over steps); a tangent field f₀ + Σ ΔN ∂f keeps the residual at its BOC strong norm to first order, and its lane fluxes are tangent-linear sweeps on the same rays. (e) **Round 14 queued:** the 2⁴ factorial of the injection sampler (rays, sites, energies, add-back states) with the lane frozen.
- **Round 15 queued (19 Dec): geometric control lanes in production, and the dead zone [P].** C++: `GeomControl` in `forward.cpp` sweeps NC one-group proxies (Σt and isotropic source per field region) on the long rays' segments with the lanes' dead-zone rule; `--gcl` sets 20 channels (moderator/fuel Σt (0.25, 0.35), (0.40, 0.80), (0.38, 8), (0.38, 50) cm⁻¹ × unit sources on fuel rings ρ < 0.25, ≥ 0.25 and moderator rings ρ < 0.8, 0.8–1.3, ≥ 1.3 cm) and logs `gcl_I_gen` per generation. `gates/gcl_control.py` fits, per region and tag, the generation-level lane error on the proxies' errors (truncated SVD) and replaces the lane flux by Φ − β·(K − K̄) with K̄ the leave-one-out proxy mean over 108 replicas (a geometry file in production). Predictions: in-run R² ≥ 0.9; per-region lane variance ×0.05–0.3 (toy: ×0.05–0.2 thermal/resonance, ×0.5–0.7 for fast lanes with graded sources, which the rings now cover); single-run regional FOM 1.2–1.5 at 250 rays, against 0.85 own-lane and 1.58 with a free file; whole fuel unchanged. Refuted if the regional lane variance falls by less than half. Dead zone 10 / 20 optical depths: ×1.1–1.2 regional FOM, mean within 1 sd of d12P1L. Built in a separate worktree so round 14 is not disturbed.
- **Round 14: the injection factorial with the lane frozen (20 Dec, hpc_out12, 16 cells × 12 replicas, file A) [M]. The add-back states set B; the ray stages do not.** The production cell (R 250, s 8, K 4, Z 6000) reproduces round 13 (regions 1.58× analog). Nested model fit to the median region (rms 12%): v₀ 4.1e-5 + 7.7e-4/R + 3.6e-3/(RK) + 6.3e-2/(RKs) + 0.83/N_Z; time 5.5 + 0.0236 R + 0.00082 RK + 0.000033 RKs + 5.7e-4 N_Z s. At production's allocation the add-back term is 1.38e-4 of the 1.9e-4 regional relvar (73%), the floor 22% and the three ray stages together about 8%. Every Z = 24 000 cell beats its Z = 6000 twin on regional variance (×0.4–0.6, at +10 s). Model optimum R 60, s 23, K 11, Z 12 000: regions 1.9× analog (extrapolation; with a free lane file, so it needs the geometric control lanes or a file before fewer rays are affordable). Best measured cell R 120, s 8, K 16, Z 24 000: regions 2.02, whole 1.01 (12 replicas; whole-fuel FOMs scatter 0.33–1.71 across cells, χ² noise of 12 replicas, so the whole-fuel model is not usable). Against §2 of the theory: predictions refuted (the ray stages are small; the floor is under half). The lever is the add-back: its states and their backward lines (in water two thirds of the fresh states' second moment was thermal-moderator line noise, and the per-cell line allocation of patch 0093, not used in g30 production, gained ×1.1–1.4 there).
- **Round 15: geometric control lanes in production (21 Dec, hpc_out13, 72 + 36 replicas) [M]. Confirmed, beyond the prediction.** Twenty one-group proxies (4 Σt levels × 5 radial source rings) swept on the lanes' segments explain the lane flux's generation-level error with in-run R² 0.998 (10% quantile 0.997). The controlled lane term's per-region replica variance is ×0.004 of the own-lane one at 250 rays and ×0.003 at 120 (prediction ×0.05–0.3), with no mean shift (−0.01 and +0.00 sd over regions) and an exact reconstruction of the lane term (1.3e-8). The proxies cost 2% of a generation (16.44 against 16.13 s). Per-region relvar per generation 2.93e-4 → 1.72e-4 at 250 rays and 4.95e-4 → 2.02e-4 at 120: what is left is B + D, as with a free file. FOM against analog, single run on its own rays, with the exact control: **whole fuel 1.01, median region 1.54 at 250 rays; 1.17 and 1.91 at 120 rays** (10–90% of regions by share rank 1.44–3.25 at 120). The proxies' exact means were the leave-one-out mean over the other 107 replicas, so their error adds about 1/107 of the proxies' variance; in production they come from a per-lattice geometry file, which needs a proxy-only sweep mode (not yet written) to be cheap. Dead zone: 10 optical depths gives whole 0.96 / regions 0.98 against 0.89 / 0.85 at 30 (×1.08 / ×1.15), 20 gives no gain; both means sit −0.9 sd from d12P1L (−7 pcm), the same for 10 and 20, so not the dead zone's start-up error. Next: combine the controlled lane with round 14's allocation (fewer rays, more add-back states), the dead zone and the line allocation; then the proxy-only geometry file.
- **Round 16 queued (21 Dec): the geometry file (removing round 15's caveat) and combined candidates [P].** C++: `GeomControl::only` (`long_ray_gcl_only`) skips the field's MG and QOI lanes and keeps the scored length per region (`gc_len`), so proxy-only long rays cost tracing plus 20 one-group sweeps; `stage8.py --gcl --gcl-file-build` writes the proxies' track integrals and lengths per block (seeds 3e9 + 7919 b), `gates/gcl_file.py` merges parts and reports the means' precision, `gates/gcl_control.py --kbar FILE` uses the file's means and reports the file's error term (βᵀ Cov(K̄) β against the controlled variance). The file is 6e6 rays (≈ 47 runs' lane rays); it depends on the mesh and the fixed proxies only. The proxies' start-up error with a 30-optical-depth dead zone is below e⁻¹⁷; with 10 it would be ≈ e⁻⁶ and differ between the file's and the runs' energy draws, so the candidates keep the production dead zone. Predictions: file-controlled d12P1GL/r120GL match the leave-one-out results (whole 1.0–1.2, regions 1.5–1.9) with a file term under 5% of the controlled variance and no mean shift beyond 1 sd; candidates c16a (R120 K16 s8 Z24k) regions 2.2–2.8, whole 1.2–1.5; c16b (+ line allocation) ×1.1–1.3 on c16a; c16c (R60 K12 s24 Z12k) within 20% of c16a; c16d (K4) separates the energies from the states.
- **Round 16: the geometry file and combined candidates (24 Dec, hpc_out14, 36 replicas per candidate) [M]. The production caveat is removed; best configuration 2.20 / 2.34.** The geometry file (12 parts, 24 000 blocks × 250 proxy-only rays = 6e6 rays) cost 2.70 process-hours, about 1.2 runs of the best candidate, once per lattice mesh; its region means have median relative error 3.5e-4. With the file's means, round 15's runs give the same FOMs as with the leave-one-out means (d12P1GL: 1.009 / 1.541 against 1.010 / 1.542; r120: 1.168 / 1.905), the file's own error is 2–5% of the controlled per-replica variance (90% of regions under 4–10%), and every controlled mean lies within 0.7 sd (4.4 pcm) of d12P1L. Candidates, exact whole-fuel control and regional FOM against analog (median region; by share rank median [10%, 90%]):

| candidate | t/gen | whole fuel | median region | by share rank |
|---|---|---|---|---|
| c16a R120 K16 s8 Z24k | 24.9 s | 1.13 | 1.85 | 1.99 [1.16, 3.40] |
| c16b = c16a + line allocation | 23.9 s | 1.21 | 1.86 | 1.93 [1.31, 3.12] |
| **c16c R60 K12 s24 Z12k** | **15.3 s** | **2.20** | **2.34** | **2.65 [1.60, 3.84]** |
| c16d R120 K4 s8 Z24k | 22.6 s | 0.94 | 1.66 | 2.02 [1.19, 3.27] |

Against the predictions: c16a regions 1.85 below the predicted 2.2–2.8 (24 000 states cost more time than they save once the lane is controlled); the line allocation gains nothing per region (refuted, ×1.1–1.3 predicted); round 14's model optimum c16c is the best on both measures, beyond "within 20% of c16a"; K 16 against K 4 at fixed states gains ×1.1 per region and ×1.2 whole. With 36 replicas a whole-fuel FOM carries about ±24% (1 sd) from the replica count. Not yet counted: the field build (RESOLVE, consistency, tables), which a statepoint claim must include or amortize over many runs on one field.
- **Round 17 queued (24 Dec) [P].** (1) c16c to 108 replicas (whole-fuel FOM to about ±14%) and six allocations around it (rays 40/90, add-back states 8k/16k, 16 energies, 48 sites); prediction: c16c stays within 15% of the best, whole fuel 1.8–2.6, regions 2.2–2.6. (2) The field's cost: the whole precompute rebuilt from nothing and timed per stage, plus the run-built tables; listed with the geometry file (2.7 h, per mesh) and the whole-fuel control's table (field-specific, about 72 runs); 12 replicas of c16c on the rebuilt field must agree with the production field's mean within 2 sd (exactness of the rebuild) and use the same geometry file (field independence). (3) A burned state: analog depletion to 10 MWd/kgHM, the field rebuilt at that composition (the supported route; a stale BOC field needs the composition's kernel tables and data term, which the plain run cannot take yet, so the fixed-base-field idea of the amortization theory waits for that plumbing), c16c with control lanes there against 48 analog replicas at the same composition: FOM within 30% of the fresh-fuel value and the mean within 2 sd of analog.
- **Rounds 17 and 18 (25 Dec, hpc_out15, hpc_out16) [M].** **Round 17, part 1:** with 108 replicas c16c gives whole fuel 0.99 without and 1.78 with the whole-fuel control, median region 2.15 / 2.35 (round 16's 2.20 whole was the upper side of 36 replicas' scatter). None of the six neighbouring allocations beats it beyond noise (controlled regions 1.85–2.41, whole 1.16–1.80); 8k states and 48 sites tie on the regions. **Part 2, the field's cost:** the whole precompute rebuilt from nothing took about 1.0 process-hour (CE work directory 0.38 h, relift 0.05, RESOLVE 0.05, cc 0.01, cc_p1 0.03, shadow 0.01, QOI lanes 0.06, the run-built tables 0.42 h of which the U-238 constants 0.22 h), half a run; the geometry file 2.7 h once per mesh; the whole-fuel control's table 166.5 process-hours of active generations (72 runs), field-specific and by far the largest item. c16c on the rebuilt field agrees with the production field's mean (−0.68 sd, 12 replicas) with the same geometry file, which confirms both the rebuild's exactness and the file's field independence. **Part 3, 10 MWd/kgHM** (analog depletion, every chain nuclide present): the field rebuilt there (1.3 h), c16c regions 1.75 and whole 0.79 against analog at that composition, ×0.81 of the fresh-fuel values, inside the 30% criterion; means agree with analog (−0.49 sd; fresh fuel −0.92 sd). **Round 18 (the other agent's Volume IV levers):** the capture-matched add-back importance is refuted: c18cap regions 2.08 controlled against c16c's 2.35 (predicted 3.7–4.7), whole 1.01; the 50/50 table ties c16c (2.49 / 1.33); no table 2.02 / 1.16; with the capture table, 6k and 24k states are worse (2.07, 1.83). **Half the bank doubles B** (1.77e-4 against 0.95e-4 at 13.3 against 15.1 s; regions 1.34): the prediction "within ±10%" is refuted, and so is, at today's lower floor, round 5's "four times the bank leaves B unchanged". The bank's transport noise is now the floor, and a larger bank is the next allocation test (×2 bank predicted ×1.2–1.3 on the regions from B ∝ 1/N_B and 2.7 s of flights per 100% bank). Every mean lies within 2 sd of c16c. **L = 80.7** collisions per neutron produced (three analog runs: thermal 11.0, epithermal 61.4, fast 18.4 per source neutron at k 1.126), so a one-collision core run keeps a slow mode for L/(1−DR) ≈ 8 000 generations at DR 0.99; the scattering tag's net carries a correlation time of 7–11 generations, the fission tag's under one.
- **Round 19: the control's table, end-to-end accounting, and the budget for twenty (25 Dec) [M offline, P].** (1) **The whole-fuel control's 72-run table is not needed** (`gates/table_cost.py` on c16c's 108 replicas against iidP1L): a model fitted to 2–4 runs (4–9 process-hours) gives the same controlled/uncontrolled variance (median 0.55 [0.41, 0.95] at 4 runs, 0.56 with all 72), one run 0.63, and a 2- or 6-fold cross-fit among the campaign's own replicas 0.57 / 0.56 at no extra cost, means within 0.06 sd. The 166 process-hours of round 17 drop to zero for any statepoint computed as several replicas. (2) **End to end, one statepoint** (`gates/e2e_fom.py`, c16c, median region, field 1.0 h, geometry file 2.7 h per mesh): speedup 0.24 at a regional relative error of 1e-3, 1.26 at 3e-4, 2.0 at 1e-4; with the geometry file shared by 100 statepoints 0.64 / 1.77 / 2.11. The fixed precompute decides small and medium precision; the run's FOM decides high precision. (3) **The budget for twenty** [D]: c16c's median region is B 7.6e-5 + D 1.9e-5 + rest (1.13e-4 per generation at 15.3 s, flights 2.7 s per 100k bank). With B ∝ 1/N_B (round 18), the optimal bank is about 3× and gives ×1.3; the add-back and the remaining floor then hold the FOM near 3. Twenty needs the product of relvar and time cut a further ×7, which at fixed cost means the injected weight times its importance-weighted weight (B ∝ W·Ŵ) cut ×7: the mean injected |w| is 3.5 per unit production today, so the field would have to match continuous energy pointwise to a few tens of per cent where the injection lives (moderator 4 eV–5.5 keV 40%, fast moderator 26%, fuel epithermal 14%, thermal moderator 10%). No lever built or measured so far does that; round 9's stored basis is worth ×1.4–1.9 on B. Twenty is therefore a field question (an evaluated, continuous-energy low order), and with the precompute included it also needs the field's own cost far below an hour. **Round 19 queued:** the bank scan (2× and 4×, two tables) and the depletion responses (U-235, U-238, Pu-239/240/241 fission and absorption, Xe-135, Sm-149, flux) at 10 MWd/kgHM with the control lanes extended to the multigroup flux that their low part uses (`gcl_mg_I_gen`, `gates/gcl_responses.py`), against analog with the same responses (`analog_supercell.py --responses`).
- **Round 19 results: the bank is not the lever (26 Dec, `hpc_out17/report_round19.txt`) [P].** The bank scan on c16c (36 replicas each, geometry-file control, whole-fuel cross-fit control): median per-region bank term B per generation c16c (100k) 7.6e-5, production table at 2× 7.5e-5 and 4× 4.6e-5, the 50/50 table at 2× 5.5e-5 and 4× 5.2e-5, at 15.3, 18.2–18.7 and 24.1–24.5 s per generation. Controlled FOM against analog (whole fuel / median region / by share rank): c16c 1.78 / 2.35 / 2.55; shape 2× 1.28 / 2.16 / 2.42, 4× 1.66 / 2.54 / 2.42; mix 2× 1.42 / 2.70 / 3.15, 4× 1.31 / 2.38 / 3.10. None beats c16c beyond the 36-replica spread (whole-fuel relvar brackets about ×1.6 wide), and the mix table's edge is in the regions only. Together with round 18 (half the bank doubles B) this gives B ≈ b_f + p/N_B with b_f roughly 0.3–0.5 of B at 100k: part of the bank term is fed by the add-back's injected weight through the states and does not fall with the population. Round 19's "optimal bank ×1.3" is refuted at the measured cost (×1.0–1.15), and the budget for twenty is now entirely the injected weight, which is the collision-consistent field's lever (next entry). **Part (b) produced no replicas:** in the first submission the node's fixed constants (round 17) lacked the cone response rates and every c19r replica stopped at start-up (fixed in 1ef73d2: `const_fixed_u238_resp.json`, built once by its own job); the resubmission also left no c19r output, cause under investigation.
- **Round 21 results (28 Dec, `hpc_out21/report_round21.txt`) [M].**
  - **Gate P1 (c21p, 36 replicas, 60 per-region RESOLVE adjoints on the production field, 2-fold cross-fit):** corr(R_j, Z_j) median 0.54 [0.33, 0.69]; controlled / own variance per region 0.73 [0.56, 0.92] with β = 1 (0.77 fitted), whole fuel 0.56 (the 84-cell whole-fuel control on the same replicas: 0.64). Unchanged for windows shifted back 10–30 generations. The prediction (0.35–0.6 per region, 0.3–0.5 whole) is missed, the refutation (above 0.85) is not met: the analog-type adjoint does see production's importance, but explains only about a quarter of the regional variance. [I] The per-region gain is about ×1.35, not the projected ×2.5; the Product Structure report's production projection (median region about 6 on today's field) becomes about 3.
  - **c21p's FOM against analog (GF control, no whole-fuel control): median region 1.60 (2.06 by share rank), whole fuel 0.65,** below c16c's 108-replica 2.15 / 0.99 with the same configuration. Together with c16c's own 36-replica sets (whole fuel 2.20 and 0.99), the whole-fuel variance from 36 replicas scatters by more than ×2: its tails are heavier than the √(2/35) rule assumes, and whole-fuel comparisons need 100+ replicas.
  - **Responses on the QOI lanes (c21r at the node, 36 replicas, both sides tallying all twelve):** median region by share rank / whole fuel, with the geometric control lanes: U-235 f 4.32 / 1.28, U-235 a 4.13 / 1.16, U-238 a 2.56 / 1.06 (was 0.43), Pu-239 f 6.16 / 0.46, Pu-239 a 6.24 / 0.73, Pu-240 a 9.64 / 5.62 (was 0.32), Pu-241 f 4.95 / 0.89, Pu-241 a 4.91 / 0.90, Xe-135 a 4.51 / 0.91, Sm-149 a 7.16 / 1.28; U-238 f 0.25 / 0.14 and the flux 0.32 / 0.22 stay below parity (their lane errors are controlled 0.013–0.014, against 0.002 elsewhere: the fast range is not on the lanes). U-238 fission is +3.95 sd from analog again (+3.45 in round 19, both low-part modes), so it is a systematic difference in one of the two estimators, not noise; four responses sit at −2.1 to −2.5 sd. [I] With a resonance-resolved low part, ten of the twelve depletion responses gain 2.6–9.6 per region at 10 MWd/kgHM; the fast-range responses need a fast-range low part.
  - **Lattice scaling, analog (rows of g30 pins, reflective, 12 replicas each, 5000 particles per pin):**

| pins | dominance ratio | true / naive per-pin variance | FOM per pin / single pin |
|---|---|---|---|
| 1 | — | 0.69 | 1.00 |
| 4 | — | 0.71 | 1.45 |
| 16 | 0.33 | 1.06 | 1.11 |
| 64 | 0.88 | 2.80 | 0.41 |
| 128 | 0.95 | 3.39 | 0.32 |

    (12-replica variances are uncertain by about ±40%; the 4-pin dominance ratio estimate was not meaningful.) Analog's per-pin efficiency falls ×3 by a dominance ratio of 0.95, through inter-batch correlation that its batch statistics do not see (×3.4 underestimate at 128 pins). [I] A method that keeps its pincell ratio per pin at this scale gains that factor on top; RMC's own slow mode, without the coarse rebalance, is the open question (next round, with the multi-pin port).
- **Rounds 25 and 26: the three devices in production (30 Dec, `hpc_out25/report_round25.txt`, `hpc_out26/report_round26.txt`, report of the same name) [M].** Whole-fuel U-238 capture variance against 144 production replicas (90% interval), then FOM against analog, whole / median region, without inactive generations and precompute:
  - injection balanced in six bands with comb and children (bhi) 0.22 [0.15, 0.31], 3.6 / 2.6; residual × 0.3 (n_r30) 0.12 [0.08, 0.17], 6.5 / 14, so V follows ρ² (the decision rule "build the field" is met); snapshot lanes 0.84, 1.2 / 3.2; lanes with comb and children 0.51, 2.0 / 3.0; **all three with ρ = 0.3 emulated 0.08 [0.05, 0.12] at 6.4 s, 25 / 19**.
  - comb alone 0.57 and comb with children 1.53 contradict each other; replica variances of 36–48 runs scatter more than χ² (random streams checked, no outlier). With the runs' own lowest frequency included both are ≈ 0.85–0.9, the balanced injection 0.26, ρ = 0.3 0.13. Judge single sets of 36 with this estimate.
  - Rows with the crossing corrected: inflation 4.9 (16 pins), 5.9 (64), so ≈ 5 stands. Water: balancing does not pay (27.7 against 15.6 s per generation, not investigated). fg32's gain was scatter.
  - Node, lanes with comb and children, region / whole: U-235 f 4.7 / 1.1, Pu-239 f 7.0 / 0.54, Pu-240 a 14 / 9.1, Pu-241 f 5.1 / 0.82, Xe-135 5.3 / 1.4, Sm-149 8.0 / 2.4, U-238 a 3.5 / 1.6, U-238 f 0.14 / 0.07, flux 0.38 / 0.30.
  - **Start-up**: per-generation noise resonates at a period of ≈ 140 generations, and every run starts with the same ringing (+0.15%, −0.09%, −0.06%, +0.07% in the first active windows) until generation ≈ 150. Thirty inactive generations are too few; the mean effect at 480 generations is +0.005%.
  - **bhj produced nothing** because its laws were fitted without the field's constants and held A_B = nan, which `balance.py` multiplied by 1 − ρ = 0. Reproduced and fixed. c24cr's fixed table removes the bank's response to a and k, the k loop rings and runs end early.
- **Biases (30 Dec) [M, D].** Injected totals and constants cleared: the injection's net equals X/k − L to 5 ± 6 pcm; 24 000 samples move k by −11.8 pcm, leaving +16 ± 4 pcm against 1.12660. **In-bin shape**: the add-back subtracts Kφ~ with exact energy shape and adds it back flat in each of 6000 bins; the missing source biases U-238 capture by −2.4×10⁻⁴ (−0.8, −0.3, −0.1 with 2, 4, 8 sub-bins; `gates/inbin_bias.py`) and k by +9–10 pcm. Fix: four sub-bins (suffix `_d`). **U-238 fission** at the node +0.064% ± 0.011% (5.8 sd), U-238 absorption −0.025% ± 0.008%: unexplained; spectra, delayed neutrons, angular law, physics settings cleared. Decisive check: the one-generation identity <σ, TQ> + ∫ r_s H = ∫ Q_f H (`gates/identity_gate.py`), round 27.
- **The energy march: a converged field for the pin (30 Dec, `snapfield/march.py`) [M local].** No upscatter, so one pass from high to low energy solves the pin on 47 386 bins in 10 min on two cores: k 1.12478 (MC 1.12660), U-238 capture 0.3527 (0.3511), neutron balance 4×10⁻⁵. Each incident bin's kernel has to be normalized over its outgoing bins (10% loss otherwise). A reference and a pin-level field, not a full-core low order. The snapshot low order (`snap_field.py`, 200–300 energies, 1–3 min) conserves neutrons but its closed loop does not settle (k 1.156, 1.131, 1.095, 1.112 in successive refinements).
- **What the injected weight consists of (30 Dec, `IG_DUMP`, local) [M].** |r_s| per birth, g30: production 0.38; 64 lines and 1024 control directions 0.295; control from the march 0.276; exact first moment at all energies 0.257; exact second moment 0.248; noise-free 0.191. A converged isotropic field therefore gains only 6%: its region-level nets are right, and the weight is structure its form cannot hold (first moment above 40 keV and in the fuel 0.05, second moment 0.09, inside moderator regions 0.035) plus evaluator noise. **The field and the evaluator have to be improved together**: each alone looked useless (rounds 7, 8). **But it does not pay with the present evaluator**: the injection's efficiency goes as W²c (c time per state), and relative to production it is 1.0 (16 lines, 512 directions), 1.3 (1024) and 1.7–1.9 (64 lines, 1024); only the bank's part gains (W² 0.68 to 0.43). The cost is the control's sampled mean, which needs more directions the smaller the residual. **Next device: a control with an exact mean** from the march's stored flux (region × energy bin × moment; its collision at any outgoing energy is a difference of cumulative sums for isotropic CM scattering), no directions at all. Round 19 measured that the stored flux leaves 0.03–0.07 of the per-direction variance, and the 2D laboratory of 26 Dec that it works best as a correction of the lattice control's sampled mean (injected weight 0.18, against 0.43 as the only control and 0.74 without any, 16 samples). Build that combination: 16 lines, 128 directions, W ≈ 0.20–0.22 at about production's time per state, i.e. W²c 0.3–0.4 and the bank 0.3 [P]. **This does not reach twenty** (an earlier version of the report said it would): it is ρ ≈ 0.55 while twenty needs 0.35, so the estimate is 10–15 × analog for the pin total and about 10 for the median region, before inactive generations and the precompute.
- **Correction (30 Dec): `--field-p2` was wired wrongly.** `ConeTable::eval_p1`, used by the state term and the first flights, returned the first moment only, while the lines carried both. Round 7's "the second moment adds nothing (0.79)" is void, and any run with the option would have been biased (none in production). Found by projecting the injected particles on the stored moment (one without it, zero with it); now zero in every populated range.
- **Rounds 27 and 28 (31 Dec, `hpc_out27/report_round27.txt`, `hpc_out28/report_round28.txt`) [M].**
  - **Every balancing device with snapshot lanes on the present field (bhj_s, 48 replicas):** variance 0.21 [0.15, 0.30] of production's (predicted 0.3), 13.7 s, FOM 4.6 whole / 3.4 median region. Node, whole / region: U-235 f 2.1 / 5.8, U-238 a 4.3 / 4.0, U-238 f 0.81 / 0.68 (was 0.07 / 0.14), Pu-239 f 1.3 / 8.2, Pu-240 a 10 / 15, Pu-241 f 1.6 / 6.2, Xe-135 10 / 8.9, Sm-149 9.4 / 13, flux 4.0 / 3.4 (was 0.30 / 0.38). Without inactive generations and precompute, law from replicas.
  - **Balancing removes the 140-generation resonance:** variance of n-generation means times n is 3.4, 7.7 (n = 10, 40) for n_s_d and 0.39, 0.50 for bhj_s (10⁻⁵).
  - **Four sub-bins (n_s_d, 108 replicas) remove the biases:** capture +0.016 ± 0.004% (predicted +0.021), k 1.12661 ± 2 pcm (pooled analog 1.12660 ± 2), U-238 fission at the node +0.008 ± 0.014% against +0.059 ± 0.010% for seven sets on the production field. The size of the last is not understood (first-flight estimate < 0.01%). Identity for U-238 capture −0.026 ± 0.008% (production field), −0.008 ± 0.010% (sub-bins), −0.008 ± 0.010% (converged field).
  - **Converged field (round 28):** 0.49 of production's variance unbalanced (0.84 for the present field with the same lanes), 0.16 with all devices (predicted 0.1–0.25): the variance follows W² for a real field. 25.9 s, so no gain in speed. **It has no start-up transient** (+0.001 ± 0.004% in the first window, +0.15% otherwise): the transient is the net weight an inconsistent field injects per band. Its bank fills in 10–20 generations.
  - **With the start-up counted** (150, 15, analog 10 generations), pin total at 0.1 / 0.03 / 0.01%: bhj_s 0.2 / 1.6 / 4.2 × analog, converged field 0.9 / 2.8 / 3.5. At depletion's precision the start-up decides.
- **The balancing law and the field's constants from sweeps (31 Dec, `snapfield/first_flight.py`, `gates/cone_law.py`, `campaign/hpc/sweep_law.sh`) [M local].** Law = first-flight integrals of the frozen field: fuel flux per energy and tag from quasi-random rays at 64 snapshot energies, few rays at all energies for the rest, moderator from conservation, band transfer in closed form; the cone's share sampled once (+1.4×10⁻⁴ net). Constants of cc4 against round 27's 24 000 samples: X_s 0.98732(6) / 0.98737(5), L_s 0.88537(5) / 0.88540(2). Pin total from the two laws: (−4 ± 5)×10⁻⁵. 0.2–0.3 process-hours against 5.8 (constants) and ≈ 100 (law, 24 000 generations). Open: neighbouring thermal bands of the moderator (4–130 meV) differ by up to 2×10⁻⁴ and cancel. **Quasi-random rays must have their point on the scored path**, not 40 cm upstream, otherwise the error falls like random sampling.
  - The cone correction still pays with both moments stored (|r_s| 0.294 with, 0.324 without, g30, ccr, 16 lines).
- **Correction (31 Dec): graphite density in `march.py`** was 8.3×10⁻⁴ too low (natural mass instead of the data file's). Round 28's field carries it as a control, so its results are unbiased. Found by comparing the sweeps' cross sections with production's.
- **The fast residual (31 Dec, `fastres/`, README there) [M local, two replicas each].** The whole scattering residual of a converged field by vectorized continuous-energy lines at every state, no long rays, lanes, difference term or cone. Variance × time for U-238 absorption on the fresh graphite pin, from replica differences: pin total 1–3×10⁻⁶ (analog's capture 4.07×10⁻⁴), median region 6–8×10⁻⁵ (3.72×10⁻³). With the preparation (≈ 400 process-seconds) and three inactive generations counted: about 50 for a pin total at 0.01%, no gain at 0.1%. Round 31 tests this with 96 replicas on graphite, burned fuel and water.
  - **What the injected weight consists of now.** 0.174 per neutron produced with a resolved evaluation on a region-flat field, of which 0.027 was the rise of the flux in the outermost microns of the fuel at 30–300 eV. Rings there: 0.144. Evaluator noise adds 0.03–0.05. Directions aligned with the outgoing one reduce the noise at no cost (the incident energy depends on that angle alone).
  - **Proposal.** Uniform cells in lethargy and radius gave a second moment 4.2 × W². An adaptive partition in energy, depth and direction gives 1.7 × W².
  - **The start-up is the field's net per band, and it can be removed exactly.** Factors of the emission per band and material from one linear solve: the rates stay within 0.02% from the first generation (was −0.3% ringing at 140 generations). The rebalanced k of a coarse 81 s march (1.12951) is 1.12676.
  - **Variances from batches of one run are misleading while a common transient is present**: 1×10⁻⁴ from batches against 3×10⁻⁶ from the difference of two replicas.
  - **The eigenvalue of the iteration enters the rates in first order** (slopes −1.0 U-238 fission, −0.6 flux, −0.25 U-238 absorption). Restarting its average at the first active generation fed 10⁻⁴ of slow noise into every rate.
  - **Constants.** Forward rays rarely cross the fuel: backward lines started in it converge 30 times better at equal cost. Random energies in bins that resolve the total cross section leave 1×10⁻⁴, because partial resonances vary more: integrate them exactly. An imbalance of 3×10⁻⁶ per collision is 1.5×10⁻⁴ of the births after 45 collisions.
  - **Water**: `elastic_below` integrated hydrogen's angular table 256 times per band. With the cumulative tables flights take 1.2 s instead of 16 s, which also explains round 26's "balancing does not pay in water".
- **Corrections (31 Dec).** (1) `march.py` interpolated the angular law across the incident window, which put up to 20% error into the emission at carbon's MeV resonances. Round 28's field carried it as a control, so its results are unbiased but its injected weight was too large. (2) Residual weights quoted during the day before the volume factor was found (0.09–0.17) were half the true ones. (3) The march's k of 1.12478 and capture of 0.3527 were ray statistics (1024 rays with their points 40 cm upstream): with the point on the scored path 1.12706 and 0.3507.
- **Round 31 (run 1 Jan; `campaign/hpc/round31_slurm.sh`) [M]. The fast residual is confirmed on four problems against 240 analog replicas each.**
  - **Efficiency of the run** (variance × time, 96 replicas of 3 + 100 generations, 12 per node): every response in graphite at least 41 × analog, pin totals and median regions alike, in water at least 15 × (14.8 the lowest). U-238 fission and the thermal fissions in water are the weakest (15–22 ×). A generation takes 5.8 to 9.5 s.
  - **Accuracy.** All 46 means agree with analog, at relative errors of 4×10⁻⁶ to 10⁻⁴ (χ² 0.2 to 2.8 per response, responses strongly correlated, worst 2.6 sd). k: 1.126626(5), 0.916843(4), 1.319434(5), 1.172705(4) against 1.126578(46), 0.916793(44), 1.319494(45), 1.172706(41). The second preparations move k by 1.6 to 3×10⁻⁵ and rates by up to 9×10⁻⁵ (U-238 fission): the constants' error.
  - **Gate.** Residual against its law, χ² per cell: graphite burned 1.0 to 1.7, water 1.0 to 1.5, but **graphite fresh 2.5 with single cells 5 to 6 sd off**. The sums agree within 2 sd and the rates with analog, so the effect is below the errors quoted, yet the law of that preparation is measurably wrong. One full replica here on the same problem gives χ² 0.99 (largest 2.3 sd) with today's constants (200 snapshot energies) and 1.31 (3.4 sd) with 120, the number of round 31. So the change helps, but round 31's 2.5 is not fully reproduced; round 32's gates will tell.
  - **The preparation now decides.** It took 80 to 110 s on 16 threads, 1300 to 1800 process-seconds, three times the two-core figure (poor scaling). Counting it, the slowest response gains 10 to 71 × for pin totals at 0.01% and 9 to 91 × for the median region at 0.03%, but only 1.4 to 13 × for the median region at 0.1%, and nothing for a pin total at 0.1%. For twenty at 0.1% in the median region the preparation may take at most 76 s (graphite, fresh), 1080 s (graphite, burned) and 460 s (water, burned). **In fresh water the run alone gains only 22 ×**, so twenty at ordinary accuracy needs a faster run there as well, not only a cheaper preparation.
  - **Allocation.** 24 000 states and 100 000 particles are near the optimum in graphite; in water 12 000 states are as good. 12 lines with 384 directions instead of 24 with 768 change nothing within errors at 74% of the time. Without exact cancellation the gain drops to 1–9 × (graphite) and 0.4–2 × (water): **cancellation is worth a factor of 14 to 54 in graphite and 29 to 118 in water.**
- **The run 2 to 7 times (the flux 1 to 2 times) and the preparation 5 to 6 times more efficient (1 to 2 Jan; local, two seeds) [M local].** Round 33 tests all of it on the cluster, whole calculations included.
  - **Where the water pin's time and variance went.** One bank's region scores make nearly all of the regional variance per generation: thermal fission noise comes from the few particles below 0.03 eV, capture noise from fuel particles on resonances. The bank was not placed where the scores are, and two thirds of a generation went into cancellation and states.
  - **Importance (×2 to 3).** The bank is chosen by a density that minimizes the product of all responses' regional variances, learned from squared scores, plus the variance that a collision adds to a particle's future value. Two traps: the choice must keep the net weight of every band and class (ordered by energy alone it moved nets twenty times more than the systematic comb), and capture gains only if the states follow the same importance.
  - **Height-free cancellation (×2).** Nothing depends on z, so the axial length of the first flight is no label: 20 µs per candidate instead of 105, and more pairs cancel.
  - **Lines and directions chosen per material and band (×1.5).**
  - **Preparation 440 → about 80 core-seconds.** Single precision march with 256 rays and a loose inner tolerance, fewer lines at every energy, no line longer than 60 cm (one batch of fast energies took two thirds of the time), pilots with the chosen lines. Errors of one set of constants: pin totals 1 to 3×10⁻⁵ (U-238 fission 10⁻⁴), regions 1 to 3×10⁻⁴, k 1 to 2 pcm.
  - **Refuted on the way.** Forward rays for the constants (several times worse per cost than quasi-random backward lines). A coarser energy grid of the march (residual's second moment ×10³ with bins twice as wide). Fewer snapshots in graphite (192 are needed; 64 leave three times the error in the law). Finer balancing bands for U-238 fission (no effect).
  - **A flaw of the constants found with burned fuel.** One set gave a gate of χ² 3.1 (8 sd between 55 and 180 keV). The length of a backward line depended on the other energies of its batch; snapshots and full spectrum come from different batches, and the combination's large coefficients amplified the difference of the ends from 4×10⁻⁵ to 2×10⁻³ of the flux. U-238 fission was off by up to 5×10⁻⁴ (water, burned), the law by 1.5×10⁻⁴. The end now depends on the line and the energy alone. This is the likely cause of round 31's χ² of 2.5 [I]; round 32 still runs with the flaw, so its gates and U-238 fission have to be read with that in mind.
  - **Lattices.** The constants of a lattice spent 40% of their time copying tables in a cache-hostile order (392 → 232 s for the graphite checkerboard). The preparation of a lattice costs 110 (water 3 × 3) to 175 core-seconds (graphite 2 × 2) per pin, against 65 to 80 for a pin cell, because its pins have no symmetry of their own. Two runs on the water lattice agree with round 31's version within 2×10⁻⁴ in all twelve responses and with each other within 3×10⁻⁴ in the pins (older preparation, before the flaw was found).
  - **Correction.** The "run-long offset" of U-238 fission suspected on 1 Jan does not exist: two runs of 500 generations show a correlation time of about five generations and none beyond ten. Batches shorter than 20 generations underestimate its variance by 2 to 4, which explains the scatter between runs.
- **Lattices of different pins (1 Jan, `fastres/README.md`) [M local].** One march for a reflective box of pins with any fuel in each. Checks: kernel on lattices of identical pins equal to the single pin state by state, tracer equal to OpenMC's, 2 × 2 checkerboard of fresh and burned pins against two analog runs (k 1.05064(3) against 1.05063(15), pins within 0.1%, which is analog's error). What the strict test of the law found on the way: 120 snapshot energies and a basis shared with lines from the pins' interfaces left 2×10⁻⁴ in the fuel's law (now 200 and separate bases), and 4096 line pairs per interface leave 10⁻⁴ above 50 keV in water (now 65 536). Tables take 0.15 to 0.2 GB per pin at 12 × 12 mesh cells. Water, 3 × 3 pins around an empty one: with those changes the law agrees with the residual of 20 sets of 216 000 states, χ² 1.28 per cell (11.7 before), largest offsets 2×10⁻⁵.
- **Round 29 (run 31 Dec, read 1 Jan; `campaign/hpc/round29_slurm.sh`) [M]. The sweeps' law is refuted for reference accuracy; the gain of balancing is confirmed.**
  - **Gain.** bhj_s_d at the graphite pin (96 replicas): 4.2 × analog for the pin total, 2.9 (by share) to 3.8 (by region) for the median region, without precompute and inactive generations. Smaller allocations lose: 3.6 / 2.0 with 6 lines and 50 000 particles, 2.0 / 1.6 with 4 and 30 000.
  - **Bias.** The prediction was refuted if the capture moved by more than 0.005% from n_s_d. It moved by −0.018 ± 0.003% (−0.022 and −0.020% in the two smaller allocations, which use the same law). In water −0.28 ± 0.03% from analog (−0.03% without balancing). At the node the balanced set and the set without an injection law (bh_s_d, round 27) differ by eight to nine standard deviations in U-238 absorption, Xe-135 and Sm-149. The bands of the law were off by up to 1.9×10⁻⁴ against production (χ² per cell 9 to 13), which the Pin Totals report took for harmless cancelling differences. They are not.
  - **Why it matters beyond this method.** Balancing sets every band to its law without noise, so an error of the law goes into every response and no replica spread shows it.
  - **The fast residual gives the unbalanced value.** Its law comes from the same tables as its residual. U-238 capture per neutron produced, from four preparations: 0.351190(2), 0.351153(13), 0.351153(8), 0.351134(4), against 0.351155(8) for n_s_d (+0.010 to −0.006%), 0.351092(4) for round 29 and 0.35117(7) for analog. The spread between preparations, about 7×10⁻⁵, is the error of the constants so far.
  - **Test made sharper.** A single run resolves its own law to 2×10⁻⁴ in the net only. `run.py` now stores the residual less its law per band and `pool.py` pools it over replicas (about 2×10⁻⁵ for 96 × 100 generations). Two samples of 80 and 120 sets at the graphite pin: χ² per cell 1.44 both times, deviations common to both of 2 to 3×10⁻⁵ in 0.6–1.3 eV, net +1.5×10⁻⁴ ± 1.4×10⁻⁴. Water, 150 sets: χ² 1.62, largest deviation of a band 5×10⁻⁵, net +5×10⁻⁵ ± 9×10⁻⁵. Two water runs with the law and two without (60 generations each, about ±0.01% in the capture) differ by +0.0005% in U-238 capture, +0.011% in the flux, +0.03% in U-238 fission and 0.0004% in k, so nothing like the −0.28% of round 29.
  - **Node against analog.** The two RMC sets pooled differ from analog by −0.033% (Xe-135, 4.8 sd), −0.029% (Sm-149), +0.023% (flux) and +0.034% (U-238 fission, 3.6 sd). One of the two sets carries the biased law, so this needs an independent method: round 31 B.
- **Checks of new ideas (30 Dec, late; single local tests, g30) [M local].**
  - **RESOLVE's own moments suffice.** Field cc with first and second moments from RESOLVE's random ray sweep (`resolve_cc.py --p1 --p2`, all energies, 2 min): |r_s| 0.249 per birth, against 0.248 for the march's field at the same settings (12 000 states, 64 lines, 1024 directions), although the moments are 20–40% (L1) off the converged ones. The march is a reference, not a requirement, and the field can come from RESOLVE itself (shown on a lattice of 3×3 pins). Limit for a core: one crossing matrix per pair of materials, so many burned compositions need lanes without crossing matrices (the snapshot lanes) in the low order as well.
  - **Short histories for fast responses** (`gates/fast_histories.py`): births from the fission source followed by ordinary flights and stopped at a cutoff, no iteration. FOM over a full analog calculation: U-238 fission 13 (cutoff 1 MeV) and 4.8 (100 keV), flux above 1 MeV 12 and 4.6 (about 10%). 0.9% of U-238 fission lies below 1 MeV and stays with the residual run. The time is shared with that run, so the net factor is smaller. Unbiased only if the source passed on is.
  - **Lines shared by the states of one position: does not pay** (`theory_lab/shared_lines/`, below 20 keV). The time per state falls by at most 2 (attenuation at each state's energies dominates, not tracing), and the states are correlated: 16 thermal states in the moderator carry the information of about 1 (design effect 15), 4 at 4–30 eV, 1.6–2.3 at 30–300 eV, 1.1–1.7 at 0.3–5.5 keV. A gain (below 2) only in the last range.
  - The same evaluator with the stored flux as the only control needs as many lines as the present control at equal time or more (moderator 0.3–5.5 keV: W 0.060 at 64 lines, 0.031 at 256, floor about 0.012). The gain has to come from the combination.
  - **Proposed, not tested [P]: energy-ordered bank** (31 Dec: less urgent, since balancing removes the ringing and a band-consistent field the start-up). Process the signed bank from high to low energy in blocks, one pass per fission generation, iterating only within the thermal block. By linearity the variance per cost stays the same, but there is no slowing-down start-up (150 generations) and no ringing at 140 generations. At a relative variance of 0.24×10⁻⁵ per generation, 0.1% needs about 2–3 generations, so 150 inactive ones cost most of the gain. The alternate-generation rule of the exact cancellation has to be re-derived for it.
  - **Proposed, not tested [P]: pins as replicas.** In a core, fit field corrections and the injection law as smooth functions of burnup and environment over all pins instead of per pin type.
- **Rounds 27 and 28 (30 Dec) [P].** 27: four sub-bins at the graphite pin and the node, the identity on both fields, bhj with snapshot lanes. 28: the march's field with both moments, four sub-bins, 64 lines, 1024 directions (`_m`), alone and with every balancing device, plus the identity on it. Predicted variance 0.1–0.25 of production's with all devices at about twice the time per generation, so no gain in speed over 27's bhj_s: a test that the variance follows the injected weight of a real field.
- **Pin totals: variance budget by step, exact balancing in production, and what twenty requires (29 Dec, `reports/RMC_Pin_Totals_Report.tex`, `gates/value_lab.py`, `balance.py`, `gates/attainability.py`) [M local, P].**
  - **Budget.** With the value u_j(z) = C_j(z) − R_j P(z) of a particle (expected response less R_j times expected production of its history), every step's error contributes Var Σ w u and the steps add. Whole-fuel U-238 capture, g30, c16c, per generation: injection 1.0e-5 (99% add-back; three quarters moderator states below 100 eV), comb 2.2–3.4e-6, flights 1.3e-6, exact cancellation ≈ 2.2e-6 (children's net scatters by 5.1e-3 on reweighting generations against 1.3e-3), difference term 4.0e-6: 2.1e-5 against 2.7e-5 ± 14% measured. The replicas' cell logs give the injection's coarse part independently (6.4e-6 against 6.2e-6).
  - **Known expectations.** Knowing the injection's net in 30 energy bands leaves 0.40 of its capture variance (0.28 with tag and material), 0.12 (0.10) for U-238 and U-235 fission, 0.85 for a region. The comb on a bank sorted by (sign, tag, material, energy) is exact and leaves 3% of the comb's noise. The children's nets given the flown sites are accumulated with the expected-value path tally (`set_child_cells`): χ²/dof 1.28 over 59 cells, 1.13 over 204 in a row of 4.
  - **Law of the injection.** With b_s = 1 and b_f = k_field/k the net per cell is linear in (a_s, k) alone (R² 0.993; se 4e-5 from 144 replicas). A replica law is a mechanism test only. Estimating it in the run with the add-back cannot pay (only the run mean enters).
  - **Attainability.** min V·t = (Σ √(V_i c_i))²: production 1.2 / 2.9 (whole / region, best allocation), balancing 3.6 / 3.4, residual × 0.3 6.9 / 15, both 14 / 17, with the difference term ÷4 28 / 29. Twenty for a pin total needs ρ ≤ 0.17 with the present difference term and ρ ≤ 0.47 with it ÷10. The collision-consistent ceiling (S5: 0.42 / 0.34 / 0.30 / 0.27) has the margin only with the other two devices.
  - ~~**Proposed: lanes in cross-section space**, on the ground that production's lanes average over energy sets.~~ Wrong description (29 Dec, evening): the lanes are RESOLVE's block Krylov basis on the cross sections, accurate in the integral and not at single energies. Replaced by the snapshot lanes below. Stratifying the present term's energies across rays (`--lr-lhs` bit 16) gave 0.70 ± 0.18 of its variance (60 generations each).
- **Correction (29 Dec): the rows' flights did not cross pins.** `row_cross` compared the reflected direction exactly, OpenMC renormalizes it, so most flights stayed in their pin (rounds 22b and 23 S6). Pin sums were right, the pin-to-pin coupling was not. The rows' inflation (≈5) and the comparison with rebalanced analog are withdrawn until round 25 (row16x, row64x, …).
- **Snapshot lanes: the difference term removed (29 Dec, `snapshot_lanes.py`, `--qoi-snap`, `gates/lane_lab.py`) [M local].** All of the difference term's variance comes from 4 eV – 5.5 keV, where 64 RESOLVE lanes leave the flux at one energy 8% off. L ordinary continuous-energy sweeps at chosen energies, with I(E) = Σ c_i(E) I(E_i) fitted once on training rays (greedy interpolation points), leave 0.9e-3 at L = 16, 0.25e-3 at 24, 5e-5 at 48. Exact for any c (the difference term uses the same c), diagonal in every material, no crossing matrices. In production: 88 lanes instead of 328, built in 3 minutes, variance per generation of the pin total's difference term 1.5e-7 with 8 energies against production's 4.9e-6 and 2.9e-5 with 32 energies (median region 3.1e-7 against 1.6e-5), generation 5.6 s against 8.5 s at reduced injection. Same rays, same answer: +0.03% ± 0.07%, regions χ²/dof 0.60. Bins whose cross section varies by more than 0.3% must be divided (the bin error dominated otherwise). Open: lanes needed at the depletion node and in water (round 26). The tally `Dl_gen` also holds the current part's first flights (mean +0.0007), now with 20 000 samples per generation.
- **Reference k of the graphite pin sharpened (29 Dec) [M].** Analog rows of 4–128 pins and the single pin pooled: 1.12660 ± 1.8 pcm (χ² 3.7 for 4 dof). The residual runs: 1.12688 ± 1.1. The offset is +28 pcm, 1.7 standard errors of the shared constants (17 pcm). Round 25 H decides.
- **U-238 fission at the node, pooled (29 Dec) [M].** Round 23 S1 alone shows no offset in any energy band (total −0.001%, bands within 1.2σ), but its analog reference has 24 replicas. All sets pooled: RMC 0.812362 ± 0.007% (four sets, χ² 7.9), analog 0.811868 ± 0.019% (two sets, χ² 3.3), +0.061% ± 0.020%. Open; round 26 E adds 240 analog replicas.
- **Cancellation on every generation is biased (round 23 `xe`) [M].** Whole-fuel capture +0.34% (16σ), k −149 pcm against the other residual runs (−121 against the pooled analog), as patch 0059's rule predicts. Its FOM of 1.00 is not a result.
- **Round 26 (29 Dec, `campaign/hpc/round26_slurm.sh`, results to `hpc_out26/report_round26.txt`) [P].** Snapshot lanes alone (n_s, predicted 0.79–0.87 of production's variance), with the free balancing (bh_s, 0.53–0.68), all three devices with the emulated residual (bhi_r30_Z3_B30_s, 0.03–0.10; above 0.15 twenty is out of reach by this route), the node, water, 240 analog replicas at the node.
- **Correction (29 Dec): the variance law of round 23 S2.** Read at first as V ∝ W^1.2. The null addition is a reweighting, V(η) = a + b(1 + 2η²) + c(1 + 2η)², and with all four points (bank part 3.5, 4.4, 4.0, 16e-5 at η = 0, 0.25, 0.5, 1) the best fit is a = 0, but the 90% interval for the floor's share is 0–0.8: the ladder does not decide. Tested directly by round 25's `--field-scale 0.3`.
- **Round 23 results (29 Dec, `hpc_out23/report_round23.txt`) [M].** S2: whole-fuel 7.6 / 7.8 / 19.4e-5 at η 0 / 0.25 / 1. S3: groups 64 and 128 or reach 15 cm do not pay; fission groups 32 whole-fuel 2.8e-5 against 7.6e-5 with 12 replicas (to be confirmed). S4 water under the evaluable laws: whole 0.51, region 0.64 of analog without control lanes, −0.06% (−2.1σ). S5: ceiling 0.424 / 0.337 / 0.299 / 0.267 at 4,8 / 8,16 / 16,32 / 32,64 shells, the thermal moderator (0.78) the remainder. S6: analog rows with the pin rebalance have inflation 0.76 (16) and 1.03 (64). k lies +29 to +41 pcm above analog in every configuration; the shared constants' own error is 17 pcm, analog's 10.
- **Round 22a results (29 Dec) [M].** A quarter of the tally-only energies for the responses: U-238 fission offset +0.104% → +0.046%, flux gone, their FOM lower, the rest unchanged. Not adopted.
- **Round 25 (29 Dec, `campaign/hpc/round25_slurm.sh`, results to `hpc_out25/report_round25.txt`) [P].** Balancing (b, bh, bhi, bhj), the smaller-residual oracle, round 24's table, the node with twelve responses, water, the rows again, budgets by response, 24 000 samples of the constants. Predictions and decisions in the report's Table 5.
- **Round 22b results: residual rows (28 Dec, `hpc_out22/report_round22b.txt`, `gates/row_analyze.py`) [M].** Rows of n g30 pins at 25 000 bank particles per pin, 240 active generations, against round 21's analog rows. Per-pin inflation (true over naive) 5.12 / 5.58 / 4.93 for n = 1 / 16 / 64, flat, against analog's 0.69 / 1.06 / 2.80 (3.39 at 128). The pin-wise rebalance (to the pins' mean) brings it to 2.60 (16) and 1.99 (64). No bias beyond 0.013% (rows' pins against the single pin). FOM per pin against analog at the same n, with the field shared by the row / with the field's time charged to every pin: row1 0.113 / 0.113, row16 0.61 / 0.063, row16r 1.30 / 0.14, row64 1.05 / 0.061, row64r 2.66 / 0.16. The single pin at 25 000 is consistent with production's 0.99 against the heavier mesh-tallying analog (÷2.3) and its fourfold bank (÷4). The two accountings differ because the row's injection is one pin's, spread over n pins (each pin gets 1/n of the samples): row16z / row16rz of round 23 (S6) give each pin the single pin's sample count.
- **Round 23 plan (28 Dec, `overnight22_slurm.sh`, `RMC_Scoping_Campaign.tex`) [P].** Scoping campaign, each part with a stated threshold: S1 the U-238 fission offset at the node by incident-energy band; S2 the variance law by a zero-mean null injection (η = 0, 0.25, 0.5, 1); S3 cancellation per cost; S4 water under the same evaluable reaction laws as graphite (no inelastic or (n,xn), stationary targets, no thermal law; H1 from `FULLXS`, ENDF/B-VII.1 on Bitterroot); S5 the collision-consistent ceiling at three shell resolutions; S6 analog rows with the pin-wise rebalance and RMC rows with the add-back states scaled with the pins (row16z, row16rz). Full reaction physics (`RMC_PHYSICS=real`) is a later phase. Round 22a (depletion responses' share of the tally-only energies, `overnight20_slurm.sh`) was not launched.
- **The bank's coarse content: its drives, and what pinning it would give (28 Dec, `gates/coarse_drive.py`, 108 c16c + 36 c21p replicas, `reports/RMC_Known_Expectations_Report.tex`) [M, P].**
  - **Clock.** The flights keep λ = 0.9955 of the bank's net signed weight per generation (memory 223 generations, in both sets). The bank holds |W| 3.41 with a standing net −0.76, almost all tag s at 100 eV–1 MeV: the field over-predicts the epithermal scattering source by about 1% of its 80 units.
  - **Drives.** The injection's net per generation (sd 0.119) is 99.3% fixed by (a_s, a_f, k): the normalization loop's (a − b)Q^F term, 93% of the per-cell injection variance. Integrated through the bank it anticorrelates with the whole-fuel response (−0.34 / −0.19): it restores. The drives are the intrinsic injection noise (sd 0.0097 per generation, correlation of its integrated effect with whole-fuel R +0.39) and the flights (0.0038, +0.25); the comb adds 0.0035. The run mean of the bank's net weight correlates +0.78 with whole-fuel R. This refines the 15 Dec model (C35–C37): the persistence is physical, the loop is not the driver, and the injection impulse control worked because it removed exactly the intrinsic part.
  - **Region against whole fuel.** Same-generation R² of the bank tally on the 84-cell content: whole fuel 0.75, median region 0.11. Run-level inter-region correlation 0.24 against analog's 0.06; the whole fuel's relative variance is about ρ times a region's, which gives the measured region-to-whole ratios 3.7 (RMC) and 9.1 (analog).
  - **Prediction for a perfect pin of the coarse content** (regression on the incoming bank, the remainder's own correlation included; c16c / c21p sets): 84 cells whole fuel ×0.23 / ×0.22, median region ×0.82 / ×0.78; tag × energy band ×0.28 / ×0.26 and ×0.83 / ×0.80; tag × radial ×0.63 / ×0.56; tags only ×0.64 / ×0.57. The energy bands carry the effect. The comb's cell noise re-enters at 0.3% of the whole-fuel variance, so a cell-conserving comb adds nothing.
  - **The S2 probe, read before its results.** The null addition η(A − B) consists of copies of the injection's own particles, which the cancellation treats as the particles they copy, so it is a zero-mean reweighting of the injection: it adds 2η² times the injection's per-state importance variance and does not test a genuinely larger residual. Fit V(η) = a + b(1 + 2η²) + c(1 + 2η)² (c ≈ 0 expected), not a power law in W; b/(a + b) is the share a collision-consistent field can remove. Central guess V(1)/V(0) 1.6–2.6 per region, 1.3–2.0 whole fuel.
- **Round 24 (28 Dec, `campaign/hpc/round24_slurm.sh`, results to `hpc_out24/report_round24.txt`) [P].** The single pin's coarse rebalance to a fixed table (`cellrebal.py`, hooked in `driver.py` after the row rebalance and before the comb; `RMC_CELL_REBAL`, `RMC_CELL_REBAL_MODE` cells or tagE). Each cell's positive weights ×(1 + α), negative ×(1 − α), α = (t − S)/A clipped to 0.9. Table: round 17's 108 c16c replicas (`gates/cell_table.py`; agrees with c21p at χ²/dof 0.62). c24cr (84 cells, 48 replicas) and c24crE (12 cells, 36 replicas), c16c's allocation, separate worktree `openmc-cellrb`. Predictions: whole fuel ×0.22 and ×0.27, median region ×0.80 and ×0.82, cost unchanged; refuted if c24cr's whole-fuel ratio exceeds 0.5; bias within 2 standard errors of c21p with the table term (0.05–0.13 of one run's sd). A table of replicas does not scale to a core: this is a mechanism test. If it holds, the scalable form is steps that conserve their own coarse expectation (residual stratified by cell and sign, flight children rescaled per cell to the parents' expected transfer, a per-cell comb), estimated at +10–20% time per generation (§9.10).
- **Round 21 (27 Dec, `overnight19_slurm.sh`, results to `hpc_out21/report_round21.txt`) [P].**
  - **Mixed representation of the collision-consistent field, measured on CC1's 1200 states [M]:** shells in the fuel and the field's regions in the moderator leave 0.337 of production's injected weight (the residual at a state is K(I − Π)ψ at the state's own point, so the mixed value is the shell value in the fuel and the region value elsewhere, exactly). The stored flux's control is weakest in the fuel's resonance range (0.31 of the per-direction variance left, against 0.01–0.08 elsewhere with shells).
  - **(p) Gate P1:** per-region generalized RESOLVE adjoints of U-238 capture per unit production on the production field (`vr_resolve.py --regions-block`, 12 blocks; `gates/p1_tables.py`), logged per generation over the injection by c21p (`--p1-table`, driver row `p1_inj`), controlled by 2-fold cross-fit (`gates/p1_control.py`, β = 1 and fitted, window lag 0 and 40). Prediction (Product Structure report): median region 0.35–0.6, whole fuel 0.3–0.5; above 0.85 region size or routing.
  - **(r) Responses on the QOI lanes:** every response's low part on the capture QOI's RESOLVE lanes (`responses.use_lanes`: Sx = ∫σ_x U_l/E dE; difference term from the records' lane flux ml0/ml1), c21r at the node. Prediction: the resonance and fast responses (U-238, Pu-240, flux) rise from 0.2–0.4 toward the capture QOI's 2.3 per region; the thermal ones stay at 1.5–5.7.
  - **(l) Lattice scaling, analog half:** rows of 1, 4, 16, 64, 128 pins (reflective), 12 replicas each with batch series (`analog_lattice.py`, `gates/lattice_analyze.py`): the dominance ratio of the first spatial mode, the true per-pin variance against the naive batch variance, and the per-pin FOM at constant work per pin. The RMC half needs production ported to multi-pin geometry (the fast single-pin tracer, the ring proxies, the cone table and the field pipeline assume one pin) and the coarse rebalance; it is the next round.
- **Depletion responses, rerun with the fix (27 Dec, `hpc_out17/report_round19.txt`) [M].** 36 replicas at 10 MWd/kgHM against 48 analog replicas, both carrying all twelve response tallies (RMC 18.0 s per generation, analog 3.28 s per batch). Every mean agrees with analog within about 2 sd except U-238 fission (+3.45 sd, one of twelve correlated responses). FOM against analog with the geometric control lanes, median region by share rank / whole fuel:

| response | median region | whole fuel |
|---|---|---|
| U-235 fission, absorption | 2.50, 2.35 | 1.03, 0.87 |
| Pu-239 fission, absorption | 1.52, 1.45 | 0.29, 0.43 |
| Pu-241 fission, absorption | 2.02, 2.00 | 0.46, 0.48 |
| Xe-135, Sm-149 absorption | 3.90, 5.68 | 0.97, 1.12 |
| U-238 fission, absorption | 0.22, 0.43 | 0.19, 0.35 |
| Pu-240 absorption | 0.32 | 0.42 |
| flux | 0.38 | 0.30 |
| U-238 capture (the QOI, its own lanes) | 2.26 (2.40 by share) | 1.02 |

  - [I] The responses split by where their rate lives in energy. Thermal responses gain per region (1.5–5.7); the resonance and fast responses (U-238, Pu-240, the flux) sit at 0.2–0.4. Their low part is the eight-group flux times collapsed cross sections, while the U-238 capture QOI's low part comes from its own RESOLVE lanes: a resonance response needs a resonance-resolved low part, or its difference term carries the resonance structure.
  - Whole-fuel ratios are below 1 for most responses (no whole-fuel control here).
  - For U-238 capture alone the analog's response tallies inflate the ratio about 1.4×: about 0.72 / 1.6 for a capture-only comparison.
- **Round 19 part (b) and CC1 (26 Dec, `hpc_out17/report_round19.txt`, `hpc_out_cc1/cc/report_cc1.txt`) [M].**
  - **U-238 capture at 10 MWd/kgHM (c19r, 36 replicas, geometry-file control, no whole-fuel control):** whole fuel 0.67, median region 2.19 (2.45 by share rank). The analog runs carried the twelve response tallies (3.28 s per batch against 2.33 s without), so for capture alone these ratios are about 1.4× too high: about 0.48 / 1.55, against round 17's 0.79 / 1.75 at the same node.
  - **The responses' difference term was wrong, not noisy:** means against analog −5 to −900 sd. With `--qoi-capture` the tally records score the capture QOI's cross section (pq = Σ_c/k), but `responses.py` converted them to each response with σ_x/νΣ_f. U-238 absorption's difference term was −638 against a low part of 20. Fixed in the C API (`response_eval` returns the records' score cross section); the response FOMs of this round are void and c19r must be rerun.
  - **CC1, the shell field's ceiling on production's own residual (1200 states):** injected weight 0.56 of production's with radial shells, 0.45 with the field's regions, against the prediction 0.2–0.45 (refuted above 0.6). By class: shells win in the fuel (epithermal fuel 0.50 against 1.03 for regions), regions win in the moderator (epithermal moderator 0.21 against 0.61). Taking the better representation per class gives about 0.34. The stored flux as the evaluator's control leaves 0.07 (shells) or 0.03 (regions) of the per-direction variance, against the predicted 0.3–0.6: the evaluator is much closer to residual scale with it than the lab expected. [I] The field should be shells in the fuel and sectors or regions in the moderator.
- **After round 19: a base field built for the residual (26 Dec, `theory_lab/lab2d`, `gates/basis_measure.py`, `gates/cc_shell_gate.py`, `reports/RMC_Collision_Consistent_Field_Report.tex`) [M offline, M lab, D, P].** (1) **Production's residual in production's measure** (round 9's 4800 clean snapshots weighted by the add-back dump's |w| and by production's energy distribution within each class; the design's log-uniform energies over-weight the thermal 1e-5 eV tail): evaluator noise 0.27 of the injected weight (moderator 4 eV–5.5 keV 0.39) at 256 lines and 2048 directions; a correction per region and design energy with nine cylindrically symmetric harmonics (even in Ω·e_t and Ω·e_z, "CYL4") leaves 0.43, one shared per radial shell 0.51, an isotropic one per design energy 0.72; sharing a coefficient between design energies 0.6 lethargy apart makes the residual larger than doing nothing (1.29; 3.2 in the fuel's resonance range); CYL4 beats P2 in the moderator (resonance range 0.54 against 0.65; degrees 3–4 needed). (2) **Correction to G1** (19 Dec): `region_gradient.py` regressed on the state's position, but `pod_defect_g30.py` draws a snapshot's two design positions uniformly in the region independently of it, so "at chance" was guaranteed. With the design positions, a separate value per position removes 0.68 of the thermal moderator's residual (0.58 to 0.19, production measure) and < 0.05 in the other classes: the linear-source conclusion stands except in the thermal moderator (0.09 of |w|, 0.30 of capture's importance-weighted second moment). (3) **Collision-consistent field** [D]: store a flux ψ_s per shell × fine bin × CYL harmonic and define the emission as its exact CE collision, q̃_s = Kψ_s, with ψ_s = Π_U ψ̃ (the shell average of the field's own line flux, one sweep down in energy); then r = K(I − Π_U)ψ̃, the emission's resonance and energy-angle structure is generated exactly, and the table is a control with an exact mean (eq. 5 of the report; nested with production's lattice control, eq. 6). (4) **2D g30 pincell laboratory** [M, lab] (rmc_lab v2 physics, 1223 bins, production's evaluator, paired noise-free estimates): injected weight 0.20 (U-238 capture importance-weighted 0.17) of a production-like field (MG8 per shell with material lifts; + current per shell 0.99); degree ≥ 2 adds nothing; the sweep's direction quadrature decides (about 150 directions per point; positions and finer shells do not matter); a field grid 4× coarser than the physics costs 1.4× with a narrow-resonance in-bin flux and 1.6× with the material lift, and a flat in-bin flux makes the sweep diverge (K ψ_s scatters more than collides at resonance peaks). Other lattices: graphite pitch 2.0 / 4.5 cm 0.19 / 0.26, 2% Pu-240 0.18; a sodium fast pin (residual already 7× smaller per unit emission) only 0.75, the remainder in the fuel's fast and intermediate ranges, so the gain belongs to resonance self-shielding and moderator kinematics. (5) **The evaluator then decides** [M, lab]: at 16 kernel samples plain 0.74, table control 0.43, line-level model (production's lattice-control form) with its mean over 256 directions controlled by the table 0.18 of the production-like field's plain injected weight; against the production-like field with the same line model ρ_W = 0.31, ρ_Ŵ = 0.27. Round-14 model: regional FOM ≈ 10.8 (noise-free 14.8; 26 at W = 0, the ray terms' cap; twenty needs ρ ≈ 0.1 or ρ ≈ 0.2 with the ray terms halved). (6) **Queued: CC1** (`campaign/hpc/cc_shell.sh`, `gates/cc_shell_gate.py`): K(ψ̃ − Π_U ψ̃) with production's geometry and CE data at the add-back's own states, against production's residual; prediction 0.2–0.45 overall, below 0.3 in the fuel's resonance range, shell control variance 0.2–0.5 of plain in the moderator.
- **After CC1: the second moment as a product, and an importance control from the collision-consistent field (27 Dec, `theory_lab/lab2d` (`labmc.c`, `rva_*.py`), `reports/RMC_Product_Structure_Report.tex`) [D, M lab, P].**
  - **Law [D].** Per injected state, $N\,\mathrm{Var}=\int(r^2+\sigma^2)((G_j-u_j)^2+\sigma_h^2)/p-(\delta_j-\langle u_j,r\rangle)^2$ (residual, evaluator noise, importance, a table control $u_j$ subtracted at injection with its mean added back, lineage noise, proposal), plus the bank floor $v_0(W_B,N_B)$, lane and ray terms. Efficiency needs every term to be a product of two small factors; every device of the record sits in one slot (report Table 1), and the only earlier device on the importance slot was the 84-cell injection control.
  - **Control [D].** For the collision-consistent field $r=K(I-\Pi)\tilde\psi$, so $\langle u,r\rangle=\langle K^+u,(I-\Pi)\tilde\psi\rangle$, zero for every table in the field's span when $K^+$ preserves it (exact in the laboratory, approximate in CE and with finite quadrature). In general the mean is the field functional $\langle K^+u_j,\tilde\psi\rangle-\langle u_j,\tilde q\rangle$ (the field's dual-weighted first-order correction), one more lane response. One table per response, no transport cost, no compromise reduced adjoint. Differs from the variational double residual, which took $\langle u,r\rangle$ from the injected particles themselves (cancelling the control) and scored the adjoint residual on the bank.
  - **Laboratory [M lab]** (2D g30 pincell, rmc_lab v2 physics, 8 equal-area rings; analog 20.3 µs/history, relvar 5.2–9.6 per ring). Depth-first correction without cancellation: 0.20–0.30 of analog for F0 and CC2 (the lean redesign is refuted). State-sampling ceilings (perfect lineage, noise-free): per-ring floor 18.9 (F0) → 558 (CC2) analog histories per state, first-flight floors 50–100× higher; practical direction-blind proposals 24.5–36.9 for CC2; the evaluator (16 samples, table control) 4.2. With the adjoint march's isotropic importance as $u_j$, against the true importance (64 histories per state): information per state 4.8 → 69 (16 samples), 1.3 → 21 (4 samples), 39 → 883 noise-free by identities; **direct replicas 4.1 → 32 and 5.9 → 57 (16 samples), 0.9 → 10.4 (4 samples)**; perfect-lineage FOM against analog 0.5–0.9 → 6–11. Degree-2 tables add 10%; 4-bin/34-group averages or a 20% amplitude error lose about a fifth; a 12-number table per ring keeps most of the gain on inner rings but not the rim (26 against 45). Depth-first, the control does nothing (lineage noise). A noise-aware proposal won by identities and lost in replicas (heavy tails).
  - **Exactness [M lab].** The laboratory CC2 field is not exactly consistent: in-span residual moments 0.14–0.21 of $|r|$ in the moderator below 4 eV and above 5.5 keV, from the stored flux's quadrature error ($|\Pi\tilde\psi-\psi_s|/|\psi_s|$ 4–9e-4); $\langle u_j,r\rangle$ is −0.4 to −1.3% of each ring and most of $\delta_j$. The field's own response and the mean move together with quadrature at the 1e-3 level (lab limitation); on a random-point lane the mean costs about 1% of the field response's lane cost (0.73 against 0.008 analog histories per trace).
  - **Production [P].** Round 14's model at c16c: $v_0$ 4.1e-5 + rays 2.1e-5 + add-back 6.9e-5. The control reaches the add-back and ray terms, not $v_0$: control on today's field ≈ ×2.5 FOM (median region ≈ 6; mean from lanes or cross-fitted replicas); with the collision-consistent field 15–50 depending on whether $v_0$ scales with $W$ or $W\hat W$. Open caveats: production's 60 small regions (the 84-cell control failed per region) and routing ($G\neq g$, MT). Gates: **P1** region-resolved ratio-form control logged at injection, cross-fitted mean, predicted per-region ratio 0.35–0.6 (above 0.85: resolution or routing); **P2** $v_0$ on the collision-consistent field against c16c.
  - **Corrections.** "Production is field-limited" (lab ceiling 14–19 against production's 23.5) is withdrawn: the lab ceiling has no lineage pooling and the lab's analog is far more efficient on its large rings; only ratios between fields transfer. The CC report's projection (≈10.8) kept the ray terms fixed; they are injection sampling. The CC report's lab injected weights include the march's in-span quadrature error.
  - **Core at 1e-3–3e-3.** On a single pincell the fixed costs (field 1.0 h, geometry file 2.7 h) decide at this precision whatever the FOM; in a core the per-region ratio carries over and the fixed costs scale with pin types; the bank's slow mode (≈8000 one-collision generations at DR 0.99) needs the planned coarse rebalance.

## 1. Quick answers (13 December 2026)

**Q1. Has a fission iteration been tried, and did it make no difference?**
It was tried three times in November, and once more in partial form (the analog completion region). It never came out at "no difference": every time it was worse. In November the cause was the normalization loop's gain and the loss of cancellation. The completion region failed because of fission flows that could not be paired. None of these tests measured capture, and none used the present estimator. The combination that matters now has never been run: fission or multi-collision steps together with an open-loop, deflated normalization. See C30–C34 and C37.

**Q2. Has the fixed-source (Phase E) formulation been tried?**
No. Phase E1 (the shape-only deflated formulation) was planned in SR §11 and recommended by NL and RB, but it was never built. The nearest runs were:

- damping 0, which is open-loop in the amplitude but undeflated, so the noise moved into another term (C36);
- bank feedback (`bankfb`) at partial share, which was unstable or neutral (C37);
- the k-free coefficient form, run on 1D slab proxies only (C34).

**Q3. Has a fixed k been tried?**
Yes. `--k-update fixed` at the analog value was run as 1 replica and then as 6 replicas. The variance ratio to the baseline was 1.08, which is no change (C35). The amplitude feedback stayed on in those runs. A fixed k plus damping 0 is a fixed-source problem at criticality, and it is ill-posed without deflation (C38).

**Q4. What does the variance theory say, in a few sentences?**

- A run's variance splits exactly over its random draws, each weighted by the production importance: the change in the final answer per unit of weight added at a state, including every normalization, cancellation and accumulator (C10–C12).
- Two kinds of term result:
  - a floor, set by the importance-weighted absolute residual $\varepsilon_j=\kappa_j|\delta_j|$, not by the net correction $\delta_j$ (C14–C16);
  - whatever the formulation adds on top through feedback and run-level accumulators (C17–C19).
- For U-238 capture both are large:
  - $\varepsilon_j$ is of the order of the response itself, because reciprocity puts the residual's sign changes exactly where capture's importance is sharp;
  - the production formulation adds roughly another 10× in variance (C18, C20–C27).
- For the pin shape, the floor is small and the formulation adds about 10%.

**Q5. Is a general speedup on reaction rates possible?**

- **Not ruled out, but not guaranteed by a smaller correction.** The argument "the correction is small, so it must be cheap" fails exactly when $\varepsilon_j$ is of the order of the response, and for capture it is (C16).
- **What the measurements allow:**
  - removing the formulation's added variance is predicted to bring graphite 3.0 cm capture from 0.055 to about 0.3–0.5 of analog (C40, a prediction);
  - getting above parity then needs a lower cost per state and a field that carries the resonance structure of capture's importance (C41–C43);
  - regional and trace responses have linear ceilings of 1–6 (C42), and differences already gain 19–44 (C6).

**Q6. Recommendation.**
Stop adding estimator devices to the one-collision, closed-loop iteration. Restructure the formulation so that it is linear and open-loop:

- no estimated quantity ($f_n$, $k_n$, $a_n$) feeds back into what is transported;
- no run-level accumulator enters per-generation scores;
- the fundamental is deflated deterministically.

Every response should then sit at its linear budget, where general improvements (field, proposal, cost) act on all responses at once. Do it in this order:

1. freeze the lane flux;
2. model the open-loop variant;
3. build it;
4. add censored-chain steps if slowing-down persistence remains dominant.

Each step has a replica gate (Section 8).

---

## 2. The goal and the bar

- **C1 [stated by the user]. Goal.** A general-purpose depletion Monte Carlo solver for reactor design that beats analog in most cases.
  - It covers every pin-wise rate of the depletion set (U-235 and Pu fission, U-238 and Pu-240 capture, Xe-135 and Sm-149), at statepoints and across steps.
  - It must work in LWR lattices, assemblies and cores.
  - It must be exactly unbiased, with no binned netting, and simple and scalable to a full core.
- **C2 [D]. Comparator.** Analog OpenMC power iteration with the same tally costs, FOM $=1/(\sigma^2T)$ per core.
  - Capture-type FOMs must come from replicas.
  - Two corrections to the comparison are owed. Analog's nuclide tallies cost 2.2–3.4× its transport (DC). An analog with uniform-fission-site or weight-window variance reduction is the honest comparator (SR §9.6, Phase D4).
- **C3 [M]. Physics scope today.** No inelastic scattering, no S(α,β), stationary targets for elastic scattering, and a cutoff at the 1e-5 eV data floor (Guide §3). No light-water claim can be made until S(α,β) and inelastic kernels exist for the add-back images and the reweighting densities (SR §10.3).

---

## 3. Where the method stands

### 3.1 The method in one paragraph (production at cf-0106)

A frozen, consistent RESOLVE field $Q^F$ (multigroup per region, with resonance-resolved lifts) is corrected by a signed bank. Each generation is one collision.

- **Residual.** The residual $r=B(aQ^F)-bQ^F$ is sampled by long rays (terms $T_1$, $T_2$ outside the carve-out, plus the pins' difference term $D_j$) and by a traced hybrid add-back at common outgoing states, with an importance-weighted proposal.
- **Bank.** The bank flies one collision per generation and is reweighted exactly on alternate generations (mixture over parent records). Its tallies are expected values, and a systematic comb brings it back to $N_B$.
- **Normalization.** The normalization sets $a_{n+1}=b/f_n$, where $f_n=a\cdot X+P_B$ and $X$, $L$ are fixed field constants. The eigenvalue is a cumulative balance.
- **Responses.** Each response is $\sum_n(L_j+D_j+B_j)/\sum_n f_n$, where $L_j$ is the low part (the field at amplitude $a_n$, with the QOI-lane flux accumulated over the run).

### 3.2 Scoreboard: FOM against analog

Rows are responses and columns are lattices. A dash means not measured.

| response | graphite 1.26 cm | graphite 3.0 cm | water 1.26 cm | fast lattice | source |
|---|---|---|---|---|---|
| intra-pin fission shape (60 regions) | ≈5 | 1.3 (cf-0104 base, 250 rays) to 2.2 (sm production) | 0.43–0.47; ≈×1.2 with line allocation | 4.4–5.4 | Guide; CI; RB; SD |
| eigenvalue | about 0.3–0.6 on every lattice | | | | Guide §1 |
| U-238 capture, whole fuel per production | — | **0.055** (0.021–0.105), 14 replicas | — | — | RB |
| U-238 absorption at burned statepoints | 0.003–0.06 on every lattice of the depletion campaign | | | | DC |
| regional rates at statepoints | — | 0.7–2.4 (the campaign's graphite lattice) | 0.06–0.17 | 1.4–6 | DC |
| depletion-step differences (twin) | — | pin shape 19–44, regional 11–46, Δk 4–14 | (same campaign) | (same campaign) | DC |

- **C4 [M].** The pin shape beats analog in graphite and in the fast lattice. In water it is below analog.
- **C5 [M].** U-238 capture is 1–2.5 orders of magnitude below parity everywhere it has been measured.
- **C6 [M].** Differences between nearby compositions gain 19–44.
  - They do not carry over to end-of-life inventories. In the slab proxy those gained about 1, because the node's absolute error drives a coherent drift of the composition (GF §15).
- **C7 [M].**
  - **Variance and cost against analog at 120 generations.** RMC's variance is 0.08× analog's for the g30 pin shape and 0.055× for the water pin shape, but 1.4× for g30 capture. One RMC generation costs 10–40 analog batches.
  - **Pin shapes win on variance and lose on cost.** Capture loses on both (chat-AC l.10346).

### 3.3 History in one page

| period | patches | what was established |
|---|---|---|
| 1–23 Nov | ≤0045 (stage-2) | Multigroup (MG) field with binned netting: netting is a bias (Δk = +1050 ± 360 pcm over 9 replicas, chat-BT l.5721). The normalization loop exists: scattering mass follows $a_s-b_s$ with slope 42.7. History-based flights were tried and failed (Section 6). Collision mode and history mode give equal variance per CPU when there is no cancellation (C39). |
| to 0059 | 0045–0059 | Band field, long rays, exact two-collision mixture cancellation, expected-value bank tally (×30 on pins, SD), consistent RESOLVE field, exactness of alternate-generation reweighting (0059). |
| to 0070 | 0060–0070 | Traced hybrid add-back (bank weight 8.3 → 3.7); amplitude rule γ = 0 (pin noise 0.578% → 0.397%); tally-only energies; cone and lattice control variate. Martingale control of analog: −70% variance on k at 1.7× cost, with no gain for pins (MC). |
| to 0084 | 0071–0084 | Efficiency identity (one state carries 51–74 analog histories of pin information at 28–36× the cost, ET). Data-floor exactness (worth 2430 pcm). Analog completion region (exact, fails on g30). Importance-weighted add-back (FOM ×2 on graphite, ×6 in water). 1000 rays for $D$. Fixed constants (k FOM ×1.8–10). Defensive proposals. |
| to 0090 | 0085–0090 | Current-carrying field (water); eigenvalue audit; guide. |
| to 0095 | 0091–0095 | Correlated statepoints and the twin (19–44 on differences). RQMC gives no rate change. Line allocation. Depletion campaign (capture 0.003–0.06). |
| 8–13 Dec | cf-0095/0096, sm-0095–0108, cf-0104–0106 | Design and research syntheses. Variational double residual ("mixed"). Response atlas, missing term, normalization loop, replica baseline, fixed k, bank feedback, linear-noise model, variance calculus. Conditioned injection (fails, C29). |

---

## 4. The variance theory, consolidated

### 4.1 A run as a function of its draws

- **C10 [D] (VC §2, App. A; Hoeffding 1948, Sobol 1993).** A run's estimate $\Phi(U)$ is a deterministic function of independent classes of random draws $U_s$: ray geometry, lane energies, add-back states, lines, flights, collisions, comb offsets, and the precompute.
  - It has a unique orthogonal decomposition $\Phi=\sum_A\Phi_A$, with $\mathrm{Var}\,\Phi=\sum_{A\neq\emptyset}\sigma_A^2$.
  - The shares of a class satisfy $S_s\le V^m_s\le T_s$: first order, martingale (charged to the last class drawn) and total.
  - The martingale shares add up exactly.
- **C11 [D] (VC Props 3–6).** The deterministic parts of a generation are either conditioning maps or routing maps.
  - **Conditioning maps** replace a quantity by its conditional expectation over part of the draws: the expected-value tally, mixture reweighting, stratified control means. They remove exactly the class's total share $T_s$ and can only lower the variance. They pay off iff $T_s/\mathrm{Var}\,\Phi>\Delta t/(t+\Delta t)$.
  - **Routing maps** decide how strongly each draw reaches the tally without integrating anything: the normalization by $f_n$, the amplitude update $a_{n+1}=b/f_n$, the balance eigenvalue, damping, alternation. They can move variance up or down, with no general bound.
  - Allocation optimum: every class's share of the variance equals its share of the time.
  - Freezing moves a class's total share into a common error of size about $T_s/n$.
- **C12 [D] (VC §3.2). Production importance.**
$$G_n(z)=\lim_{\epsilon\to0}\frac{E[\Phi\mid\text{draws so far},+\epsilon\delta_z]-E[\Phi\mid\text{draws so far}]}{\epsilon}.$$
  The bank's martingale share per generation is $\sum_b w_b^2$ times the chain rule of the one-step conditional variances $\Gamma_{P_i}$ (carré du champ) applied to $G_{n+1}$.

### 4.2 Why every earlier budget failed

- **C13 [M] (VC §1.2; AT; MT; NL; RB; VT).** Six predictions of the g30 capture variance missed the 16-replica value of $1.06\times10^{-4}$:
  - independent states: 21.7;
  - martingale budget with the analog importance: 1.11;
  - batch means: 2.2–5.7;
  - linear-noise model: 7.9, and 9.65 once completed (all ×1e-5).

  Each repair added one routing mechanism the model lacked: cancellation, normalization feedback, the neutral net-weight mode, the run-level accumulator.

  The analog importance $g$ of the bank does not predict what the production later scores from it: the correlation is −0.04, and correcting block means with it raised their variance 27× for capture and 15× for the pin shape (MT). So $G\neq g$ in the production iteration.

### 4.3 The floor: what an unbiased sampler of the residual must pay

**C14 [D]. Floor proposition.** Let $\delta R_j=\int r(z)\,G_j(z)\,dz$. Draw $N$ states from $q$, give each the weight $r/q$, and evaluate the importance $G_j$ exactly. Then
$$N\,\mathrm{Var}\ \ge\ \Big(\int|rG_j|\Big)^2-\Big(\int rG_j\Big)^2=(\kappa_j^2-1)\,\delta R_j^2,\qquad \kappa_j=\frac{\int|rG_j|}{|\int rG_j|}.$$
Equality holds iff $q\propto|rG_j|$.

*Proof.* $\int r^2G^2/q\ge(\int|rG|)^2$ by Cauchy–Schwarz, with $\int q=1$. ∎

This bound applies only to estimators that sample states. Integrating positions deterministically, or coupling to a second Monte Carlo process, gets around it (VC §5.3).

**C15 [M]. Slab-proxy ledger** (SR Table 5, with the full ratio importance; $\varepsilon_j=\kappa_j|\delta_j|$ is the importance-weighted absolute residual relative to the response). Responses are rows, lattices are columns.

| quantity | graphite pin shape | graphite U-238 capture | water pin shape | water U-238 capture |
|---|---|---|---|---|
| net correction $\delta_j$ | −6.1e-3 | −7.7e-2 | −4.2e-3 | 9.4e-3 |
| $\kappa_j$ per state | 3.17 | 15.0 | 3.45 | 52.5 |
| $\kappa$ at destination | 2.00 | 9.78 | 2.82 | 35.2 |
| $\varepsilon_j$ | 0.019 | 1.16 | 0.015 | 0.49 |
| analog relative variance per history $v_{A,j}$ | 0.28 | 2.48 | 0.27 | 3.45 |

The proxy holds 12 resonance sign changes, where continuous energy holds thousands, so the true $\kappa_j$ for capture is larger (SR p. 59).

- **C16 [D+M]. "A small correction must be cheap" is false when $\varepsilon_j\sim1$.**
  - The floor variance per state is $\varepsilon_j^2-\delta_j^2$ in relative units.
  - For capture $\varepsilon_j$ is of the order of the response (1.16 in graphite, 0.49 in water), against 0.015–0.019 for the pin shape. The net correction is small but the quantity that must be sampled is not.
  - The mechanism is reciprocity [I] (VC §5.3). The residual at a resonance energy near the fuel rim is large because the unshielded CE flux arrives along an incoming chord with weight $e^{-\tau}$. Capture's first-flight importance is $\int\Sigma_ce^{-\tau}$ along the outgoing chord. Both are functions of the same optical depths, so $|r|$ and $|G|$ peak together and their product changes sign between the shielded and unshielded sides of a resonance.
  - At destination, $\kappa_j$ for capture is 5× (graphite) to 12× (water) that of the pin shape, which costs a factor of 32–180 in variance at equal relative correction.

### 4.4 The linear budget, and the price of routing

**C17 [D]. Linear-budget proposition.** Suppose the iteration satisfies four conditions:

1. it is a linear random map of a signed point population $M_{n+1}=\Phi_n(M_n)+R_n$, with independent injection draws $R_n$;
2. every deterministic step inside $\Phi_n$ is conditionally mean-preserving and linear in the weights, $E[\Phi_n(M)\mid M]=\mathcal BM$ (EV tallies, mixture reweighting, the systematic comb);
3. scores are linear in the population;
4. no quantity estimated from the draws ($f_n$, $k_n$, $a_n$, running accumulators) enters $\Phi_n$ or $R_n$, and the fundamental is removed by a deterministic linear deflation $\Pi$.

Then $E[\sum_{m\ge n}Y_m\mid\mathcal F_n]=\langle u,M_n\rangle+\text{const}$ with $u=\sum_k((I-\Pi)\mathcal B)^{\dagger k}h$. In words, the production importance equals the deflated analog all-generation importance, $G=u=g$.

*Proof sketch.* Iterate the tower property with the linear conditional mean. The Doob increments are $\langle u,M_{n+1}-E[M_{n+1}\mid\mathcal F_n]\rangle$. ∎

So, for such a formulation, the atlas's martingale budget (injection sampling, the bank's one-flight conditional variance, the comb, $D$, all booked with the deflated analog importance) is its variance. That holds up to the atlas's own approximations and the deflation sink's sampling noise.

**C18 [M+I]. Routing price.** The atlas measured that linear budget on the g30 production draws (AT Table 1, per generation, ×1e-5). Responses are rows.

| response | linear budget (atlas) | production (measured) | price of routing and accumulators |
|---|---|---|---|
| pin shape | 4.15 (FOM 2.46) | 4.58 (FOM 2.23; run sm3's budget and batch means) | ≈1.1 |
| U-238 capture | 1.11 (FOM 0.51) | 10.6 (16 replicas; FOM 0.055 from 14 replicas) | ≈9.5 |

[I] The production formulation costs about 10× in variance on capture and about 10% on the pin shape. The pin-shape match was not by itself a confirmation that $G=g$ (MT). The interpretation rests on C17 and is tested by building the open-loop formulation (Section 8, S3).

The capture linear budget breaks down as injection 0.26, bank flights 0.17, comb 0.41 and D 0.28, all small and comparable.

- **C19 [M] (VT; VC Table 3). Lane offset.** The capture estimator contains a run-level accumulator. $L_n=S\cdot(a_{s,n}\bar\Phi_s+a_{f,n}\bar\Phi_f)$ uses the QOI-lane flux accumulated over all 150 generations, so its statistical error is one offset per run that no within-run statistic can see.
  - Over 16 replicas its run-mean sd is 1.86×10⁻⁴ of the response, against 3.22 for the total, which is about a third of the variance.
  - It covaries +0.62 with the bank part, because the same rays inject the far-field residual.

---

## 5. The capture problem, mechanistically

### 5.1 The measured split (graphite 3.0 cm, run-F1 configuration)

- **C20 [M].** The per-generation relative variance is 1.06×10⁻⁴ over 16 replicas (5.8–25), and 1.0×10⁻⁴ over 14 (5.3–26) (VT, RB). The run-mean sd is 3.22×10⁻⁴ of the response.
- **C21 [M] (RB).** Single-run batch means see 0.2–0.5 of that variance. Every replica follows a common slow profile of ±0.2% of the response over 120 active generations, together with a start-up transient:
  - balance k from −5.5 to +3.7 ×10⁻⁴;
  - bank net signed weight −0.60 → −0.76 → −0.62.
- **C22 [M] (RB).** Across replicas the run mean correlates 0.67 with the mean net weight, and within runs the block means correlate 0.69 with it. Removing that dependence would cut the variance by about 40%.
- **C23 [M] (NL; RB; chat-AC l.10422).** The bank's own flight noise is small:
  - booked analog flights 3.3×10⁻⁵, reweighting 3.7×10⁻⁶, comb 7×10⁻⁶ (with the analog importance, so suggestive only);
  - `--ev-rb 4` changed the batch-means variance by 1.2 ± 0.3;
  - D's run-mean sd is 0.62 against the lane's 1.86.

### 5.2 The mechanism, step by step

1. **C24 [M] (NL; chat-AC l.10615).** The production estimate $f_n$ has a relative sd of 0.16–0.20% per generation, with a lag-1 correlation of −0.44. All of it comes from the bank's collision-estimated production $P_B$.
2. **C25 [M] (NL).**
   - **Production noise becomes injected source.** The residual is formed at $a_n=b/f_{n-1}$ against $b$, so each generation injects $(a_n-b)\,BQ^F$. That is about 78–87 units of emission per unit amplitude, or ±0.13 of net weight per generation against a bank net weight of −0.7 (chat-AC l.10616).
   - **The injection importance tracks the amplitude.** The importance of that injection is −26 per unit amplitude for capture and +4 for U-235 fission. Its correlation with the amplitude is −1.00.
   - **The bank undoes it slowly.** The following generations cancel it through lag covariances of −5.7×10⁻³. The low part responds at once ($L_n\propto a_n$), while the bank's compensation is scored over the injected content's slowing-down lifetime.
3. **C26 [D+M]. The slow mode is the slowing-down Neumann series exposed as an outer iteration.**
   - Carbon's mean lethargy gain is $\xi=0.158$, so content goes from 100 keV to 100 eV in $\ln(1000)/\xi\approx44$ collisions. With one collision per generation that is a mode with $\lambda\approx1-1/44\approx0.977$ [D].
   - Measured [M] (VT; chat-AC l.10415):
     - the regressed per-mode transfers are 0.98–0.99, against 0.81–0.94 from the cell-averaged transfer;
     - 59% of the bank's fluctuation is one mode, the net weight of scattering-tag neutrons at 100 eV–10 keV in the graphite, and the next three modes carry another 32%;
     - the net weight's lag-1 correlation is 0.55–0.82.
4. **C27 [I]. Capture sees the mode and the pin shape does not.**
   - Capture's ratio-form importance (future capture minus $R$ × future production) is of order $R$ for epithermal neutrons, which are partway through resonance escape. Production arrives tens of generations later, so numerator and denominator lose their lineage correlation, and the loop closes through $f$.
   - The intra-pin shape sums to zero. Epithermal moderator content reaches the pin as thermal current, whose intra-pin distribution is set by the pin's own shielding.
   - Supporting evidence [M] (AT §4): capture's injection term comes 70% from 4–100 eV moderator states, while the pin shape's comes 88% from thermal states just outside the fuel.
5. **C28 [M]. The routing maps only move the variance.**
   - Fixed k: ratio 1.08 (C35).
   - Damping 0: the variance moves into $L-Rf$ (C36).
   - `bankfb`: neutral or unstable (C37).
   - These outcomes agree with C11.

### 5.3 Scrutiny of the summary as it was stated on 13 Dec

- **"Slowing-down modes that take a long time to converge."** This is mostly persistence: it inflates the variance (τ) and hides it from batch means. A start-up transient common to all replicas (C21) adds a convergence effect, and the means still agree with analog (−0.15σ pooled, RB).
- **"Fission rates largely do not."**
  - The intra-pin shape does not.
  - Fission spectral indices do see the mode, about 6× more weakly per unit amplitude: +4 against −26 (NL).
  - What escapes is a sum-to-zero response, not fission as such.
- **"Analog avoids it by iterating fission generations."** True in two respects. Analog integrates the slowing-down chain within one step, and it normalizes by counting, rescaling a positive population with no injection. Capture and production of one lineage fall in the same batch.
- **"The only fundamental difference."** It is not the only one, and two more must be added:
  - **the lane accumulator** (a third of the capture variance), which is unrelated to the iteration order;
  - **the floor $\varepsilon_j$** (C16), which is a property of the field's pointwise error against the response's importance.

---

## 6. What has been tried: verification table

| # | experiment | when, patch | configuration | response | outcome | what it did not test |
|---|---|---|---|---|---|---|
| C30 | history-based flights (fission-generation bank) | 15 Nov, stage-2 0032 (chat-BT l.5721–5760) | MG field with binned netting | k | Fixed b: diverges in 2–3 generations (feedback gain ≈40). b = a: stable only at N = 64 000, τ ≈ 3 fission generations, k FOM 9× worse than collision mode | capture, the present estimator, open-loop normalization |
| C31 | history mode, rerun | 16 Nov (chat-BT l.6195) | improved estimators | k | Stable at N = 2000, $W_{abs}\approx1.1$. $k_n$ rings ±15% with a period of about 6 generations, and the replica spread is 2× collision mode's. Damping $f^{0.3}$ cuts the spread 0.10 → 0.033, but the ringing remains | the same |
| C32 | Round 14f | 19 Nov (chat-BT l.11695–11880) | netted and raw injection, balance | k | Stabilized history mode: 580–620 pcm per generation at 5.5 s, efficiency 0.3–0.9 of analog against collision mode's 11. Raw injection: 2700–4300 pcm per generation. Cause: $(a-b)Q^F$ flown to absorption responds as about $87(a-b)$, a loop gain of about −50 | the same |
| C33 | analog completion region (history mode below $E_c$) | cf-0078–0080 (FC, CC, BP) | consistent field, exact | pin shape, k | Exact. Water at $E_c$ = 0.625 eV: pin noise −15%. g30: bank weight 3.8 → 34 (opposite fission flows, FC); FOM 0.03 against 0.16 at reduced settings, even with birth pairing (BP) | quiet-region censoring (it censored the *thermal* region, where cancellation pays) |
| C34 | k-free deflated coefficient form | 5–7 Dec (GF) | 1D slab proxies, 30-group analog against 4-group S16 | k, pin share, Δk | At a statepoint 0.51 (k) and 0.66 (pin share) of analog. Across steps 2000× (one pin) and 1270× (six pins) less variance on Δk. The core-scale linear node failed at dominance ratio 0.98–0.99 (SR §8.4) | production code, collision generations, capture |
| C35 | fixed eigenvalue `--k-update fixed` (k = 1.12648) | 12–13 Dec, sm-0104/0106 (RB, VT) | run F1, amplitude feedback on | capture | 1 replica: batch means 1.3×10⁻⁴, net weight still wanders −0.39 to −0.91. 6 replicas: 9.8×10⁻⁵ against 1.06×10⁻⁴ (ratio 1.08). The completed model predicts 1.02 | open-loop amplitude |
| C36 | damping 0 (no amplitude normalization) | 11 Dec, sm-0103 (NL) | run F1, k from the balance, no deflation | capture | Injection fluctuation 2×10⁻³ → 3×10⁻⁷. Batch means 2.6 ± 0.9 against 2.2 ± 0.7 ×10⁻⁵ (single runs). The noise moves into $L-Rf$, whose τ goes from 0.4 to 5.9 (an unanchored fundamental) | deflation, replicas |
| C37 | bank-feedback amplitudes `bankfb` | 12 Dec, sm-0105 (chat-AC l.9547–9620) | G = 1 on both tags; G = 0.3 on the scattering tag | capture | G = 1 unstable (bank weight 4 → 15 by generation 32). G = 0.3: net weight −0.47, batch means 5.1 against 5.7 ×10⁻⁵ (single run) | an adjoint-weighted deflation, replicas |
| — | amplitude rules: matched (random walk, τ 4–14) to blend γ = 0 | cf-0063 (SD) | g126 | pins | Pin noise 0.578% → 0.397% | capture |
| C29 | conditioned bank tally, expected-value first flight, direction and energy clusters | sm-0104, cf-0104 (RB, CI) | run F1; production | capture; pin shape | No FOM gain. Clusters lose 4–76% | — |
| — | Phase E1 shape-only deflated formulation | never built | — | — | — | everything |
| — | m-collision or censored generations | proposed 13 Dec (chat-AC l.10462–10637), never built | — | — | — | everything |
| C38 | fixed k + damping 0 (pure fixed source at criticality) | not run | — | — | [D] At the exact k, $B(k)$ has spectral radius 1, so the undeflated fixed-source iteration has an undamped neutral mode. It is ill-posed without deflation, which is what Phase E adds | — |

- **C39 [D]. Depth-first versus breadth-first is the same random variable for the flights alone.** For a linear branching process without population control, $\sum_k\mathrm{score}(B^kr)$ computed generation by generation or history by history is the same function of the same per-particle random numbers, so its law is identical. Variance per CPU is therefore equal; the November accounting (chat-BT l.11846) gives Λ² against Λ against Λ.
- **What breaks the equivalence.** Every operation that acts per generation on the whole population: the comb, cancellation (which pairs same-generation records), normalization and amplitude feedback, and the injected residual, which must match the step's operator.
- **Verdict on "fission iteration is just a reordering of work":** exact for the flights, false for everything that made the earlier attempts fail. The variant that removes the failure mode, open-loop deflated normalization, has not been tested.

---

## 7. Is a general speedup possible?

- **C40 [P]. Capture on graphite 3.0 cm.** An open-loop, deflated formulation with a frozen lane flux should bring g30 capture to about its linear budget.
  - The atlas puts that budget at FOM 0.51 (C18); allowing for sink noise and the atlas's approximations, 0.3–0.5.
  - This would be about ×5–9 over the present 0.055.
  - Refuted if 8 replicas of the built formulation give less than 0.2.
- **C41 [I]. Getting above parity on capture then needs at least one of three things:**
  - a lower cost per state (Phase D1 targets 3×);
  - a lower $\varepsilon_j$, through a field that carries the resonance structure of capture's importance where the dual-weighted indicator $\zeta=\int|r||g|$ is large (70% of capture's injection term sits in 4–100 eV moderator states, AT §4);
  - a comparison in which analog is weak (local per-pin rates in a large system).
- **C42 [M of a model] (AT Table 2). Linear FOM ceilings for the depletion set, bank side without D.** Fresh fuel, trace nuclides at 1e-10 atom fraction, analog variances with about 50% error. Responses are rows.

| response | linear ceiling |
|---|---|
| U-235 fission, total | 0.38 |
| U-238 capture, rim | 1.0 |
| Pu-239 fission, rim | 5.7 |
| Pu-241 fission, rim | 4.2 |
| Xe-135 capture, total | 2.3 |
| Sm-149 capture, total | 4.3 |

  - Integral responses that analog already measures well sit below parity, while regional and trace responses sit at 1–6.
  - Under C17–C18 these ceilings are no longer "4–5× too high" (AT's own caveat). They are what an open-loop formulation should reach.
- **C43 [I]. Honest answer.**
  - **Pincell.** No general speedup across all depletion rates is in sight even with a perfect formulation, because the integral rates (U-235 fission, U-238 capture, whole fuel) sit at 0.4–0.5 of analog at present cost and $\varepsilon$.
  - **Regional, trace and differential responses.** A speedup is supported.
  - **Assembly or core.**
    - The design quantities are per-pin rates, and analog's large-system weakness appears: inter-cycle correlation at dominance ratios near 1.
    - Whether RMC gains there is the open experiment (Phase F1). It carries a risk, because the GF core node failed at a dominance ratio of 0.98–0.99.
  - **The a priori intuition.** Nothing measured rules it out, but the floor C16 shows it is not guaranteed by a smaller net correction.

---

## 8. Recommendation and program

**Principle.** Stop adding estimator devices to the one-collision, closed-loop iteration. Restructure it so that C17's four conditions hold: no feedback of estimated quantities into transport, no run-level accumulator inside per-generation scores, and deterministic deflation. Then every response sits at its linear budget, the atlas becomes predictive by construction, and the remaining spread between responses ($\varepsilon_j$ and cost) is attacked by general levers that act on all of them.

| step | what | prediction | cost | gate |
|---|---|---|---|---|
| S1 | Freeze the QOI-lane flux per field, built once like `const_fixed`, with n× one run's lane rays | capture replica variance ×0.33–0.60, FOM ×1.7–3.0 (VC Table 4); common error 1.86×10⁻⁴/√n. Also water pins, whose run-level noise is 3–4× the per-generation estimate (Guide §9.18) | 1–2 days + 8 replicas | replicas within the predicted range |
| S2 | Model first: add an open-loop deflated variant to the sm linear-noise model (`lnm.simulate`). Use damping 0, a fixed k or fission tags, and a rank-one sink weighted by the low-order adjoint, with the sink's sampling noise included | capture and pin-shape variance of the open-loop form; whether the sink's noise is below the present amplitude injection (±0.13 net weight per generation) | hours | the model reproduces C35/C36 before predicting |
| S3 | Build the open-loop, k-free, deflated formulation in production: the GF coefficient form on the collision bank (chat-AC l.3719: each particle counts its fissions since injection, and the rank-one sink acts on the fission-source tallies). The low part uses fixed amplitudes and the frozen lane flux. Exactness: an analog k, pin χ²/dof ≈ 1.4–1.5, binned gates | C40: g30 capture 0.3–0.5 of analog, pin shape unchanged | 1–2 weeks | **g30 capture replica FOM ≥ 0.3, pin shape not degraded** |
| S4 | If design-B impulse responses (VC §7.2) still show the slowing-down mode dominant: censored-chain generations (Section 9.2), tested first as m = 4 and 16 collisions per generation in the epithermal moderator | slow-mode eigenvalues $\lambda\to\lambda^m$; capture variance down by its persistent share | 1 week | replicas |
| S5 | Pick-freeze infrastructure: streams keyed by (seed, class, generation, item). Design A for run-level total shares, design B for impulse responses | the measured split of Table 1 classes; sandwich check $S\le V^m\le T$ | 2 days + about 48 core-hours | martingale shares sum to the replica variance |
| S6 | General levers for every response: a multi-response importance proposal (Section 9.5), field structure where the depletion set's ζ is large (U-238 resonance lanes; fine lethargy in the moderator), cost per state (Phase D1) | raises every linear ceiling | weeks | the atlas re-run on the open-loop form |
| S7 | Water: run the atlas on water. The cf workspace's water production uses the original library and its pin shapes agree with analog (χ²/dof 1.67 in cf-0104's base run), unlike the sm workspace's rebuilt library (k = 0.927, MT §4). Then S(α,β) and inelastic kernels (Phase D2) | water linear budgets | — | — |
| S8 | Assembly (3×3–5×5, vacuum boundaries, per-pin depletion rates; Phase F1) | where the case for design quantities is decided | about 2 months | — |

**S1 result (13 Dec, cf-0109, `reports/RMC_Frozen_Lane_Flux_Report.tex`).** Eight paired g30 capture replicas (F1 configuration, merged build): the frozen lane flux gives replica variance $0.16$ $[0.05, 0.41]$ of the accumulated one, FOM $0.41$ $[0.10, 0.94]$ against $0.065$ $[0.016, 0.15]$. The accumulated lane flux is about 85% of the run variance here, not a third. Exactness: own/frozen lane ratio $0.99969\pm0.00027$; frozen mean $+1.3\sigma$ from analog with the file's common error $1.2\times10^{-4}$. Cost: lane sweep 14.4 s per 250 rays (half a generation), lane rays alone FOM 0.10 of analog; one run with its own file 0.045; optimal in-run reallocation 0.065. The gain exists only when the lane flux is free (reused file). **Revised next step:** an unbiased, faster-converging lane-flux estimator (randomized QMC or shifted cyclic track lattice for the lane-only sweep); a ×30 lane variance cut at equal cost gives capture FOM ≈ 0.35. Open: the non-lane part here ($9.6\times10^{-6}$/gen, upper bound $4.0\times10^{-5}$) is below what the sm baseline implies (≈ $6.6\times10^{-5}$); configuration difference between workspaces unresolved.

**Correction and lane designs (14 Dec, cf-0110, `reports/RMC_Lane_Design_Report.tex`).** The cf-0109 replicas were a quiet draw. Over 14 iid replicas the capture variance per generation is $9.5\times10^{-5}$ (FOM 0.041 at 24.9 s), of which the lane term is about a third ($3.0\times10^{-5}$, in-run delta method from logged lane ingredients) and the non-lane part about 60% ($5.5\times10^{-5}$, heavy-tailed: single replicas at $-3\times10^{-3}$). A free lane flux therefore lifts capture only to ≈0.07, not 0.41. Designed long rays (`--lr-lhs 12`, Fibonacci directions + Halton starts, exact) cut lane-only block variance to 0.11 at equal cost (constant factor, no rate gain) and the in-run lane error from $5.0$ to $1.8\times10^{-4}$; six designed replicas give FOM 0.045, not distinguishable from iid. **Priority reverts to the bank slow mode / normalization loop (collision macrosteps), as in the predictive-theory package.** Replica budgets for capture need >8 replicas and tail-robust statistics.

**If capture stays below 0.3 after S1–S4: change the formulation, not the claims** (15 Dec, replaces the stopping rule of SR §11.2). The fidelity gap between the field and CE transport means the correction should be cheap; a correction that stays spiky says the correction is organized badly. Candidates, in order of expected generality:

1. **Multilevel coupling instead of residual sampling (Giles MLMC; the twin mechanism).** Write the response as $R=R_{\text{lo}}+E[R_{\text{hi}}-R_{\text{lo}}]$ and estimate the difference from pairs of histories, CE and a cheaper low-fidelity process (MG, or CE with smoothed resonances), driven by the same random numbers. The difference's variance is set by how far coupled paths diverge, not by the sign structure of the residual against the response importance, so the floor $\kappa_j$ of C14–C16 does not apply. Exact by telescoping; the twin already gives 19–44 on composition differences with this mechanism.
2. **Open-loop, k-free, deflated iteration** (§9.1): no estimated quantity feeds transport, so $G=g$ and every response sits at its linear budget (C17).
3. **Censored-chain generations** (§9.2): quiet moderator continued analog, iteration only where cancellation pays.
4. **Multi-response residual proposals** (§9.5) to lower $\varepsilon_j$ across the depletion set.

---

## 9. Paradigm shifts (catalog)

Each entry gives the idea, why the theory supports it, the exactness argument, the expected effect and risk, and its status.

### 9.1 Open-loop, k-free, deflated correction iteration (fixed source done right)

- **Idea.** Transport never sees $k$, $f_n$ or $a_n$. Each particle carries a fission-count tag $m$. The fundamental is removed by a rank-one sink each generation. $k$ and every response come from scalar series of tallies afterwards (GF §6).
- **Why.** It satisfies C17, so $G=g$ and the formulation's routing price disappears (C18). It also makes correlated depletion steps linear in the operator, which is where GF's Δk gains of 1270–2000 came from.
- **Exactness.** It is exact for any deterministic projector, because the scalar series recovers $k$ (GF: "exact for any $\psi_0$"). The projector's quality affects only convergence.
- **Risks.**
  - **Sink noise.** The sink's coefficient is estimated from the bank, and if the sink is sampled as $Q$-shaped particles its noise travels along the slow mode. Prefer booking the sink against the field part with frozen constants, and have S2 check this.
  - **Tag bookkeeping** with mixture reweighting: only particles with the same tag may be paired.
  - **Dominance ratio near 1** in cores (SR §8.4).
- **Status.** Slab proxies only.

### 9.2 Censored-chain (variable-step) generations

- **Idea.** Split phase space into an active set $A$, where the residual is large and cancellation pays (fuel at all energies, thermal near-fuel moderator, resonance windows), and a quiet set $Q$ (epithermal and fast moderator, far field).
  - A particle that lands in $Q$ is continued analog, with EV path tallies, until it collides in $A$.
  - Only $A$-collisions count as generation steps.
  - Cancellation, the comb and normalization act on $A$-records only.
- **Exactness [D].** This is the Schur complement of the linear system $\delta Q=r+B\delta Q$:
$$\delta Q_A=\big(r_A+B_{AQ}(I-B_{QQ})^{-1}r_Q\big)+\big(B_{AA}+B_{AQ}(I-B_{QQ})^{-1}B_{QA}\big)\delta Q_A .$$
  Sampling $(I-B_{QQ})^{-1}$ by analog continuation is exact.
- **Why.** It removes the slowing-down modes from the iteration (C26) without giving up cancellation where it matters. It is the opposite choice from the completion region (C33), which censored the thermal region, exactly where cancellation pays.
- **Risk.** Candidates that arrive through a $Q$-excursion have no closed-form transition density, so mixture reweighting must leave them out. That is exact if candidates are grouped by arrival route, but it forgoes their cancellation.
- **Status.** New. Tested first as m-collision steps.

### 9.3 Conditioned or controlled production estimate, if a closed loop is kept

- **Idea.** The noise of $f_n$ comes from the bank's collision-estimated production (C24).
  - Replace it by the expected-value path tally of $\nu\Sigma_f$ (conditioning on flight distance, Proposition 3).
  - Or add a Henderson–Glynn martingale control with a low-order production importance $u_P$: $f_n+\sum w[u_P(z')-(Bu_P)(z)]$, which has conditional mean zero.
- **Why.** It lowers the noise at the source of the routing loop.
- **Status.** Untested. The NL next step "split $f$ into its parts" was never run. Cheap.

### 9.4 Freeze every accumulator

- **Rule [D].** Any per-field quantity that is estimated inside every run and enters every generation is a run-level offset. Freeze it (Proposition 5), as the constants were in 0083 (k FOM ×1.8–10).
- **Status.** The lane flux is the known case (S1). Audit the others.

### 9.5 Multi-response proposals

- **Idea.** Make the importance table a vector over the depletion set, and draw add-back states and tally energies from $p\propto|r|\sqrt{\sum_j\alpha_jm_j/R_j^2}$ (SR §11.1). The defensive form caps any one response's loss.
- **Why.** The present table is the pin-shape importance. Capture's importance lives in epithermal moderator and rim states (AT §4), so the proposal itself is spiky across responses.
- **Status.** Partly tested: a response-aware tally-energy proposal gave ×2.3 on water U-238 absorption, but Xe-135 dominated a plain mean in the fast lattice (DC).

### 9.6 Fine-lethargy low order in the quiet moderator

- **Idea.** In graphite away from the fuel the slowing-down kernel is exact and cheap (stationary carbon, uniform on $[\alpha E,E]$, $\alpha=0.716$). A few hundred lethargy bins there make $r\approx0$ where the slow content lives.
- **Why.** It complements 9.2.
- **Status.** Not built.

### 9.7 The depletion trajectory as the unit of work

- **Idea.** One absolute statepoint, then twin steps with periodic re-anchoring.
- **Evidence.** Gains of 19–44 on steps. The node error still drives coherent drift, so end-of-life inventories stay near 1 (GF §15), and absolute statepoints still need S1–S6.

### 9.8 CE–CE coupling for a single statepoint (speculative)

- **Idea.** Couple the CE process to a cheaper CE process with shared draws and likelihood ratios, using the twin's mechanism, instead of to a deterministic field. Candidates are the previous depletion step, or the same composition with smoothed resonances.
- **Risk.** Likelihood ratios across resolved resonances are unbounded unless the smoothing respects the band structure.
- **Status.** Idea only.

---

### 9.9 Importance control in the field's span (27 Dec)

- **Idea.** Subtract a per-response table $u_j$ (the isotropic adjoint at the field's resolution) from each injected state's score and add back its mean $\langle u_j,r\rangle$, which for a collision-consistent field is a functional of the field alone (zero in exact arithmetic for tables in its span; in general $\langle K^+u_j,\tilde\psi\rangle-\langle u_j,\tilde q\rangle$ on the lanes).
- **Why.** It is the only device that makes the importance factor of the injection term small, so with the field (primal) the injection term becomes a product of two small factors.
- **Exactness.** Exact for any table, given its mean; the mean is a lane response, or the cross-fitted replica mean for a gate.
- **Expected effect and risk.** Lab: information per state ×8–11 in direct replicas. Production: the add-back and ray terms, not the bank floor. Risks: production's small regions need region-resolved tables; routing may decouple an analog adjoint from production's importance.
- **Status.** Laboratory; gates P1, P2 specified.

### 9.10 Sample only what is unknown (28 Dec)

- **Principle.** The run's error is a sum of the random steps' surprises weighted by their outputs' importance (the martingale decomposition, C10). A part of a step's output whose conditional expectation is computable adds variance for nothing; replacing it by its expectation (stratification, a control with an exact mean, a rescale) is unbiased (Rao–Blackwell per step). The gain is largest on the iteration's slow modes, whose importance is c/(1 − λ).
- **Instances.** Successes: geometric control lanes, designed rays, the current-carrying field, P1, the injection impulse control. Failures: the double residual (in-span content sampled), the macrosteps and open loop (they move the known loop term, not the unknown drives), shared rays (a run-length error with unknown mean in every generation).
- **The slow mode.** The bank's net signed weight per coarse cell, kept with λ = 0.9955 per collision generation and driven by the intrinsic injection noise and the flights. Its importance makes it the whole fuel's dominant term, and its locality makes the residual method's inflation flat across lattices.
- **Design.** Every step should conserve its coarse expectation: the residual stratified by coarse cell and sign (zero expected net per cell with a collision-consistent field, to second order), flight children rescaled per cell to the parents' expected transfer (tabulated band transfer, one expected-value ray per parent for the radial classes), a per-cell comb. The coarse content then has no conditional variance; the bias is the O(1/N) ratio bias of a per-cell rescale.
- **Status.** Round 24 tests the mechanism with a table target. The conservative steps are to be built if it holds.

## 10. Open questions

1. Does the atlas's linear budget equal the variance of a built open-loop formulation (C17–C18)? Tested by S2 and S3.
2. How large is the deflation sink's noise against the present amplitude injection?
3. After S3, how much of capture's variance is persistence of the slowing-down mode? Measured by impulse response (S5 design B).
4. What are the water linear budgets for capture and the pin shape (S7)?
5. Does the method survive a dominance ratio near 1 at assembly or core scale (S8)?
6. Can the cost per state drop by 3× without losing exactness (Phase D1)?
7. What is the true $\kappa$ for capture in continuous energy, beyond the 12-resonance proxy?

---

## 11. Source index (where to look)

- **Reports.** The `claude/` namespace of the project ("Improving Convergence of MC"). The sm reports NL, RB, VT and VC exist as PDFs on the user's machine. The `.tex` sources of VC and RB are in the project; NL, VT and the sm patches are on the user's machine.
- **Code.**
  - cf branch: `examples/rmc/` in `/home/claude/ommc`; options in `production/stage8_options.txt`.
  - sm branch: `lnm.py`, `gates/replica_compare.py`, `atlas*.py`, on the user's machine.
- **Runs (cf workspace).** `/home/claude/vwork/ci` (conditioned injection, cf-0104/0105), `/home/claude/vwork/{water,g30}` (production and references).
- **Chats.** chat-BT: early history, history-based flights, netting. chat-AC: generating functions, the variational residual, Phase A–E work, and the last turns on the slow mode (l.10321–10697).

---

## 12. Changelog

- 2026-12-13: Created. Consolidated VC, VT, RB, NL, MT, AT, SR, SD, DS, CI, GF, DC and both chats. Added:
  - the verification table (Section 6);
  - the linear-budget proposition and the routing-price reading of the atlas (C17–C18);
  - the floor reading of "small correction" (C14–C16);
  - the program S1–S8 and the paradigm catalog.
- 2026-12-13: Branch table corrected (sm branched after 0094 and has its own 0095/0096); sm-0095–0108 applied as branch rmc-second-moment and merged into rmc-continuous-forward. Merged build passes 2-generation g30 smoke runs, with and without `--qoi-capture U238`.
- 2026-12-13: S1 done (cf-0109): frozen lane flux, eight paired replicas; result and revised next step added to Section 8.
- 2026-12-14: cf-0110: S1 conclusion corrected (lane ≈ 1/3, non-lane ≈ 60%, heavy tail); designed long rays; raw lane logging; priority back to the slow mode.
- 2026-12-15: §0.5 status added (pushed branch state, corrected capture budget, superseded cf-0109 numbers quoted by the local theory package, lane gate in the theory format, priority).
- 2026-12-15: Operation-log pipeline test: `gates/to_operation_log.py` converts the 12 logged replicas (iidr1–6, d12r1–6) to `rmc.predictive.operation-log.v1` (8 reduced states a_s, a_f, k, f/f̄, sum_s, sum_f, W_abs, size; ratio-share scores, exact identity; 120 lane components). The theory's `calibrate_logs.py` (7 train / 5 holdout, field-conditional groups) gives holdout/predicted variance 0.78 [0.06, 2.76]: the pipeline runs on production data, too few groups to calibrate. Files in `Claude outputs/cf-0109-0110/oplog_*`.
- 2026-12-15: cf-0111 history macrostep option and m = 16 pilot; local calibration campaign guide and scripts (`examples/rmc/campaign/`), inputs copied to the user's machine (`rmc_local_campaign/`).
- 2026-12-15: slow-mode cell-log diagnostics (iid vs macrostep 16, single paired runs); `gates/slow_mode.py`.
- 2026-12-15: macrostep scan (m = 4, 16, 32, 16 + designed rays; single paired runs) and the first 15 local iid replicas.
- 2026-12-15: coarse martingale controls tested offline (no gain); the stopping rule replaced by a formulation-change plan led by multilevel coupling.
- 2026-12-15: multilevel coupling pre-study (toy): energy-exact, space-approximate low fidelity couples; energy-coarse does not.
- 2026-12-15: spatial coupling toy (CP low fidelity): fails; coupling needs shared paths with weight perturbations.
- 2026-12-15: macrostep + bank feedback (worse, single run).
- 2026-12-15: m = 8 pilot; per-run statistics shown too noisy to rank macrostep variants; decision deferred to replica variance.
- 2026-12-15: S2 (empirical linear-noise model): open loop no gain; injection impulse control halves capture variance on 27 replicas; HPC campaign scripts.
- 2026-12-16: HPC campaign (9 configs x 72): macrostep withdrawn (no gain, likely 2e-4 bias); injection control x0.63 on all; d12 + control FOM ~2.
- 2026-12-16: round 2 (480-generation runs): 1/N holds, blocks uncorrelated; exact control x0.57/0.63; d12 + control FOM x2.8 over iid, 0.17 of analog.
- 2026-12-16: step 0 (record plus cell maps): stored-field cap, fast-range sign mixing, fission-tag injection, common-mode capture noise and the multi-pin prediction.
- 2026-12-16: collided-residual ceiling at production add-back states (|B r|/|r| <= 0.29, capture-weighted 0.29).
- 2026-12-16: POD representation lab: 4 shared modes per group leave ~0.3 of the residual's signal (flat and capture-weighted).
- 2026-12-16: round 3: analog supercell per-pin scaling (prediction withdrawn for graphite), pooled reduced-basis snapshots.
- 2026-12-17: theory book Vol. I and lab imported; same-point pairing ceiling on production snapshots (epithermal moderator x6.6, thermal x1).
- 2026-12-17: round 4: population scaling (d12N4 best uncontrolled, FOM 0.129), 256-line basis snapshots (evaluator noise floor in moderator resonance band), analog 5x5.
- 2026-12-17: book Vol. I revised against §0.5 (inferences retagged, ×10 routing price withdrawn, evaluator-noise term, marginal cost, measured residual split, Track C reordered); angular laboratory v2 (sign structure reproduced, 74% not; thermal share is a normalization effect; coarse importance overweights it; pairing needs the field first; epithermal pairs share directions).
- 2026-12-17: round 5 (d12N4L FOM 0.088, control table noise, noise variants: J/roulette unused in hybrid mode, lattice control lowers the noise) and lab A1/A2 campaigns.
- 2026-12-17: B2 reconciled (energy resolution); production epithermal residual is a radial current (l = 1 power 0.71, 99% radial); lab angular floors (exact P1 field FOM0 1190; production-like + P1 x1.5); theory book Vol. II chapters 1-4; Vol. I errata.
- 2026-12-18: round 6 (evaluator noise floor = the lattice control mean at 128 directions; add-back state scaling; control with a large table) and round 7 scripts (T1 current-carrying field, control directions).
- 2026-12-18: round 7 (T1: the first moment removes the radial current, mass 0.77; 2048 control directions remove the noise floor, controlled capture FOM 0.215; a control table must match the field) and round 8 scripts.

- 2026-12-18: production-measure injected weight (class shares from the snapshot design withdrawn), region-level basis test, round 9 scripts (analog regional capture, clean snapshots).
- 2026-12-18: analog reference corrected (U-238 (n,γ), FOM/analog × 3.36); rounds 8 and 9 results; round 10 scripts (analog at RMC's load, regional comparison with matching tables).
- 2026-12-18: regional exact controls (no regional gain), per-region variance split (lane term ≈ 45%), round 11 (long-ray scan).
- 2026-12-19: rounds 10–11 (analog at RMC's load: best whole-fuel 0.89, per-region 0.85 of analog; long rays cost ~30 ms each and do not pay); round 12 replaced by fewer rays.
- 2026-12-19: standing-against-analog ledger added at the top.
- 2026-12-19: Volume III test V2 (in-run regional error bars with the accumulated lane flux term).
- 2026-12-19: Volume III test V1 (analog per-region variance against region size; RMC slope comparison).
- 2026-12-19: Volume III tests G1 (gradient share, refuted) and Z1 (zero-sum noise, premise refuted).
- 2026-12-19: Round 12 (fewer long rays; model A refuted, model B) and ledger update.
- 2026-12-19: Round 13 queued (frozen lane flux files A/B, test L1).
- 2026-12-19: Round 13 results (L1 confirmed; first regional FOM above analog with a shared lane file) and ledger update.
- 2026-12-19: Amortization theory, lane labs A/B, B has no run-level part, round 14 factorial queued.

- 2026-12-19: Round 15 queued (geometric control lanes C++, dead zone).
- 2026-12-20: Round 14 results (the add-back states set B).
- 2026-12-21: Round 15 results (geometric control lanes: lane variance x0.004; single run 1.17 / 1.91 at 120 rays) and ledger.
- 2026-12-21: Round 16 queued (geometry file, proxy-only sweep, combined candidates).
- 2026-12-24: Round 16 results (geometry file removes the caveat; c16c 2.20 whole / 2.34 regions) and ledger.
- 2026-12-24: Round 17 queued (best candidate, field cost, burned state).
- 2026-12-25: Rounds 17 and 18 results (field cost, burned state, the capture table refuted, the bank is the floor).
- 2026-12-25: Round 19 (cheap control table, end-to-end FOM, the budget for twenty; bank scan and depletion responses queued).
- 2026-12-28: Round 21 results: P1 0.73 per region (missed, not refuted); ten responses 2.6–9.6 per region on the lanes; analog per-pin FOM ×0.32 at 128 pins (DR 0.95).
- 2026-12-27: Round 21 plan (P1, responses on lanes, lattice analog) and the mixed CC1 (0.337).
- 2026-12-27: Depletion responses rerun: thermal responses 1.5–5.7 per region, resonance and fast responses 0.2–0.4.
- 2026-12-26: Round 19 part (b) (response conversion bug) and CC1 (0.56 shells, 0.45 regions, about 0.34 mixed).
- 2026-12-26: Round 19 results (bank scan: no lever; B has a population-independent part; responses rerun).
- 2026-12-26: Collision-consistent base field: production-measure snapshot ceilings, G1 corrected, 2D pincell laboratory, evaluator controls, CC1 queued.
- 2026-12-27: The second moment as a product (law for every device); importance control in the collision-consistent field's span (lab: information per state ×8–11 in replicas, perfect-lineage FOM 6–11); depth-first refuted; corrections (field-limited claim, CC projection, lab CC2 consistency); gates P1, P2.
- 2026-12-28: Round 22b results (residual rows: inflation flat at ≈5, rebalance 2.0–2.6) and the round 23 plan; the bank's coarse content measured (λ 0.9955, the loop restores, intrinsic injection and flights drive, R² 0.75 whole / 0.11 regions); §9.10 sample only what is unknown; round 24 (coarse rebalance to a table) queued.
- 2026-12-29: Pin totals: variance budget by step, exact balancing in production, conditions for twenty, lanes in cross-section space; corrections (rows' pin crossing, S2's exponent); rounds 22a and 23 results; round 25 queued.
- 2026-12-29 (evening): round 23 complete (S1, nl50, xe); snapshot lanes built and measured; the lane description corrected; reference k 1.12660 ± 2 pcm; U-238 fission offset pooled; round 26 queued.
- 2026-12-30: rounds 25 and 26 results; in-bin bias and its fix; bhj failure and `--field-p2` wiring corrected; the energy march; composition of the injected weight; rounds 27 and 28 queued.
- 2026-12-30 (late): RESOLVE's own moments equal the converged field's; short fast histories; shared lines rejected; the estimate for the stored-flux control corrected (10–15, not twenty); energy-ordered bank and pins as replicas proposed.
- 2026-12-31: rounds 27 and 28 results and ledger; balancing law and constants from sweeps; graphite density of the march corrected; round 29 queued.
- 2026-12-31 (night): the fast residual, exact rebalancing, preparation from cross sections alone, water; corrections to the march; rounds 30 and 31 queued.
- 2027-01-01: round 29: the sweeps' balancing law biases production (refuted), the gain confirmed; the fast residual's capture agrees with the unbalanced set; the law's gate pooled over replicas.
- 2027-01-01 (evening): round 31: the fast residual confirmed on four problems; the preparation is the limit at 0.1%; lattices of different pins, round 32 prepared.
- 2027-01-02: the run of the fast residual 2 to 7 times and its preparation 5 to 6 times more efficient (local); a flaw of the constants corrected; no run-long offset of U-238 fission; round 33 (whole calculations) prepared.
