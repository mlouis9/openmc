# Running the g30 U-238 capture calibration campaign locally

This guide runs the replica campaign that the predictive-theory package needs (its steps 2–4): enough independent production replicas of the graphite 3.0 cm lattice, with raw lane ingredients and reduced transport states logged every generation, to calibrate and freeze the operation-log model and to audit it on held-out replicas. It also measures the capture variance budget with enough replicas to see its heavy tail.

Everything below is copy-pasteable. The scripts find every path from their own location, so they work the same on the host, in a devcontainer or in a docker container, wherever the `rmc` folder is mounted. In the commands, `RMC` is that mount point. Set it once per shell:

```bash
export RMC=/workspaces/rmc          # inside the container; on the host: export RMC=~/projects/openmc/rmc
```

Expected layout under `$RMC`: `openmc-cf/` (the worktree), `rmc_local_campaign/` (the inputs) and `output/research/rmc_predictive/` (the theory package). If anything sits elsewhere, export `WT`, `CAMPAIGN` or `THEORY` before running a script. Build and run in the same environment (the container), because the library and the Python packages must match.

---

## 0. What is already on your machine

The run inputs and the cross-section library were copied into `$RMC/rmc_local_campaign/` (99 files, 1.8 GB), mirroring the cloud workspace:

| path | what it is |
|---|---|
| `vwork/e2e/g30/` | lattice precompute: model, band field, tables, data term, MG library |
| `vwork/g30/r2/` | the consistent RESOLVE field and its low order (`lo.pkl`) |
| `vwork/g30/relift/` | MG lifts (`lifts_sweep10.h5`) and splits |
| `vwork/g30/cc/` | cone control and fixed control |
| `vwork/g30/const_fixed_u238.json` | fixed field constants for the U-238 capture QOI |
| `vwork/g30/vr2/u_resolve_lanes.npz` | the QOI lanes |
| `vwork/g30/shi_g30c.npz`, `vwork/res/shadow_fuel.npz` | state importance, add-back shadow |
| `xs_noinel/` | the no-inelastic library every RMC run uses |
| `MD5SUMS.txt` | checksums of all of the above |

All replicas share this one field and these constants, so the calibration is conditional on the field. That is the right target here, because the question is the run-to-run variance of the production iteration on a given field.

---

## 1. Build the code (branch `rmc-continuous-forward`)

Use a separate worktree, so your existing clone and its build are untouched.

```bash
cd $RMC/openmc
git fetch origin rmc-continuous-forward
git worktree add -b cf-campaign ../openmc-cf origin/rmc-continuous-forward
cd ../openmc-cf
git log --oneline -1          # expect 2802e936d or later

cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo -DOPENMC_USE_OPENMP=off -DOPENMC_USE_MPI=off
cmake --build build -j"$(nproc)"
ls -la openmc/lib/libopenmc.so   # the build copies the library here (POST_BUILD step)
```

Use the same compiler and HDF5 as your existing build. If CMake cannot find HDF5, add `-DHDF5_ROOT=<prefix>` exactly as for your current build directory (`grep HDF5 ../openmc/build/CMakeCache.txt` shows it). OpenMP is off on purpose: each replica runs on one thread, and replicas run in parallel.

**Python environment.** Use the container's Python, the one you already run the RMC scripts with (it needs numpy, scipy, h5py and the OpenMC Python dependencies). Do **not** `pip install -e` the worktree; the scripts put it first on `PYTHONPATH` instead. Step 3 prints which package and library are loaded. If it shows your other clone, create a clean environment:

```bash
python -m venv ~/venvs/rmc-cf && source ~/venvs/rmc-cf/bin/activate
pip install numpy scipy h5py lxml pandas matplotlib uncertainties endf
```

---

## 2. Size the parallelism

Each replica is one single-threaded process. Measure its peak memory in the smoke run (step 4), then choose

$$N_{par}=\min\big(\text{physical cores}-1,\ \lfloor 0.8\,\text{RAM}/\text{RSS}\rfloor\big).$$

On the cloud machine a replica took about 25 s per generation and 1 h for 150 generations. The lane builder peaked at 3.3 GB, so plan for 3.5–4 GB per replica until the smoke run says otherwise. On a 6-core, 16 GB laptop that is 3 replicas at a time, about 3 replicas per hour.

```bash
nproc; lscpu | grep -E "Core|Thread|Model name"; free -g
```

---

## 3. One-time setup

```bash
cd $RMC/openmc-cf/examples/rmc/campaign
bash check_paths.sh      # every path the campaign uses, Python packages, which openmc/libopenmc load
bash setup_local.sh
```

`check_paths.sh` must end with `ALL PATHS OK`. It also says whether the worktree has `--macrostep` (needed for sets C and D; `git -C $RMC/openmc-cf pull` once it is on the remote, then rebuild).

On its first run it checks the files against `MD5SUMS.txt` and rewrites the cloud paths (`/home/claude/...`) inside the model XML and JSON files to your paths. It then creates `vwork/g30/tq` (runs) and `vwork/g30/oplog` (logs) and prints the OpenMC package and library that Python loads. Both must be under `openmc-cf`.

---

## 4. Smoke run (about 5 minutes)

```bash
bash smoke_local.sh
```

This runs 2 inactive and 4 active generations of the campaign configuration. Check four things:

1. The exit status is 0, and the last line prints a capture `R` near 0.35 and the lane-log shapes `(6, 2, 60)` and `(6, 60)`.
2. `Maximum resident set size` gives the RSS for step 2 (in kB).
3. The seconds per generation in the `gen` lines set the campaign time: replica hours ≈ 150 × (s/gen) / 3600.
4. `vwork/g30/tq/smoke_local.log` has no Python traceback.

The first generation includes the setup, about 3–5 minutes on the cloud. Delete the smoke files afterwards:

```bash
rm -f $RMC/rmc_local_campaign/vwork/g30/tq/smoke_local.*
```

---

## 5. The campaign

### 5.1 Pre-registered design (decide before looking at results)

| set | config | replicas | seeds | purpose |
|---|---|---|---|---|
| A | `iid` (production rays) | 40 | 200000 + 1000 i, i = 1…40 | calibration (30 train / 10 holdout by `calibrate_logs.py`), variance budget, tail |
| B | `d12` (`--lr-lhs 12`, designed rays) | 20 | 400000 + 1000 i, i = 1…20 | intervention: lane-design effect on the full capture variance |
| C | `m4` (`--macrostep 4`) | 20 | 600000 + 1000 i | intervention: history macrostep 4 (normalization, k and amplitudes every 4 generations) |
| D | `m16` (`--macrostep 16`) | 20 | 800000 + 1000 i | intervention: history macrostep 16 |

Rules fixed in advance:

- **Inclusion.** Every replica that finishes counts. None is dropped for its value, and an outlier is reported, not removed.
- **Order.** If time is short, run A first (calibration), then D and C (the macrostep question), then B.
- **Analysis.** Run only `analyze_campaign.sh` (section 6), after each set is complete.
- **Success criteria.**
  - Calibration: the holdout/predicted variance-ratio 90% interval covers 1.
  - Intervention: a set's variance-ratio interval against set A excludes 1. A Levene p-value is quoted alongside it, because the tail is heavy.
  - Macrosteps: also require the mean within 2σ of the analog value, since a macrostep changes when the normalization acts.
- **Seeds** never overlap the cloud runs (93000, 96000–103000, 104000–110000).

### 5.2 Launch

Run inside `tmux` so the campaign survives a closed terminal:

```bash
tmux new -s rmc
cd $RMC/openmc-cf/examples/rmc/campaign
NPAR=3                                   # from step 2
bash run_campaign.sh iid 1 40 $NPAR 2>&1 | tee -a $RMC/rmc_local_campaign/campaign_A.log
bash run_campaign.sh d12 1 20 $NPAR 2>&1 | tee -a $RMC/rmc_local_campaign/campaign_B.log
bash run_campaign.sh m4  1 20 $NPAR 2>&1 | tee -a $RMC/rmc_local_campaign/campaign_C.log
bash run_campaign.sh m16 1 20 $NPAR 2>&1 | tee -a $RMC/rmc_local_campaign/campaign_D.log
# detach: Ctrl-b d      reattach: tmux attach -t rmc
```

Replica `i` of set A is named `iidc<i>` and writes `iidc<i>.json`, `.qoi.json`, `.log` and `.rows.jsonl` to `vwork/g30/tq/`.

### 5.3 Monitor

```bash
cd $RMC/rmc_local_campaign/vwork/g30/tq
ls iidc*.json d12c*.json 2>/dev/null | grep -vc qoi        # finished replicas
for f in $(ls -t *.log | head -$NPAR); do echo "$f $(grep -c 'gen ' $f)/150"; done   # running ones
grep -l Traceback *.log                                     # failures
```

### 5.4 Restart after a reboot or crash

Run the same command again. `production/job.sh` skips replicas whose `.json` exists and restarts interrupted ones from generation 0. A replica is one 150-generation chain, so it cannot resume mid-run, and the restart costs at most one replica time per slot.

### 5.5 Fewer resources

- **Smaller campaign:** run `bash run_campaign.sh iid 1 20 $NPAR` first. Twenty replicas already bound the variance within a factor of about 1.7 at 90%; extend to 40 later with `iid 21 40`.
- **Background without tmux:** `nohup bash run_campaign.sh iid 1 40 3 > campaign_A.log 2>&1 &`.

---

## 6. Analysis

```bash
cd $RMC/openmc-cf/examples/rmc/campaign
bash analyze_campaign.sh 2>&1 | tee $RMC/rmc_local_campaign/analysis_$(date +%F).txt
```

It runs four steps:

1. **Legacy audit.** `legacy_audit.py` on every replica, the theory's acceptance step 1, written to `*.audit.txt` beside each run.
2. **Replica comparison.** `gates/capture_replicas.py` compares each of sets B, C and D with set A. It prints the mean, the variance per generation with 95% chi-square intervals, the FOM at measured cost, the F interval of the ratio, and each replica's R.
3. **Budget split.** `gates/lane_inrun.py` gives, per replica, R, the in-run lane error (delta method on the logged lane integrals and lengths), and the non-lane remainder. It then summarizes the total, non-lane and lane variance per generation.
4. **Calibration.** `gates/to_operation_log.py` writes `oplog/iid.npz` and `oplog/d12.npz` in the `rmc.predictive.operation-log.v1` format. The theory's `calibrate_logs.py` then fits set A with a 25% holdout and 200 whole-group bootstraps. Its output is `oplog/iid_calibration_audit.json` and the frozen closure `oplog/iid_frozen_closure.npz`. The script runs a copy of `calibrate_logs.py` that allows NaN in its output, because the original raises an error when a bootstrap quantile is NaN.

The operation-log states are the eight reduced coordinates in the run rows: a_s, a_f, k, f/f̄, the signed bank weights by tag, W_abs, and bank size. Scores are each generation's share of the ratio response, so `reported = sum(scores)` holds exactly. Lane components are the S-contracted integrals per tag and QOI region, with lengths. If the calibration shows the companion closure needs richer states (the slow mode lives in tag-s, 100 eV–10 keV moderator weight), that is the next writer change, and it needs new runs.

---

## 7. What to send back

Copy these into `Claude outputs/` (or attach them) for the next agent:

```bash
cd $RMC/rmc_local_campaign
tar czf campaign_results_$(date +%F).tgz analysis_*.txt campaign_*.log \
  vwork/g30/oplog/*.npz vwork/g30/oplog/*.json vwork/g30/tq/*.qoi.json vwork/g30/tq/*.audit.txt
```

The full `*.json` run files (about 6 MB each) are needed only to re-derive quantities that are not in the operation logs. Keep them locally.

---

## 8. Troubleshooting

| symptom | cause and fix |
|---|---|
| `OSError: ... libopenmc.so` or the wrong `openmc.__file__` in step 3 | another OpenMC install wins on `sys.path`; use the clean venv of section 1 |
| `Existing MGXS library file ... will be used` pointing to `/home/claude` | a file escaped the path rewrite; `grep -rl /home/claude $RMC/rmc_local_campaign` and rerun `setup_local.sh` |
| HDF5 "file locking" errors | `export HDF5_USE_FILE_LOCKING=FALSE` (env.sh already sets it) |
| `python: command not found` | export `PYTHON=python3` (the scripts and `run_g30.sh` use `$PYTHON`) |
| `/usr/bin/time` missing in the container | the smoke run still works; read the peak memory from `top` or `ps -o rss= -C python` while it runs |
| replicas slower than expected | check `OMP_NUM_THREADS=1` (env.sh sets it), that `NPAR` ≤ physical cores, and thermal throttling (`watch -n5 'grep MHz /proc/cpuinfo | head'`) |
| memory pressure or OOM kills | lower `NPAR`; env.sh's malloc settings keep RSS flat |
| `calibrate_logs` NaN in bootstrap quantiles | too few holdout replicas; wait for ≥ 20 in set A |

---

## 9. Reference: the configuration

Base: `production/run_g30.sh` (graphite 3.0 cm pitch, 30 inactive + 120 active generations, 100k bank, 6000 add-back states, 250 long rays). Campaign flags:

```text
--qoi-capture U238 --qoi-alloc 8 256 --const-fixed $ROOT/g30/const_fixed_u238.json
--qoi-lanes $ROOT/g30/r2 $LN --qoi-lanes-primary            # F1 configuration
--lr-lhs 12                                                  # set B only
```

Cloud results for comparison: the 14 iid replicas gave a variance of 9.5×10⁻⁵ per generation (FOM 0.041 at 24.9 s per generation). The lane term was about a third and the non-lane part about 60%, with single replicas 3×10⁻³ low. The 6 designed-ray replicas gave 8.7×10⁻⁵. See `RMC_Lane_Design_Report` and `RMC_Living_Synthesis.md` §0.5.
