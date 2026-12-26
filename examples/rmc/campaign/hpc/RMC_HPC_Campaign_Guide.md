# RMC replica campaign on INL HPC (Sawtooth or Bitterroot)

This guide runs the capture-variance replica sets on one or more whole nodes. Each replica is one single-threaded process. A node runs as many replicas at once as its memory allows. You send back a small set of `.npz` files (about 150 MB in total) and a text report.

The scripts are in the worktree at `examples/rmc/campaign/hpc/`:

| file | purpose |
|---|---|
| `hpc_env.example.sh` | template for the file that loads your Python environment on a compute node |
| `smoke_hpc.sh` | 6-generation smoke run with peak memory, on a compute node |
| `submit_pbs.sh` | Sawtooth (PBS Pro): one job per node and per chunk of replicas |
| `submit_slurm.sh` | Bitterroot (Slurm): the same with `sbatch` |
| `summarize.py` | packs the finished replicas per configuration into `hpc_<CONFIG>.npz` and prints the replica report |

They reuse `../local_env.sh`, `../setup_local.sh`, `../check_paths.sh` and `../run_campaign.sh` from the local campaign. Paths come from where the scripts sit, so the only layout rule is that the worktree and the inputs are siblings:

    $RMCDIR/openmc-cf/                 worktree of branch rmc-continuous-forward
    $RMCDIR/rmc_local_campaign/        inputs (vwork, xs_noinel), copied from your machine

Sawtooth nodes have 48 cores and 192 GB, and the scheduler is PBS Pro. Bitterroot uses Slurm. Check its node size with `sinfo -o "%P %c %m" | sort -u` (cores, MB). The commands below are for Sawtooth. Where Bitterroot differs, it is noted.

---

## 0. What to run and what to send back

| phase | configurations | replicas | per node | jobs | wall per job | what it decides |
|---|---|---|---|---|---|---|
| H1 | `iid`, `m4`, `m8`, `m16`, `m32` | 101–172 (72 each) | 36 | 10 | about 2 h | whether the history macrostep lowers capture's replica variance, and which m |
| H2 | `d12`, `m16d12` | 101–172 (72 each) | 36 | 4 | about 2 h | designed rays alone and on top of the macrostep |
| H4 | `nz3k`, `n10k` | 101–172 (72 each) | 36 | 4 | about 1.5 h | whether a cheaper residual step (it is 83% of a generation's time) keeps its variance once the injection control is applied |
| H3 | `iidN4`, `m16N4` | 101–132 (32 each) | from the smoke run (about 12–16) | 4–6 | 6–10 h | population scaling: whether variance × population is constant (the Monte Carlo rate) or the iteration's feedback noise shrinks with population |

- **Configurations** (`run_campaign.sh`):
  - `iid` is the production configuration.
  - `mM` is the history macrostep `--macrostep M`.
  - `d12` is `--lr-lhs 12`.
  - `N4` multiplies the bank and add-back draws by 4 (`--N-B 400000 --N-delta 400000`).
  - `nz3k` halves the add-back states (`--hybrid 16 1 3000 16`), and `n10k` halves the residual samples per tag (`--N 10000 --N-f 10000`).
- **Seeds.** Replica $i$ of a configuration uses seed base $b_{cfg}+1000\,i$. Indices from 101 up never coincide with your local sets (1–40) or with each other, so the HPC replicas can be pooled with the local ones of the same configuration.
- **Size.** H1 is about 20 node-hours, and the whole program is under 100 node-hours.

**Send back** the folder `$RMCDIR/hpc_out` (section 7). Copy it next to the campaign folder on your machine (`~/projects/openmc/rmc/hpc_out`) and tell me. If H1 finishes first, send it then.

---

## 1. Work area

Use a project or scratch file system with room for about 10 GB:
- inputs: 1.8 GB;
- replicas: about 12 MB each, roughly 6 GB for everything.

```bash
export RMCDIR=/path/to/your/scratch/rmc        # pick yours; must be visible from compute nodes
mkdir -p $RMCDIR && cd $RMCDIR
echo "export RMCDIR=$RMCDIR" >> ~/.bashrc
```

---

## 2. Copy the inputs from your machine

Run this **on your machine's host shell**, not in the container: the host path is `~/projects/openmc/rmc`. Leave out the local run outputs.

```bash
rsync -avP --exclude 'vwork/g30/tq/' --exclude 'vwork/g30/oplog/' \
  ~/projects/openmc/rmc/rmc_local_campaign  <user>@<sawtooth-login-host>:<RMCDIR>/
```

- If you reach Sawtooth through a gateway, add `-e "ssh -J <user>@<gateway-host>"`.
- If rsync through the gateway is awkward, make a tarball instead and copy it the way you normally move files to INL HPC:
  ```bash
  tar --exclude 'vwork/g30/tq' --exclude 'vwork/g30/oplog' -czf rmc_inputs.tgz -C ~/projects/openmc/rmc rmc_local_campaign
  ```
  Then unpack it on Sawtooth with `tar -xzf rmc_inputs.tgz -C $RMCDIR`.

The copied files carry your container's paths (`/workspaces/rmc/...`). Step 5 rewrites them to `$RMCDIR`, using the prefix recorded in `.paths_prefix`, so copy that file too (rsync and tar both include it).

---

## 3. Python environment (once, on a login node)

A conda environment supplies Python, the HDF5 library, CMake and a C++17 compiler, so nothing depends on module versions.

If you already have conda or miniforge, skip the install. Look first with `module avail 2>&1 | grep -i -E "conda|forge|mamba"`. If there is a module, load it instead of installing.

```bash
cd ~ && curl -L -O https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
bash Miniforge3-Linux-x86_64.sh -b -p ~/miniforge3
source ~/miniforge3/etc/profile.d/conda.sh

conda create -y -n rmc -c conda-forge python=3.11 numpy scipy h5py lxml pandas matplotlib \
      uncertainties hdf5 cmake make gxx_linux-64 gcc_linux-64
conda activate rmc
pip install endf
```

Write the environment file that every job sources:

```bash
cp $RMCDIR/openmc-cf/examples/rmc/campaign/hpc/hpc_env.example.sh ~/rmc_hpc_env.sh   # after step 4 clones the worktree
# edit the first line if conda lives elsewhere or comes from a module
echo "export HPC_ENV=~/rmc_hpc_env.sh" >> ~/.bashrc
echo "export HPC_PROJECT=<your project code>" >> ~/.bashrc    # PBS -P (Sawtooth) / --wckey (Bitterroot)
source ~/.bashrc
```

---

## 4. Build the code (once, on a login node or in a short interactive job)

```bash
source ~/miniforge3/etc/profile.d/conda.sh && conda activate rmc
cd $RMCDIR
git clone -b rmc-continuous-forward https://github.com/mlouis9/openmc.git openmc-cf
cd openmc-cf
git log --oneline -1               # must be the HPC campaign commit or later (it adds campaign/hpc/)

cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo \
      -DOPENMC_USE_OPENMP=off -DOPENMC_USE_MPI=off \
      -DHDF5_ROOT=$CONDA_PREFIX -DCMAKE_PREFIX_PATH=$CONDA_PREFIX
cmake --build build -j2            # a login node's memory limit kills -j8; on a compute node use -j24
ls -la openmc/lib/libopenmc.so     # the build copies the library here
```

Register the worktree as an editable package. `openmc/__init__.py` reads its version from the package metadata, so a fresh environment needs this. It copies nothing and builds nothing:

```bash
python -m pip install --no-deps --ignore-requires-python -e .     # add SETUPTOOLS_SCM_PRETEND_VERSION=0.15.0 in front if setuptools-scm fails
python -c "import openmc, openmc.lib; print(openmc.__file__, openmc.lib._dll._name)"   # both under openmc-cf
```

OpenMP is off on purpose: replicas run one per core. If CMake picks the system compiler instead of conda's, add `-DCMAKE_CXX_COMPILER=$CXX -DCMAKE_C_COMPILER=$CC` (conda sets both on activation).

---

## 5. Path setup and checks (once)

```bash
source $HPC_ENV
cd $RMCDIR/openmc-cf/examples/rmc/campaign
bash setup_local.sh        # rewrites /workspaces/rmc/... to $RMCDIR/...; prints the openmc package and library
bash check_paths.sh        # must end with ALL PATHS OK and report --macrostep present
```

The two lines `setup_local.sh` prints must both point under `$RMCDIR/openmc-cf`. The checksum step is skipped for a copy that was already set up on your machine.

---

## 6. Smoke runs on a compute node (about 15 minutes)

Get an interactive node.
- Sawtooth:
  ```bash
  qsub -I -P $HPC_PROJECT -l select=1:ncpus=48 -l walltime=01:00:00
  ```
- Bitterroot:
  ```bash
  srun --nodes=1 --exclusive --wckey=$HPC_PROJECT --time=01:00:00 --pty bash
  ```

Then:

```bash
source $HPC_ENV
cd $RMCDIR/openmc-cf/examples/rmc/campaign/hpc
bash smoke_hpc.sh                                   # production population
bash smoke_hpc.sh --N-B 400000 --N-delta 400000     # the N4 population (H3)
```

Each prints `exit 0`, `Maximum resident set size (kbytes)`, the elapsed time and the last generation lines. Both also exercise `--macrostep`.

If `/usr/bin/time` is missing, run `ps -o rss= -C python` in a second shell during the run and take the largest value.

Choose replicas per node:

$$N_{par}=\min\left(\text{cores}-2,\ \left\lfloor\frac{0.85\,\text{node memory}}{\text{max RSS}}\right\rfloor\right)$$

On Sawtooth with a peak of about 4 GB this gives 40. The commands below use 36 for headroom. Put the N4 value in `NP4`.

---

## 7. Submit

All commands run on a login node from the `hpc` folder, with `HPC_ENV` and `HPC_PROJECT` exported. The arguments are `CONFIG FIRST LAST NPAR [WALLTIME] [PER_JOB]`. A job runs `PER_JOB` replicas (default `NPAR`), `NPAR` at a time.

```bash
cd $RMCDIR/openmc-cf/examples/rmc/campaign/hpc
SUB=submit_pbs.sh            # Bitterroot: SUB=submit_slurm.sh
NP=36                        # from section 6
NP4=12                       # from the N4 smoke run

# H1: macrostep scan (10 jobs)
for c in iid m4 m8 m16 m32; do bash $SUB $c 101 172 $NP 04:00:00; done

# H2: designed rays alone and with the macrostep (4 jobs)
for c in d12 m16d12; do bash $SUB $c 101 172 $NP 04:00:00; done

# H4: cheaper residual step (4 jobs)
for c in nz3k n10k; do bash $SUB $c 101 172 $NP 04:00:00; done

# H3: population scaling (each N4 replica takes about 4x as long)
for c in iidN4 m16N4; do bash $SUB $c 101 132 $NP4 16:00:00; done
```

**Bitterroot.** A node fits more replicas at once (about 56 at 4 GB on a 256 GB node). Use `NP=56`, and keep the replica ranges as above. The last job of a range then simply runs fewer replicas.

**Monitor.**

```bash
qstat -u $USER                                   # Bitterroot: squeue -u $USER
source ../local_env.sh
for c in iid m4 m8 m16 m32 d12 m16d12 nz3k n10k iidN4 m16N4; do
  printf "%-7s %3d done\n" $c $(ls $ROOT/g30/tq/${c}c1[0-9][0-9].json 2>/dev/null | wc -l); done
grep -h FAILED logs/*.out                         # a failed replica's own log is $ROOT/g30/tq/<name>.log
grep "gen " $ROOT/g30/tq/m16c101.log | tail -2    # seconds per generation under full-node load
```

**Restarts.** If a job hits its walltime or a node fails, submit the same command again. Finished replicas are skipped and interrupted ones start over. A partial replica never enters the summary, because only finished `.json` files are read.

---

## 8. Summarize and hand off

On a login node, or in a short interactive job if the login node limits memory:

```bash
source $HPC_ENV
source $RMCDIR/openmc-cf/examples/rmc/campaign/local_env.sh
python $WT/examples/rmc/campaign/hpc/summarize.py $ROOT/g30/tq $RMCDIR/hpc_out \
       iid m4 m8 m16 m32 d12 m16d12 nz3k n10k iidN4 m16N4 | tee $RMCDIR/hpc_out/report.txt
du -sh $RMCDIR/hpc_out
```

**The report.** For each configuration it gives:
- the replica mean of capture R;
- the relative variance per active generation, with a 95% interval;
- seconds per generation under load;
- the FOM against the analog reference.

For each configuration against `iid` it gives:
- the variance ratio with a bootstrap 90% interval;
- the FOM ratio;
- the mean shift in σ. Exactness requires shifts within about ±2σ.

**What `hpc_<CONFIG>.npz` holds per replica:**
- R;
- the per-generation capture pieces per pin (B, L, D, F);
- k, f, the amplitudes, net weight, W_abs and time per generation;
- the lane logs;
- the cell log's per-cell signed sums (bank, injection, children, scaled, combed) and its scalars, which the injection control is computed from.

This is everything I need for the replica analysis, the slow-mode analysis and the open-loop model, without the 12 MB raw files.

**Copy back to your machine** (host shell):

```bash
rsync -avP <user>@<sawtooth-login-host>:<RMCDIR>/hpc_out ~/projects/openmc/rmc/
```

Then tell me it is there. Keep the raw `vwork/g30/tq` on HPC until I confirm the analysis. I may ask for a few raw replica files by name.

---

## 9. Troubleshooting

| symptom | cause and fix |
|---|---|
| `run setup_local.sh first` | section 5 was not run in this copy (it writes `rmc_local_campaign/.paths_prefix`) |
| `setup_local.sh` reports `cloud paths left` | some input still names `/home/claude`. Send me the listed file names. |
| `ImportError` or `libhdf5` not found on a compute node | the job did not load the conda environment. Check `HPC_ENV` and that it sets `LD_LIBRARY_PATH=$CONDA_PREFIX/lib`. |
| `openmc package:` shows another clone | `PYTHONPATH` or a `pip install -e` of another OpenMC precedes the worktree. Run `pip uninstall openmc` in the `rmc` env. |
| replicas killed with no Python error, `dmesg`/job log mentions OOM | too many per node: lower `NPAR` by 20% and resubmit the same range |
| seconds per generation more than about 1.5× the smoke value | memory-bandwidth contention: lower `NPAR` (throughput usually peaks a little below the core count) |
| `unknown CONFIG` | the worktree predates the HPC commit: `git pull` (no rebuild needed for the Python scripts) |

---

## 10. Round 2: production-length runs (H5)

Round 1 (72 replicas each of nine configurations, 120 active generations) gave three results:
- the macrostep is withdrawn;
- the injection control keeps about 0.63 of capture's variance in every configuration;
- the control stays exact and as effective when its table comes from a *different* configuration's replicas: d12 controlled with the iid table keeps 0.617.

Round 2 checks this at production length. The slow scattering mode remembers about 600 generations, longer than a 120-generation run, so the per-generation variance and the control's gain must be measured on runs longer than that memory.

| configuration | arguments | replicas | jobs × replicas | wall per job |
|---|---|---|---|---|
| `iidL` | production, 480 active generations | 101–136 (36) | 2 × 18 | about 3 h |
| `d12L` | `--lr-lhs 12`, 480 active generations | 101–136 (36) | 2 × 18 | about 3 h |

Each replica runs 510 generations, about 2.5–3.5 h at 17–25 s per generation. Eighteen replicas use about 72 GB, so a job fits any node, including the 122 GB `short` nodes.

### Steps

**1. Update the worktree** (login node, Slurm variables cleared):

```bash
unset $(env | grep -o '^SLURM_[A-Z_]*')
source $HPC_ENV
cd $RMCDIR/openmc-cf && git pull && git log --oneline -1      # the round-2 commit or later
cd examples/rmc/campaign/hpc
```

No rebuild is needed: only Python and shell scripts changed.

**2. Submit:**

```bash
SUB=submit_slurm.sh
for c in iidL d12L; do bash $SUB $c 101 136 18 06:00:00; done
squeue -u $USER
```

**3. Monitor** (section 7's commands, with the new names):

```bash
source $RMCDIR/openmc-cf/examples/rmc/campaign/local_env.sh
wc -l $ROOT/g30/tq/iidLc10[1-3].rows.jsonl $ROOT/g30/tq/d12Lc10[1-3].rows.jsonl   # 510 lines when finished
grep -h FAILED logs/rmc_iidL_*.out logs/rmc_d12L_*.out
for c in iidL d12L; do printf "%-5s %3d done\n" $c $(ls $ROOT/g30/tq/${c}c1[0-9][0-9].json 2>/dev/null | wc -l); done
```

If a job hits its walltime, resubmit the same range: finished replicas are skipped and unfinished ones restart.

**4. Summarize into a new folder,** once both show 36 done:

```bash
python $WT/examples/rmc/campaign/hpc/summarize.py $ROOT/g30/tq $RMCDIR/hpc_out2 iidL d12L \
       | tee $RMCDIR/hpc_out2/report.txt
du -sh $RMCDIR/hpc_out2          # about 2 x 90 MB (the cell logs are four times longer)
```

The report's FOM-against-iid line is missing here, because `iid` is not in this call. I compare against round 1 myself.

**5. Copy back** (host shell on your machine):

```bash
rsync -avP <bitterroot-host>:/scratch/louimatt3/rmc/hpc_out2 ~/projects/openmc/rmc/
```

Then tell me. I run `gates/hpc_control.py` on the packs with the table from round 1 (`--law iid`), which is the exact form of the control.

### Optional: population scaling (H3)

This needs the 4× smoke run's peak memory first:

```bash
sbatch --nodes=1 --exclusive --mem=0 --wckey=$HPC_PROJECT --time=00:40:00 --output=logs/smokeN4_%j.out \
       --wrap="source $HPC_ENV; export OMP_NUM_THREADS=1; bash smoke_hpc.sh --N-B 400000 --N-delta 400000"
grep -E "exit|Maximum resident|Elapsed" logs/smokeN4_*.out
```

Set $NP4=\lfloor 0.85\times 122\,\mathrm{GB}/\mathrm{RSS}\rfloor$ (the smallest node), then:

```bash
for c in iidN4 m16N4; do bash $SUB $c 101 132 $NP4 12:00:00; done
```

Since the macrostep is withdrawn, `iidN4` alone is enough if allocation is tight.

---

## 11. Round 3 (overnight): reduced-basis snapshots and analog supercells

Two independent measurements, submitted together, with a summary job that runs after both.

| part | what | resources | output |
|---|---|---|---|
| reduced-basis snapshots | 24 production g30 runs, each sampling 200 add-back states on a common energy × direction × position design (4800 snapshots), two 64-line evaluations each | 1 node, about 1 h | `hpc_out3/pod/pod_*.npz`, `hd_*_001.npz` |
| analog supercells | 48 analog replicas of the n × n graphite supercell for n = 1, 2, 3, 5 (20 000 particles per pin per batch, 120 batches, 30 inactive) with per-pin fuel capture, U-238 (n,γ) and fission | 1 node per n, up to about 2 h for n = 5 | `hpc_out3/analog/an_n*_s*.json` |
| summary | POD analysis (capture-weighted with the round-1 iid pack) and per-pin analog statistics | 4 cores, minutes | `hpc_out3/report_pod.txt`, `report_analog.txt` |

### Steps

```bash
unset $(env | grep -o '^SLURM_[A-Z_]*')
source $HPC_ENV
cd $RMCDIR/openmc-cf && git pull && git log --oneline -1
cd examples/rmc/campaign/hpc
bash overnight_slurm.sh            # defaults: 24 POD runs, 48 replicas, n = 1 2 3 5
squeue -u $USER
```

**Smoke check first (optional, about 5 minutes on a compute node).**

```bash
sbatch --nodes=1 --exclusive --mem=0 --wckey=$HPC_PROJECT --time=00:20:00 --output=logs/r3smoke_%j.out \
  --wrap="source $HPC_ENV; export OMP_NUM_THREADS=1; bash $PWD/analog_supercells.sh 2 900 901 2; bash $PWD/pod_snapshots.sh 2 10 16"
```

Then delete the smoke outputs before the real submission:

```bash
rm -rf $RMCDIR/hpc_out3
```

**Monitor.**

```bash
ls $RMCDIR/hpc_out3/pod/pod_*.npz | wc -l                 # 24 when done
for n in 1 2 3 5; do echo "n=$n $(ls $RMCDIR/hpc_out3/analog/an_n${n}_s*.json 2>/dev/null | wc -l)"; done
grep -h FAILED logs/pod_*.out logs/analog_*.out
```

**Restarts.** Every script skips finished outputs, so resubmitting `overnight_slurm.sh` after a timeout only redoes what is missing.

**In the morning,** check `cat $RMCDIR/hpc_out3/report_analog.txt` and copy back from the host shell:

```bash
rsync -avP <bitterroot-host>:/scratch/louimatt3/rmc/hpc_out3 ~/projects/openmc/rmc/
```

The folder is about 80 MB.

---

## 12. Round 5: evaluator noise, d12N4L with the exact control, more snapshots

| part | what | resources |
|---|---|---|
| evaluator noise | the same 600 states and design evaluated under six variants (production; inner energy draws J = 256; no line roulette; no tangent-linear CE correction; no lattice control; no cone) | 1 node, about 1–2 h |
| d12N4L | designed rays, 4× population, 480 active generations, 36 replicas (8 per node, 5 jobs) | about 4–6 h per job |
| more snapshots | 48 runs × 200 states, 64 lines, common design (`podB`) | 2 nodes, about 1 h |
| summary | `report_noise.txt` (noise column per variant), `report_d12N4L.txt` (replica statistics and the exact control with the round-4 iidN4 replicas as table), `hpc_d12N4L.npz` | automatic |

```bash
unset $(env | grep -o '^SLURM_[A-Z_]*'); source $HPC_ENV
cd $RMCDIR/openmc-cf && git checkout examples/rmc && git pull && git log --oneline -1
cd examples/rmc/campaign/hpc && bash overnight3_slurm.sh
squeue -u $USER
```

**Check for failures** about 15 minutes after the jobs start:

```bash
grep -h FAILED logs/noise_*.out logs/podB_*.out logs/rmc_d12N4L_*.out
for v in base J256 norr not1 nolcv nocone; do echo "$v $(ls $RMCDIR/hpc_out3/noise_$v/pod_*.npz 2>/dev/null | wc -l)/4"; done
```

**Copy back** `hpc_out3` as before. The new parts are the `noise_*`, `podB` and report files and `hpc_d12N4L.npz`.

## 13. Round 6 (17 December): line scan, add-back state scaling, a large control table, lab reruns

```bash
unset $(env | grep -o '^SLURM_[A-Z_]*'); source $HPC_ENV
cd $RMCDIR/openmc-cf && git pull && cd examples/rmc/campaign/hpc && bash overnight4_slurm.sh
```

| part | question | resources |
|---|---|---|
| line scan (`lines_16` … `lines_1024`) | does the add-back noise fall as $M^{-1/2}$ with the number of backward lines on the same states, or is it heavy-tailed or per-state | 4 nodes, 2–10 h |
| `d12S12kL`, `d12S24kL` | production-length variance and cost with 2× and 4× add-back states (the bank-size scaling of round 5 bought nothing) | 6 nodes, ≈ 4–8 h |
| `iidL2` | 72 fresh iid replicas × 480 generations: a table large enough that the exact control's table noise is small against one run | 3 nodes, ≈ 4 h |
| lab A2/A1 reruns | the tasks that ran out of memory in round 5 (A2 at 24 workers, A1 at 48) | 2 nodes |

Failure checks after 15 minutes:

```bash
grep -h FAILED logs/lines*_*.out logs/rmc_d12S*.out logs/rmc_iidL2_*.out logs/lab*_*.out
ls $RMCDIR/hpc_out4/lines_*/pod_*.npz | wc -l        # 48 when the scan is done
```

Hand-off: `rsync -av bitterroot:/scratch/louimatt3/rmc/hpc_out4/ ~/projects/openmc/rmc/hpc_out4/` and the
lab directory as in section 12 (`report_round6.txt` and the three `hpc_*.npz` packs are what I need).

## 14. Round 7 (18 December): the current-carrying field (book T1) and the lattice control's mean

```bash
unset $(env | grep -o '^SLURM_[A-Z_]*'); source $HPC_ENV
cd $RMCDIR/openmc-cf && git pull && cd examples/rmc/campaign/hpc && bash overnight5_slurm.sh
```

| part | question | resources |
|---|---|---|
| `cc_p1` build | g30's current-carrying field (`resolve_cc.py --p1 --p2`, about 2.2 GB in `$ROOT/g30/cc_p1`) | 1 node, ≈ 15 min |
| T1 snapshots (`t1_base`, `t1_p1`, `t1_p1p2`) | does the field's first (and second) angular moment remove the epithermal moderator's radial current from the residual | 1 node, after the build |
| `mg512_M16` … `mg2048_M64` | does the 0.36 noise floor fall with more directions for the lattice control's mean (production 128) | 1 node |
| `d12mg512L`, `d12mg2048L`, `d12P1L` | production-length capture variance and cost of each change (36 replicas × 480 generations) | 9 nodes |

`d12P1L` waits for the build. Its capture mean is compared with d12L's in the summary: the first-moment part's own
first-flight capture is not booked in the capture tally (only its fission and absorption constants are), so a
shift of the mean is the test of that.

Failure checks:

```bash
cat logs/ccp1_*.out
grep -h FAILED logs/t1_*.out logs/mg_*.out logs/rmc_d12mg*.out logs/rmc_d12P1L_*.out
```

Hand-off: `rsync -av bitterroot:/scratch/louimatt3/rmc/hpc_out5/ ~/projects/openmc/rmc/hpc_out5/` (and the lab
directory, section 13).

## 15. Round 8 (18 December): the two round-7 fixes together, with matching control tables

```bash
unset $(env | grep -o '^SLURM_[A-Z_]*'); source $HPC_ENV
cd $RMCDIR/openmc-cf && git pull && cd examples/rmc/campaign/hpc && bash overnight6_slurm.sh
```

| part | question | resources |
|---|---|---|
| `d12P1mgL` | designed rays + current-carrying field + 2048 control directions, 36 × 480 | 3 nodes, ≈ 4 h |
| `iidP1mgL`, `iidP1L` | 72 × 480 each: control tables from the same field as `d12P1mgL` and round 7's `d12P1L` | 12 nodes, ≈ 4 h |
| `d12mg2048L2` | 36 fresh replicas of `d12mg2048L`, to confirm its controlled ratio 0.377 | 3 nodes, ≈ 4 h |

A control table must come from runs with the same field: round 7's `d12P1L` with the table of the
production field (`iidL2`) shifted the controlled mean by −15.5 sd. The summary also applies the 2048-direction
P1 table to the 128-direction P1 runs, as a check that the lattice control's directions leave the injection's
mean unchanged (a shift near zero).

Failure check: `grep -h FAILED logs/rmc_d12P1mgL_*.out logs/rmc_iidP1*.out logs/rmc_d12mg2048L2_*.out`.
Hand-off: `rsync -av bitterroot:/scratch/louimatt3/rmc/hpc_out6/ ~/projects/openmc/rmc/hpc_out6/`.

## 16. Round 9 (18 December): regional FOM against analog, clean residual snapshots

```bash
unset $(env | grep -o '^SLURM_[A-Z_]*'); source $HPC_ENV
cd $RMCDIR/openmc-cf && git pull && cd examples/rmc/campaign/hpc && bash overnight7_slurm.sh
```

| part | question | resources |
|---|---|---|
| analog pincell, U-238 capture by fuel region (`an_n1m_*`, 96 replicas) | is analog's per-region noise independent between regions (variance ≈ 56× the whole), so that RMC's common-mode noise is a regional advantage | 1 node, ≈ 1 h |
| clean snapshots (`clean`, 48 × 100 states) | current-carrying field + 2048 control directions + 256 lines: the basis and pairing tests without the evaluator noise floor | 2 nodes, a few hours |

The summary compares every production-length configuration region by region with analog. Round 8's
packs are included if `hpc_out6` exists when it runs; otherwise rerun `bash round9_summary.sh` after round 8.

Failure check: `cat logs/anreg_*.out | tail -3; grep -h FAILED logs/clean*_*.out`.
Hand-off: `rsync -av bitterroot:/scratch/louimatt3/rmc/hpc_out7/ ~/projects/openmc/rmc/hpc_out7/`.

## 17. Round 10 (18 December): a like-for-like analog reference

```bash
unset $(env | grep -o '^SLURM_[A-Z_]*'); source $HPC_ENV
cd $RMCDIR/openmc-cf && git pull && cd examples/rmc/campaign/hpc && bash overnight8_slurm.sh
```

One node, about an hour: 48 analog replicas with capture by fuel region at 12 runs per node (RMC's load), with
round 9's seeds, then `report_round10.txt` with every production-length configuration's whole-fuel and
per-region U-238 (n,γ) FOM against analog at both loads, each family with its own control table.
`summarize.py`'s "FOM/analog" column still uses the old reference (all-nuclide fuel capture, 6.13×10⁻⁷ at 160 s,
about 3.4× too favorable to analog for U-238 (n,γ)); use round 10's figures instead.
Hand-off: `rsync -av bitterroot:/scratch/louimatt3/rmc/hpc_out8/ ~/projects/openmc/rmc/hpc_out8/`.

## 18. Round 11 (18 December): long rays and per-region capture

```bash
unset $(env | grep -o '^SLURM_[A-Z_]*'); source $HPC_ENV
cd $RMCDIR/openmc-cf && git pull && cd examples/rmc/campaign/hpc && bash overnight9_slurm.sh
```

Nine nodes, about 1–3 h: d12 with 500, 1000 and 2000 long rays per generation (production 250), 36 replicas ×
120 generations each. The lane term (the field's lane flux from the long rays) carries about 45% of every fuel
region's capture variance; the summary splits each configuration's per-region variance into its bank, lane and
add-back parts (`gates/region_parts.py`) and compares regions with analog (round 10's 12-per-node set, so run
round 10 first). Hand-off: `rsync -av bitterroot:/scratch/louimatt3/rmc/hpc_out9/ ~/projects/openmc/rmc/hpc_out9/`.

## 19. Round 12 (19 December): fewer long rays

```bash
unset $(env | grep -o '^SLURM_[A-Z_]*'); source $HPC_ENV
cd $RMCDIR/openmc-cf && git pull && cd examples/rmc/campaign/hpc && bash overnight10_slurm.sh
```

Nine nodes, 36 × 480 each (≈ 2–3 h): `d12P1r120L`, `d12P1r60L` (designed rays + current-carrying field with 120
and 60 long rays per generation; production 250) and `d12r120L` (production field, 120 rays). Round 11 priced a
long ray at ≈ 30 ms per generation, half of each generation's time at 250 rays, while the lane term is ≈ 5% of
the whole-fuel variance with designed rays; fewer rays should raise the whole-fuel FOM and lower the regional one.
The summary gives both, controlled, against round 10's 12-per-node analog.
Hand-off: `rsync -av bitterroot:/scratch/louimatt3/rmc/hpc_out10/ ~/projects/openmc/rmc/hpc_out10/`.

## 20. Round 13 (19 December): the regional ceiling with a frozen lane flux file (Volume III test L1)

```bash
unset $(env | grep -o '^SLURM_[A-Z_]*'); source $HPC_ENV
cd $RMCDIR/openmc-cf && git pull && cd examples/rmc/campaign/hpc && bash overnight11_slurm.sh
```

One node builds 12 independent parts of the current-carrying field's frozen lane flux (500 lane-only blocks of 250
rays each, seeds offset by `--ql-frozen-block0`, ≈ 1–3 h), merged into files A (parts 0–5) and B (6–11) under
`$ROOT/g30/cc_p1/`. Then eight nodes run d12P1L with file A or B at 250 and 90 long rays (18 replicas each, 480
generations); every run also logs its own accumulated lane flux, so frozen and accumulated are compared on the
same particles. Round 12 showed the rays cannot simply be cut; this measures how much of the regional deficit the
shared lane error is. The summary (`gates/frozen_file.py`, `gates/region_compare.py`) gives the within-file FOM
(file counted free), the file's own term from the A–B difference, and the 90-ray whole fuel (model B predicts
≈ 0.75). Rerunning skips the build when both files exist. Hand-off:
`rsync -av bitterroot:/scratch/louimatt3/rmc/hpc_out11/ ~/projects/openmc/rmc/hpc_out11/`.

## 21. Round 14 (19 December): the injection sampler's factorial (Volume III A1, lane frozen)

```bash
unset $(env | grep -o '^SLURM_[A-Z_]*'); source $HPC_ENV
cd $RMCDIR/openmc-cf && git pull && cd examples/rmc/campaign/hpc && bash overnight12_slurm.sh
```

Sixteen nodes, one per cell: d12P1L with round 13's file A, long rays 120/250 × collision sites per energy 8/32 ×
incident energies per ray 4/16 × add-back states 6000/24 000 (`facR<R>s<s>K<K>Z<Z>`), 12 replicas × 480
generations each. Cells with 250 × 16 × 32 sites per generation may take several times production's 2.3 h; the
limit is 24 h. With the lane frozen, the bank term is the whole regional variance and the factorial separates its
sampling stages; `gates/factorial.py` fits the nested-sampling variance and cost models and gives the allocation
(theory: `RMC_Amortization_Theory.md` §2). Needs file A from round 13. Hand-off:
`rsync -av bitterroot:/scratch/louimatt3/rmc/hpc_out12/ ~/projects/openmc/rmc/hpc_out12/`.

## 22. Round 15 (19 December): geometric control lanes (C++ change) and the dead zone

```bash
unset $(env | grep -o '^SLURM_[A-Z_]*'); source $HPC_ENV
cd $RMCDIR/openmc-cf && git pull && cd examples/rmc/campaign/hpc && bash overnight13_slurm.sh
```

This round changes C++ (`forward.cpp`: proxy channels on the long rays' segments; `correction_capi.cpp`: their C API),
so it builds a **second, detached worktree** `$RMCDIR/openmc-gcl` at the pulled commit on a compute node and runs
from there; `openmc-cf`'s library, which round 14 is using, is never rebuilt. The build job ends with a 7-generation
smoke run that must log `gcl_I_gen`; the GCL runs depend on it (`afterok`), so a failed build cancels them (look in
`logs/rmc_gclbuild.out` and `$ROOT/g30/tq/gclsmoke.log`). Runs: `d12P1GL` (72 replicas) and `d12P1r120GL` (36),
d12P1L at 250 / 120 rays with 20 proxy channels (4 cross-section levels × 5 radial source rings) logged per
generation; `d12P1t10L`, `d12P1t20L` (36 each, from openmc-cf) with a dead zone of 10 / 20 optical depths. The
summary applies the control offline (`gates/gcl_control.py`, writing `hpc_*GC.npz`) and compares everything with
analog. Eleven nodes for the runs plus one for the build. Hand-off:
`rsync -av --exclude '*.json' bitterroot:/scratch/louimatt3/rmc/hpc_out13/ ~/projects/openmc/rmc/hpc_out13/`.

## 23. Round 16 (21 December): the geometry file and combined candidates

```bash
unset $(env | grep -o '^SLURM_[A-Z_]*'); source $HPC_ENV
cd $RMCDIR/openmc-cf && git pull && cd examples/rmc/campaign/hpc && bash overnight14_slurm.sh
```

Moves the `openmc-gcl` worktree to the pulled commit (C++: a proxy-only sweep mode), configures it on the submit node
(compute nodes have no internet) and compiles it on a node, with two smoke runs (7 generations with `--gcl`; a
2-block geometry file). Then one node builds the **geometry file** of the 20 proxies, 12 parts × 2000 blocks × 250
proxy-only rays (restart-safe; `logs/r16_gfile_part.sh J` reruns one part), merged into
`$ROOT/g30/cc_p1/gcl_geom.npz`; it depends only on the lattice's mesh and the fixed proxies, so it serves every field,
composition and depletion step. Twelve nodes run the candidates `c16a`–`c16d` (36 replicas each). The summary applies
the control with the file's means (`gates/gcl_control.py --kbar`, packs `*GF.npz`) to round 15's runs and to the
candidates and reports the file's own error term. Hand-off:
`rsync -av --exclude '*.json' bitterroot:/scratch/louimatt3/rmc/hpc_out14/ ~/projects/openmc/rmc/hpc_out14/`.

## 24. Round 17 (24 December): the best candidate, the field's cost, a burned state

```bash
unset $(env | grep -o '^SLURM_[A-Z_]*'); source $HPC_ENV
cd $RMCDIR/openmc-cf && git pull && cd examples/rmc/campaign/hpc && bash overnight15_slurm.sh   # PARTS=1, 2, 3 or any subset
```

Python-only changes since round 16, so the `openmc-gcl` worktree is moved to the pulled commit and keeps its library.
**Part 1** (24 nodes): c16c to 108 replicas and six allocations around it (`gR<R>K<K>s<s>Z<Z>` configurations).
**Part 2** (2 nodes): the whole g30 precompute rebuilt from nothing in `$RMCDIR/fieldcost_boc` with each stage timed
(`r17_field_build.sh`: CE work directory, MG lifts, region relift, RESOLVE, cc, cc_p1, shadow, QOI lanes, then a
7-generation run that builds the constants and the state importance), followed by 12 replicas of c16c on the rebuilt
field. **Part 3** (9 nodes): `depletion/burn.py g30` (analog depletion to 10 MWd/kgHM with the 23-nuclide chain;
nuclides without data in the library are reported and dropped from `node_lib.json`), the field rebuilt and timed at that
composition in `$RMCDIR/fieldnode_g30`, 36 replicas of c16c there (`RMC_ROOT`, `RMC_FUEL_COMP`) and 48 analog replicas
at that composition (`an_n1md10l12_*`). `local_env.sh` now honours `RMC_ROOT` (another work area). Hand-off:
`rsync -av --exclude '*.json' bitterroot:/scratch/louimatt3/rmc/hpc_out15/ ~/projects/openmc/rmc/hpc_out15/`.

## 25. Round 19 (25 December): the bank scan and the depletion responses

```bash
unset $(env | grep -o '^SLURM_[A-Z_]*'); source $HPC_ENV
cd $RMCDIR/openmc-cf && git pull && cd examples/rmc/campaign/hpc && bash overnight17_slurm.sh     # PARTS=a or b
```

Python only (reuses the `openmc-gcl` build). **(a)** c16c with 2× and 4× the bank and difference samples, with
production's table and with the 50/50 table (`c18shapeB200`, `c18shapeB400`, `c18mixB200`, `c18mixB400`, 36 replicas
each, 12 nodes; the 4× cells take longer, limit 36 h). **(b)** At round 17's 10 MWd/kgHM node: `c19r` (c16c with
`RMC_RESPONSES` = U-235, U-238, Pu-239, Pu-240, Pu-241 fission/absorption, Xe-135, Sm-149, flux) logging the multigroup
lane integrals for the control lanes, 36 replicas, and 48 analog replicas with the same responses
(`analog_supercell.py --responses`, files `an_n1md10r12_*`). The summary gives the bank scan's FOMs and, per response,
the controlled lane variance, the mean against analog and the FOM (`gates/gcl_responses.py`). Hand-off:
`rsync -av --exclude '*.json' bitterroot:/scratch/louimatt3/rmc/hpc_out17/ ~/projects/openmc/rmc/hpc_out17/`.
