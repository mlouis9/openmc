#!/bin/bash
# Round 28 (Slurm): a real field in place of the scaled residual. Results in $RMCDIR/hpc_out28/report_round28.txt.
# The graphite pin's field from a converged solution (snapfield/march.py: one pass down in energy, no upscatter) with exact first and
# second moments of the emission at every energy, four energy sub-bins and 1024 directions for the lattice control's mean.
# Local measurement: injected weight 0.25 against production's 0.38 (64 lines per state; floor 0.19).
#   A  the field, its lanes, cone table and constants (12 blocks of 2000 samples; again with responses for part C)
#   B  n_s_m (36): only the field changes against round 26's n_s; bh_Z6_M64_s_m (48): 6000 states of 64 lines, from which the
#      injection's law is fitted; bhj_Z6_M64_s_m (48) and bhj_Z3_M64_B50_s_m (36): every device together, no oracle
#      Predicted against production, whole fuel: 0.1-0.25 for bhj, at about twice the time per generation. This is a test that
#      the variance follows the injected weight of a real field, not a speedup: the evaluator's sampled control mean costs what
#      the smaller residual saves (reports/RMC_Pin_Totals_Report.tex, Section 8)
#   C  the one-generation identity on this field with five responses (the second moment was wired wrongly until this round:
#      cone.cpp left it out of the state term and of the first flights, so round 7's "adds nothing" is withdrawn)
#   PARTS=BC bash round28_slurm.sh        IGP=20 (processes of the identity job, about 10 GB each)
set -e
: "${HPC_PROJECT:?}"; : "${HPC_ENV:?}"; : "${RMCDIR:?}"
here=$(cd "$(dirname "$0")" && pwd)
part=""; [ -n "$HPC_PARTITION" ] && part="--partition $HPC_PARTITION"
PARTS=${PARTS:-BC}; IGP=${IGP:-20}
O=$RMCDIR/hpc_out28; mkdir -p $here/logs $O/const $O/identity $O/law
CF=$RMCDIR/openmc-cf; GW=$RMCDIR/openmc-r28
sha=$(git -C $CF rev-parse HEAD)
if [ -d $GW ]; then git -C $GW checkout -q -f --detach $sha; else git -C $CF worktree add --detach $GW $sha; fi
echo "openmc-r28 at $(git -C $GW log --oneline -1)"
ver=$(git -C $CF describe --tags --abbrev=0 2>/dev/null || echo v0.15.0)
printf 'commit: %s\nnode: %s\ndescribe-name: %s\n' $sha $sha $ver > $GW/.git_archival.txt
gitexe=$(command -v git)
( source $HPC_ENV; cd $GW && cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo -DOPENMC_USE_OPENMP=off -DOPENMC_USE_MPI=off \
    -DHDF5_ROOT=$CONDA_PREFIX -DCMAKE_PREFIX_PATH=$CONDA_PREFIX -DCMAKE_CXX_COMPILER=${CXX:-g++} -DCMAKE_C_COMPILER=${CC:-gcc} \
    -DGIT_EXECUTABLE=$gitexe > $here/logs/rmc_r28configure.out 2>&1 ) \
  || { echo "configure failed: see $here/logs/rmc_r28configure.out"; exit 1; }
H=$GW/examples/rmc/campaign/hpc; RC=$GW/examples/rmc/campaign/run_campaign.sh
CLEAN="unset WT RMCDIR CAMPAIGN THEORY ROOT RMC_ROOT RMC_FUEL_COMP RMC_RESPONSES RMC_RESP_MIX RMC_ROW_CHECK BPP ACT RMC_XS RMC_PHYSICS RMC_LAT RMC_MODERATOR RMC_PITCH RMC_MESH_N RMC_CELL_REBAL RMC_CELL_REBAL_MODE RMC_CELLS CELL_LOG SCOPE_EXTRA RMC_VALUE_LAB RMC_SNAP_TOL RMC_LAB IG IG_FIELD IG_DUMP AN_TAG AN_EXTRA AN_OUTD AN_SEED0"
common="--nodes 1 --exclusive --mem 0 --wckey $HPC_PROJECT $part"
sub() { local d=""; [ -n "$3" ] && d="--dependency $3"
  sbatch --parsable $d $common --time $2 --job-name $1 --output $here/logs/$1.out --wrap "$4"; }
RESP="U235:f,U235:a,U238:f,U238:a,flux"
jb=$(sub rmc_r28build 04:00:00 "" "
  set -e; source $HPC_ENV; $CLEAN; cd $GW
  cmake --build build -j24
  test -f openmc/lib/libopenmc.so
  cd examples/rmc; source campaign/local_env.sh
  OMP_NUM_THREADS=24 bash campaign/hpc/march_field.sh | tee $O/field.txt
  export OMP_NUM_THREADS=1
  rm -f \$ROOT/g30/snap/snap_m.npz \$ROOT/g30/tq/r28sm.json
  source campaign/bal_config.sh; bal_parse n_s_m \$ROOT/g30
  bash production/run_g30.sh r28sm --seed-base 973 --qoi-capture U238 --qoi-alloc 8 256 --qoi-lanes \$ROOT/g30/r2 \$ROOT/g30/vr2/u_resolve_lanes.npz \
    --qoi-lanes-primary --run-name r28sm --lr-lhs 12 --lr-rays 60 --lr-K 12 --lr-sites 24 --hybrid 16 1 3000 16 --gcl \$BALX \
    --const-fixed $O/const/smoke.json --const-fixed-samples 20 --inactive 3 --active 4 --balance-reset 2
  test -f \$ROOT/g30/tq/r28sm.json; test -f \$ROOT/g30/snap/snap_m.npz; grep 'snapshot lanes:' \$ROOT/g30/tq/r28sm.log >> $O/field.txt
  echo 'build, field and round 28 smoke ok'")
echo "build + field + smoke: job $jb"
jc=$(sub rmc_r28const 08:00:00 "afterok:$jb" "set -e; source $HPC_ENV; $CLEAN; export OMP_NUM_THREADS=1; cd $GW/examples/rmc; bash campaign/hpc/round27_const.sh g30m 12 2000 $O/const m")
ids=":$jc"; echo "constants: job $jc"
add() { ids="$ids:$1"; }
reps() { LAST=""; local i j; for ((i = 1; i <= $4; i += 12)); do
    j=$(sub ${1}_$i $3:00:00 "$2" "source $HPC_ENV; $CLEAN; export OMP_NUM_THREADS=1; $5; $6 $i $((i + 11)) 12"); add $j; LAST="$LAST:$j"; done; }
if [[ $PARTS == *B* ]]; then
  reps rmc_r28n "afterok:$jc" 12 36 true "bash $RC c25_n_s_m"
  reps rmc_r28bh "afterok:$jc" 12 48 "export RMC_CELLS=bands" "bash $RC c25_bh_Z6_M64_s_m"
  jl=$(sub rmc_r28law 01:00:00 "afterok$LAST" "set -e; source $HPC_ENV; $CLEAN; cd $GW/examples/rmc; source campaign/local_env.sh; mkdir -p \$ROOT/g30/bal
    \$PYTHON campaign/hpc/summarize.py \$ROOT/g30/tq $O/law c25_bh_Z6_M64_s_m
    CONST=\$ROOT/g30/const_ccm4.json P1JSON=\$ROOT/g30/tq/c25_bh_Z6_M64_s_mc1.json RMC_CELLS=bands \$PYTHON gates/balance_law.py \$ROOT/g30/bal/law30_m.npz \
      $O/law/hpc_c25_bh_Z6_M64_s_m.npz > $O/law30_m.txt"); add $jl
  reps rmc_r28bhj "afterok:$jl" 12 48 true "bash $RC c25_bhj_Z6_M64_s_m"
  reps rmc_r28bhjs "afterok:$jl" 12 36 true "bash $RC c25_bhj_Z3_M64_B50_s_m"
  echo "B production on the new field: submitted"
fi
if [[ $PARTS == *C* ]]; then
  jr=$(sub rmc_r28constR 08:00:00 "afterok:$jb" "set -e; source $HPC_ENV; $CLEAN; export OMP_NUM_THREADS=1 RMC_RESPONSES=$RESP; cd $GW/examples/rmc; bash campaign/hpc/round27_const.sh g30mr 12 2000 $O/const m"); add $jr
  j=$(sub rmc_r28id 14:00:00 "afterok:$jr" "source $HPC_ENV; $CLEAN; export OMP_NUM_THREADS=1 RMC_RESPONSES=$RESP; cd $GW/examples/rmc; bash campaign/hpc/identity_runs.sh s_m $IGP 400 60000 40000 $O/identity"); add $j
  echo "C identity on the new field: submitted"
fi
j=$(sbatch --parsable --dependency afterany$ids --nodes 1 --ntasks 1 --cpus-per-task 4 --mem 96G \
    --wckey $HPC_PROJECT $part --time 03:00:00 --job-name rmc_r28sum --output $here/logs/r28sum_%j.out \
    --wrap "source $HPC_ENV; $CLEAN; bash $H/round28_summary.sh")
echo "summary: job $j (runs after the others)"
