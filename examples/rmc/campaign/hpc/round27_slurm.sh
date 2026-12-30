#!/bin/bash
# Round 27 (Slurm): the bias, and the injection's balancing that round 25 lost. Results in $RMCDIR/hpc_out27/report_round27.txt.
#   A  graphite pin: the field with four energy sub-bins and snapshot lanes (n_s_d, 108 replicas), with its own constants
#      from 12 blocks of 2000 samples, against round 26's 36 replicas of n_s (the production field, same options).
#      Predicted: U-238 capture +0.021 %, k -9 pcm
#   B  the depletion node with twelve responses, bh_s_d (72 replicas), against round 26's bh_s and analog replicas
#   C  the one-generation identity (gates/identity_gate.py) at the node, on both fields: one node each
#   D  the last lines of round 25's failed jobs (c24cr, c24crE), collected into the report
#   E  every balancing device with the snapshot lanes on the real field, bhj_s: 48 replicas at the graphite pin, 48 at the
#      node, with round 25's laws (law30.npz). bhj failed there because those laws hold no net
#      loss of the bank (nan), which balance.py multiplied by zero; fixed. Predicted: whole-fuel variance 0.3 of production
#   PARTS=ABCDE bash round27_slurm.sh        IGP=32 (processes of the identity job on the production field, about 5 GB
#   each; three quarters of it on the finer field, about 8 GB each)
set -e
: "${HPC_PROJECT:?}"; : "${HPC_ENV:?}"; : "${RMCDIR:?}"
here=$(cd "$(dirname "$0")" && pwd)
part=""; [ -n "$HPC_PARTITION" ] && part="--partition $HPC_PARTITION"
PARTS=${PARTS:-ABCDE}; IGP=${IGP:-32}
O=$RMCDIR/hpc_out27; mkdir -p $here/logs $O/const $O/identity
CF=$RMCDIR/openmc-cf; GW=$RMCDIR/openmc-r27
sha=$(git -C $CF rev-parse HEAD)
if [ -d $GW ]; then git -C $GW checkout -q -f --detach $sha; else git -C $CF worktree add --detach $GW $sha; fi
echo "openmc-r27 at $(git -C $GW log --oneline -1)"
ver=$(git -C $CF describe --tags --abbrev=0 2>/dev/null || echo v0.15.0)
printf 'commit: %s\nnode: %s\ndescribe-name: %s\n' $sha $sha $ver > $GW/.git_archival.txt
gitexe=$(command -v git)
( source $HPC_ENV; cd $GW && cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo -DOPENMC_USE_OPENMP=off -DOPENMC_USE_MPI=off \
    -DHDF5_ROOT=$CONDA_PREFIX -DCMAKE_PREFIX_PATH=$CONDA_PREFIX -DCMAKE_CXX_COMPILER=${CXX:-g++} -DCMAKE_C_COMPILER=${CC:-gcc} \
    -DGIT_EXECUTABLE=$gitexe > $here/logs/rmc_r27configure.out 2>&1 ) \
  || { echo "configure failed: see $here/logs/rmc_r27configure.out"; exit 1; }
H=$GW/examples/rmc/campaign/hpc; RC=$GW/examples/rmc/campaign/run_campaign.sh
CLEAN="unset WT RMCDIR CAMPAIGN THEORY ROOT RMC_ROOT RMC_FUEL_COMP RMC_RESPONSES RMC_RESP_MIX RMC_ROW_CHECK BPP ACT RMC_XS RMC_PHYSICS RMC_LAT RMC_MODERATOR RMC_PITCH RMC_MESH_N RMC_CELL_REBAL RMC_CELL_REBAL_MODE RMC_CELLS CELL_LOG SCOPE_EXTRA RMC_VALUE_LAB RMC_SNAP_TOL RMC_LAB IG IG_FIELD AN_TAG AN_EXTRA AN_OUTD AN_SEED0"
common="--nodes 1 --exclusive --mem 0 --wckey $HPC_PROJECT $part"
sub() { local d=""; [ -n "$3" ] && d="--dependency $3"
  sbatch --parsable $d $common --time $2 --job-name $1 --output $here/logs/$1.out --wrap "$4"; }
FN=$RMCDIR/fieldnode_g30; DEP=$RMCDIR/dep_g30
RESP="U235:f,U235:a,U238:f,U238:a,Pu239:f,Pu239:a,Pu240:a,Pu241:f,Pu241:a,Xe135:a,Sm149:a,flux"
NODE="export RMC_ROOT=$FN/vwork RMC_FUEL_COMP=$DEP/node_lib.json RMC_RESPONSES=$RESP OMP_NUM_THREADS=1"
# D first: it needs no job
{ for c in r25cr r25crE r25bhj r25nodej r25wsj; do
    for f in $(ls $here/logs/rmc_${c}_*.out 2>/dev/null | head -1); do echo "== $f"; tail -n 12 $f; done
  done
  for r in $RMCDIR/rmc_local_campaign/vwork/g30 $FN/vwork/g30 $RMCDIR/scope_ws/vwork/water; do
    for c in c25_bhjc1 c24crc1 c24crEc1 water_bal_bhjc1; do [ -f $r/tq/$c.log ] && { echo "== $r/tq/$c.log"; tail -n 12 $r/tq/$c.log; }; done
  done; } > $O/r25_failures.txt 2>&1 || true
echo "D: $(grep -c '^==' $O/r25_failures.txt) logs of round 25's failures collected"
# the finer field, its lanes, cone table and a short run, per work area
prep() { echo "bash campaign/hpc/sub4_field.sh | tee -a $O/field.txt
  rm -f \$ROOT/g30/snap/snap4.npz \$ROOT/g30/tq/r27sm$1.json
  source campaign/bal_config.sh; bal_parse n_s_d \$ROOT/g30
  bash production/run_lat.sh r27sm$1 --seed-base 97$2 --qoi-capture U238 --qoi-alloc 8 256 --qoi-lanes \$ROOT/g30/r2 \$ROOT/g30/vr2/u_resolve_lanes.npz \
    --qoi-lanes-primary --run-name r27sm$1 --lr-lhs 12 --lr-rays 60 --lr-K 12 --lr-sites 24 --hybrid 16 1 3000 16 --gcl \$BALX \
    --const-fixed $O/const/smoke_$1.json --const-fixed-samples 20 --inactive 3 --active 4 --balance-reset 2
  test -f \$ROOT/g30/tq/r27sm$1.json; test -f \$ROOT/g30/snap/snap4.npz; grep 'snapshot lanes:' \$ROOT/g30/tq/r27sm$1.log >> $O/field.txt"; }
jb=$(sub rmc_r27build 03:00:00 "" "
  set -e; source $HPC_ENV; $CLEAN; export OMP_NUM_THREADS=1; cd $GW
  cmake --build build -j24
  test -f openmc/lib/libopenmc.so
  cd examples/rmc; : > $O/field.txt
  ( source campaign/local_env.sh; $(prep g30 1) )
  ( $NODE; source campaign/local_env.sh; $(prep node 2) )
  echo 'build and round 27 smoke ok'")
echo "build + finer field + smoke: job $jb"
# the finer field's constants: 12 blocks of 2000 samples each, merged into the file the runs read
constants() { echo "bash campaign/hpc/round27_const.sh $1 12 2000 $O/const"; }
jcA=$(sub rmc_r27constA 08:00:00 "afterok:$jb" "set -e; source $HPC_ENV; $CLEAN; export OMP_NUM_THREADS=1; cd $GW/examples/rmc; $(constants g30)")
jcB=$(sub rmc_r27constB 08:00:00 "afterok:$jb" "set -e; source $HPC_ENV; $CLEAN; $NODE; cd $GW/examples/rmc; $(constants node)")
echo "constants: jobs $jcA $jcB"
ids=":$jcA:$jcB"
add() { ids="$ids:$1"; }
reps() { local i j; for ((i = 1; i <= $4; i += 12)); do
    j=$(sub ${1}_$i $3:00:00 "$2" "source $HPC_ENV; $CLEAN; export OMP_NUM_THREADS=1; $5; $6 $i $((i + 11)) 12"); add $j; done; }
if [[ $PARTS == *A* ]]; then reps rmc_r27d "afterok:$jcA" 08 108 true "bash $RC c25_n_s_d"; echo "A finer field, graphite pin: submitted"; fi
if [[ $PARTS == *B* ]]; then reps rmc_r27node "afterok:$jcB" 24 72 "$NODE" "bash $RC c25_bh_s_d"; echo "B finer field, depletion node: submitted"; fi
if [[ $PARTS == *E* ]]; then
  VW=$RMCDIR/rmc_local_campaign/vwork/g30
  for f in $VW/bal/law30.npz $FN/vwork/g30/bal/law30.npz; do [ -f $f ] || echo "missing $f (round 25): part E needs it"; done
  [ -f $VW/bal/law30.npz ] && reps rmc_r27bhj "afterok:$jb" 08 48 true "bash $RC c25_bhj_s"
  [ -f $FN/vwork/g30/bal/law30.npz ] && reps rmc_r27nodej "afterok:$jb" 24 48 "$NODE" "bash $RC c25_bhj_s"
  echo "E every balancing device with the lanes: submitted"
fi
if [[ $PARTS == *C* ]]; then
  for v in s s_d; do
    np=$IGP; dep=$jb; [ $v = s_d ] && { np=$((IGP * 3 / 4)); dep=$jcB; }
    j=$(sub rmc_r27id_$v 14:00:00 "afterok:$dep" "source $HPC_ENV; $CLEAN; $NODE; cd $GW/examples/rmc; bash campaign/hpc/identity_runs.sh $v $np 500 60000 40000 $O/identity"); add $j
  done; echo "C identity, two fields: submitted"
fi
j=$(sbatch --parsable --dependency afterany$ids --nodes 1 --ntasks 1 --cpus-per-task 4 --mem 96G \
    --wckey $HPC_PROJECT $part --time 03:00:00 --job-name rmc_r27sum --output $here/logs/r27sum_%j.out \
    --wrap "source $HPC_ENV; $CLEAN; bash $H/round27_summary.sh")
echo "summary: job $j (runs after the others)"
