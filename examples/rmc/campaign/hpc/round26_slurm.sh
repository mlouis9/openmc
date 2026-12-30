#!/bin/bash
# Round 26 (Slurm), a short follow-up to round 25: the third device for pin totals, snapshot lanes for the responses'
# low part (snapshot_lanes.py), and the analog reference that the U-238 fission question needs. Needs round 25's
# table $CAMPAIGN g30/bal/law.npz for part B (its build job writes it first). Results in $RMCDIR/hpc_out26/report_round26.txt.
#   A  graphite pin: the lanes alone (n_s) and with the free balancing (bh_s), 36 replicas each
#   B  all three devices together, the residual's reduction emulated (bhi_r30_Z3_B30_s, an oracle: a variance, not a result)
#   C  the depletion node with twelve responses, bh_s
#   D  water under the evaluable laws, bh_s
#   E  240 analog replicas at the node with the same responses (one node, about two hours)
#   PARTS=ABCDE bash round26_slurm.sh
set -e
: "${HPC_PROJECT:?}"; : "${HPC_ENV:?}"; : "${RMCDIR:?}"
here=$(cd "$(dirname "$0")" && pwd)
part=""; [ -n "$HPC_PARTITION" ] && part="--partition $HPC_PARTITION"
PARTS=${PARTS:-ABCDE}
O=$RMCDIR/hpc_out26; mkdir -p $here/logs $O
CF=$RMCDIR/openmc-cf; GW=$RMCDIR/openmc-snap
sha=$(git -C $CF rev-parse HEAD)
if [ -d $GW ]; then git -C $GW checkout -q -f --detach $sha; else git -C $CF worktree add --detach $GW $sha; fi
echo "openmc-snap at $(git -C $GW log --oneline -1)"
ver=$(git -C $CF describe --tags --abbrev=0 2>/dev/null || echo v0.15.0)
printf 'commit: %s\nnode: %s\ndescribe-name: %s\n' $sha $sha $ver > $GW/.git_archival.txt
gitexe=$(command -v git)
( source $HPC_ENV; cd $GW && cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo -DOPENMC_USE_OPENMP=off -DOPENMC_USE_MPI=off \
    -DHDF5_ROOT=$CONDA_PREFIX -DCMAKE_PREFIX_PATH=$CONDA_PREFIX -DCMAKE_CXX_COMPILER=${CXX:-g++} -DCMAKE_C_COMPILER=${CC:-gcc} \
    -DGIT_EXECUTABLE=$gitexe > $here/logs/rmc_r26configure.out 2>&1 ) \
  || { echo "configure failed: see $here/logs/rmc_r26configure.out"; exit 1; }
H=$GW/examples/rmc/campaign/hpc; RC=$GW/examples/rmc/campaign/run_campaign.sh
CLEAN="unset WT RMCDIR CAMPAIGN THEORY ROOT RMC_ROOT RMC_FUEL_COMP RMC_RESPONSES RMC_RESP_MIX RMC_ROW_CHECK BPP ACT RMC_XS RMC_PHYSICS RMC_LAT RMC_MODERATOR RMC_PITCH RMC_MESH_N RMC_CELL_REBAL RMC_CELL_REBAL_MODE RMC_CELLS CELL_LOG SCOPE_EXTRA RMC_VALUE_LAB RMC_SNAP_TOL AN_TAG AN_EXTRA AN_OUTD AN_SEED0"
common="--nodes 1 --exclusive --mem 0 --wckey $HPC_PROJECT $part"
sub() { local d=""; [ -n "$3" ] && d="--dependency $3"
  sbatch --parsable $d $common --time $2 --job-name $1 --output $here/logs/$1.out --wrap "$4"; }
FN=$RMCDIR/fieldnode_g30; DEP=$RMCDIR/dep_g30; WXS=$RMCDIR/hpc_out23/xs_water_simple.xml; WR=$RMCDIR/scope_ws/vwork
RESP="U235:f,U235:a,U238:f,U238:a,Pu239:f,Pu239:a,Pu240:a,Pu241:f,Pu241:a,Xe135:a,Sm149:a,flux"
NODE="export RMC_ROOT=$FN/vwork RMC_FUEL_COMP=$DEP/node_lib.json RMC_RESPONSES=$RESP OMP_NUM_THREADS=1"
WATER="export RMC_ROOT=$WR RMC_LAT=water RMC_PHYSICS=simple RMC_XS=$WXS OMP_NUM_THREADS=1"
haveW=""; [ -f $WR/water/cc_p1/q1_sub.npz ] && [ -f $WXS ] && haveW=1
# one short run per statepoint builds its lanes and checks the difference term
smoke() { echo "L=\$ROOT/$1; mkdir -p \$L/snap; rm -f \$L/snap/snap.npz \$L/tq/r26sm$2.json
  bash production/run_lat.sh r26sm$2 --seed-base 98$3 --qoi-capture U238 --qoi-alloc 8 256 --const-fixed \$L/const_fixed_u238$4.json \
    --qoi-lanes \$L/r2 \$L/vr2/u_resolve_lanes.npz --qoi-lanes-primary --qoi-snap \$L/snap/snap.npz --field-p1-ff 20000 --run-name r26sm$2 \
    --lr-lhs 12 --lr-rays 60 --lr-K 12 --lr-sites 24 --hybrid 16 1 3000 16 --field-p1 \$L/cc_p1/q1_sub.npz --lr-fcur \$L/cc_p1/control_J.npy --gcl \
    --inactive 3 --active 4 --balance-reset 2 --balance comb,child --balance-bins 24
  test -f \$L/tq/r26sm$2.json; test -f \$L/snap/snap.npz
  echo \"-- $2\" >> $O/snap_build.txt; grep 'snapshot lanes' \$L/tq/r26sm$2.log >> $O/snap_build.txt"; }
ws=""; [ -n "$haveW" ] && ws="( $WATER; source campaign/local_env.sh; $(smoke water water 3 '') )"
jb=$(sub rmc_r26build 03:00:00 "" "
  set -e; source $HPC_ENV; $CLEAN; export OMP_NUM_THREADS=1; cd $GW
  cmake --build build -j24
  test -f openmc/lib/libopenmc.so
  cd examples/rmc; : > $O/snap_build.txt
  ( source campaign/local_env.sh; $(smoke g30 g30 1 '') )
  ( $NODE; source campaign/local_env.sh; $(smoke g30 node 2 _resp) )
  $ws
  echo 'build and round 26 smoke ok'")
echo "build + lanes + smoke: job $jb"
ids=""
add() { ids="$ids:$1"; }
reps() { local i j; for ((i = 1; i <= $4; i += 12)); do
    j=$(sub ${1}_$i $3:00:00 "$2" "source $HPC_ENV; $CLEAN; export OMP_NUM_THREADS=1; $5; $6 $i $((i + 11)) 12"); add $j; done; }
if [[ $PARTS == *A* ]]; then
  reps rmc_r26n "afterok:$jb" 08 36 true "bash $RC c25_n_s"
  reps rmc_r26bh "afterok:$jb" 08 36 true "bash $RC c25_bh_s"
  echo "A lanes, lanes and balancing: submitted"
fi
if [[ $PARTS == *B* ]]; then
  L=$( ( source $HPC_ENV; $CLEAN; source $GW/examples/rmc/campaign/local_env.sh; echo $ROOT ) )/g30/bal/law.npz
  if [ -f $L ]; then reps rmc_r26all "afterok:$jb" 08 36 true "bash $RC c25_bhi_r30_Z3_B30_s"; echo "B all three devices: submitted"
  else echo "B: SKIPPED, $L is not there yet (round 25's build job writes it). Submit later with PARTS=B"; fi
fi
if [[ $PARTS == *C* ]]; then
  reps rmc_r26node "afterok:$jb" 24 36 "$NODE" "bash $RC c25_bh_s"
  echo "C depletion node: submitted"
fi
if [[ $PARTS == *D* ]]; then
  if [ -n "$haveW" ]; then reps rmc_r26ws "afterok:$jb" 12 24 "$WATER" "bash $H/scope_runs.sh bal_bh_s"; echo "D water: submitted"
  else echo "D water: SKIPPED (round 23's water field is missing)"; fi
fi
if [[ $PARTS == *E* ]]; then
  j=$(sub rmc_r26an 12:00:00 "afterok:$jb" "source $HPC_ENV; $CLEAN; export RMC_FUEL_COMP=$DEP/node_lib.json RMC_RESPONSES=$RESP \
      AN_TAG=r26 AN_EXTRA=--responses AN_OUTD=$O/analog_node AN_SEED0=1730000; bash $H/analog_supercells.sh 1 1 240 24 --mesh"); add $j
  echo "E analog at the node: submitted"
fi
j=$(sbatch --parsable --dependency afterany$ids --nodes 1 --ntasks 1 --cpus-per-task 4 --mem 96G \
    --wckey $HPC_PROJECT $part --time 03:00:00 --job-name rmc_r26sum --output $here/logs/r26sum_%j.out \
    --wrap "source $HPC_ENV; $CLEAN; bash $H/round26_summary.sh")
echo "summary: job $j (runs after the others)"
