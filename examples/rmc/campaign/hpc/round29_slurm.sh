#!/bin/bash
# Round 29 (Slurm): every balancing device on the unbiased field (four sub-bins), with a law that needs no replicas.
# Results in $RMCDIR/hpc_out29/report_round29.txt.
#   L  the balancing law and the field's constants from sweeps (snapfield/first_flight.py, campaign/hpc/sweep_law.sh): against
#      round 25's replica law of the production field, graphite pin and node, and against round 27's sampled constants
#   A  graphite pin, bhj_s_d (96 replicas). Predicted: capture and k of round 27's n_s_d within 0.005 % and 3 pcm, figure of merit of bhj_s
#      (4.6 for the pin total, 3.4 for the median region)
#   B  the depletion node with twelve responses, bhj_s_d (72). Predicted: bhj_s's figures of merit, no offset of U-238 fission
#   C  allocation at the graphite pin: bhj_Z6_B50_s_d and bhj_Z4_B30_s_d (48 each)
#   D  water with its own four-sub-bin field, law and constants from sweeps: n_s_d and bhj_s_d (36 each)
#   PARTS=LABCD bash round29_slurm.sh        (L is needed by the others)       LT=48 threads of the sweeps
set -e
: "${HPC_PROJECT:?}"; : "${HPC_ENV:?}"; : "${RMCDIR:?}"
here=$(cd "$(dirname "$0")" && pwd)
part=""; [ -n "$HPC_PARTITION" ] && part="--partition $HPC_PARTITION"
PARTS=${PARTS:-LABCD}; LT=${LT:-48}
O=$RMCDIR/hpc_out29; mkdir -p $here/logs $O/law
CF=$RMCDIR/openmc-cf; GW=$RMCDIR/openmc-r29
sha=$(git -C $CF rev-parse HEAD)
if [ -d $GW ]; then git -C $GW checkout -q -f --detach $sha; else git -C $CF worktree add --detach $GW $sha; fi
echo "openmc-r29 at $(git -C $GW log --oneline -1)"
ver=$(git -C $CF describe --tags --abbrev=0 2>/dev/null || echo v0.15.0)
printf 'commit: %s\nnode: %s\ndescribe-name: %s\n' $sha $sha $ver > $GW/.git_archival.txt
gitexe=$(command -v git)
( source $HPC_ENV; cd $GW && cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo -DOPENMC_USE_OPENMP=off -DOPENMC_USE_MPI=off \
    -DHDF5_ROOT=$CONDA_PREFIX -DCMAKE_PREFIX_PATH=$CONDA_PREFIX -DCMAKE_CXX_COMPILER=${CXX:-g++} -DCMAKE_C_COMPILER=${CC:-gcc} \
    -DGIT_EXECUTABLE=$gitexe > $here/logs/rmc_r29configure.out 2>&1 ) \
  || { echo "configure failed: see $here/logs/rmc_r29configure.out"; exit 1; }
H=$GW/examples/rmc/campaign/hpc; RC=$GW/examples/rmc/campaign/run_campaign.sh
CLEAN="unset WT RMCDIR CAMPAIGN THEORY ROOT RMC_ROOT RMC_FUEL_COMP RMC_RESPONSES RMC_RESP_MIX RMC_ROW_CHECK BPP ACT RMC_XS RMC_PHYSICS RMC_LAT RMC_MODERATOR RMC_PITCH RMC_MESH_N RMC_CELL_REBAL RMC_CELL_REBAL_MODE RMC_CELLS CELL_LOG SCOPE_EXTRA RMC_VALUE_LAB RMC_SNAP_TOL RMC_LAB IG IG_FIELD BAL_LAW CONE_LAW CONE_SAMPLES FF_ARGS"
common="--nodes 1 --exclusive --mem 0 --wckey $HPC_PROJECT $part"
sub() { local d=""; [ -n "$3" ] && d="--dependency $3"
  sbatch --parsable $d $common --time $2 --job-name $1 --output $here/logs/$1.out --wrap "$4"; }
VW=$RMCDIR/rmc_local_campaign/vwork/g30; FN=$RMCDIR/fieldnode_g30; DEP=$RMCDIR/dep_g30; WXS=$RMCDIR/hpc_out23/xs_water_simple.xml; WR=$RMCDIR/scope_ws/vwork
RESP="U235:f,U235:a,U238:f,U238:a,Pu239:f,Pu239:a,Pu240:a,Pu241:f,Pu241:a,Xe135:a,Sm149:a,flux"
NODE="export RMC_ROOT=$FN/vwork RMC_FUEL_COMP=$DEP/node_lib.json RMC_RESPONSES=$RESP OMP_NUM_THREADS=1"
WATER="export RMC_ROOT=$WR RMC_LAT=water RMC_PHYSICS=simple RMC_XS=$WXS OMP_NUM_THREADS=1"
for f in $VW/cc4/q1_sub.npz $VW/snap/snap4.npz $VW/const_cc4.json $FN/vwork/g30/cc4/q1_sub.npz $FN/vwork/g30/const_cc4_resp.json; do
  [ -f $f ] || { echo "missing $f (round 27)"; exit 1; }; done
haveW=""; [ -f $WR/water/cc_p1/q1_sub.npz ] && [ -f $WXS ] && haveW=1
[[ $PARTS == *D* ]] && [ -z "$haveW" ] && echo "D water: SKIPPED (round 23's water field is missing)"
jb=$(sub rmc_r29build 02:00:00 "" "
  set -e; source $HPC_ENV; $CLEAN; export OMP_NUM_THREADS=1; cd $GW
  cmake --build build -j24
  test -f openmc/lib/libopenmc.so
  echo 'build ok'")
echo "build: job $jb"
ids=":$jb"; add() { ids="$ids:$1"; }
# the sweeps' file per work area; the production field's law and the sampled constants are compared in the logs
law() { echo "set -e; source $HPC_ENV; $CLEAN; $1; export OMP_NUM_THREADS=$LT; cd $GW/examples/rmc; $2"; }
jl=$(sub rmc_r29lawA 06:00:00 "afterok:$jb" "$(law true "rm -f $VW/bal/law30_d.npz
  bash campaign/hpc/sweep_law.sh d 8 $RMCDIR/hpc_out27/const/g30_[0-9]*.json 2>&1 | tee $O/law/g30_d.txt; test -f $VW/bal/law30_d.npz
  FF_ARGS='--compare $VW/bal/law30.npz' bash campaign/hpc/sweep_law.sh p 8 2>&1 | tee $O/law/g30_p.txt")"); add $jl
jn=$(sub rmc_r29lawB 06:00:00 "afterok:$jb" "$(law "$NODE" "rm -f $FN/vwork/g30/bal/law30_d.npz
  bash campaign/hpc/sweep_law.sh d 8 $RMCDIR/hpc_out27/const/node_[0-9]*.json 2>&1 | tee $O/law/node_d.txt; test -f $FN/vwork/g30/bal/law30_d.npz
  FF_ARGS='--compare $FN/vwork/g30/bal/law30.npz' bash campaign/hpc/sweep_law.sh p 8 2>&1 | tee $O/law/node_p.txt")"); add $jn
echo "laws from sweeps: jobs $jl $jn"
reps() { local i j; for ((i = 1; i <= $4; i += 12)); do
    j=$(sub ${1}_$i $3:00:00 "$2" "source $HPC_ENV; $CLEAN; export OMP_NUM_THREADS=1; $5; $6 $i $((i + 11)) 12"); add $j; done; }
if [[ $PARTS == *A* ]]; then reps rmc_r29a "afterok:$jl" 08 96 true "bash $RC c25_bhj_s_d"; echo "A graphite pin: submitted"; fi
if [[ $PARTS == *B* ]]; then reps rmc_r29b "afterok:$jn" 24 72 "$NODE" "bash $RC c25_bhj_s_d"; echo "B depletion node: submitted"; fi
if [[ $PARTS == *C* ]]; then
  reps rmc_r29c1 "afterok:$jl" 06 48 true "bash $RC c25_bhj_Z6_B50_s_d"; reps rmc_r29c2 "afterok:$jl" 06 48 true "bash $RC c25_bhj_Z4_B30_s_d"; echo "C allocation: submitted"; fi
if [[ $PARTS == *D* ]] && [ -n "$haveW" ]; then
  jw=$(sub rmc_r29lawW 08:00:00 "afterok:$jb" "$(law "$WATER" "bash campaign/hpc/sub4_field.sh; rm -f $WR/water/bal/law30_d.npz
    bash campaign/hpc/sweep_law.sh d 8 2>&1 | tee $O/law/water_d.txt; test -f $WR/water/bal/law30_d.npz; test -f $WR/water/const_cc4.json; test -f $WR/water/snap/snap4.npz")"); add $jw
  reps rmc_r29d1 "afterok:$jw" 12 36 "$WATER" "bash $H/scope_runs.sh bal_n_s_d"; reps rmc_r29d2 "afterok:$jw" 12 36 "$WATER" "bash $H/scope_runs.sh bal_bhj_s_d"; echo "D water: submitted"
fi
j=$(sbatch --parsable --dependency afterany$ids --nodes 1 --ntasks 1 --cpus-per-task 4 --mem 96G \
    --wckey $HPC_PROJECT $part --time 03:00:00 --job-name rmc_r29sum --output $here/logs/r29sum_%j.out \
    --wrap "source $HPC_ENV; $CLEAN; bash $H/round29_summary.sh")
echo "summary: job $j (runs after the others)"
