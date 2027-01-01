#!/bin/bash
# Round 32 (Slurm): the fast residual on lattices of different pins, every one prepared by a single low-order solve of the whole lattice
# (RMC_LATTICE, fastres/README.md). Results in $RMCDIR/hpc_out32/report_round32.txt. Independent of round 31.
#   A  graphite, 2 x 2 checkerboard of fresh fuel and the depletion node's     B  water, 3 x 3 of the same two around a pin without fuel
#   C  water, row of 8: four fresh pins beside four burned ones                D  water, 4 x 4: fresh, burned, 4.5 per cent and two empty pins
#      48 replicas of 3 + 100 generations on one preparation, 24 on a second
#   R  analog references with the same twelve responses in every region (96 each)
#   PARTS=PABCDR bash round32_slurm.sh      NP=12 replicas per node, LT=16 threads of the preparations
set -e
: "${HPC_PROJECT:?}"; : "${HPC_ENV:?}"; : "${RMCDIR:?}"
here=$(cd "$(dirname "$0")" && pwd)
part=""; [ -n "$HPC_PARTITION" ] && part="--partition $HPC_PARTITION"
PARTS=${PARTS:-PABCDR}; LT=${LT:-16}; NP=${NP:-12}
O=$RMCDIR/hpc_out32; mkdir -p $here/logs $O/field
CF=$RMCDIR/openmc-cf; GW=$RMCDIR/openmc-r32
sha=$(git -C $CF rev-parse HEAD)
if [ -d $GW ]; then git -C $GW checkout -q -f --detach $sha; else git -C $CF worktree add --detach $GW $sha; fi
echo "openmc-r32 at $(git -C $GW log --oneline -1)"
ver=$(git -C $CF describe --tags --abbrev=0 2>/dev/null || echo v0.15.0)
printf 'commit: %s\nnode: %s\ndescribe-name: %s\n' $sha $sha $ver > $GW/.git_archival.txt
gitexe=$(command -v git)
( source $HPC_ENV; cd $GW && cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo -DOPENMC_USE_OPENMP=off -DOPENMC_USE_MPI=off \
    -DHDF5_ROOT=$CONDA_PREFIX -DCMAKE_PREFIX_PATH=$CONDA_PREFIX -DCMAKE_CXX_COMPILER=${CXX:-g++} -DCMAKE_C_COMPILER=${CC:-gcc} \
    -DGIT_EXECUTABLE=$gitexe > $here/logs/rmc_r32configure.out 2>&1 ) \
  || { echo "configure failed: see $here/logs/rmc_r32configure.out"; exit 1; }
H=$GW/examples/rmc/campaign/hpc
CLEAN="unset WT RMCDIR CAMPAIGN THEORY ROOT RMC_ROOT RMC_FUEL_COMP RMC_RESPONSES RMC_RESP_MIX RMC_ROW_CHECK RMC_XS RMC_PHYSICS RMC_LAT RMC_MODERATOR RMC_PITCH RMC_MESH_N RMC_LAB RMC_LATTICE FC_REPS MARCH AN_TAG AN_EXTRA AN_OUTD AN_SEED0"
common="--nodes 1 --exclusive --mem 0 --wckey $HPC_PROJECT $part"
sub() { local d=""; [ -n "$3" ] && d="--dependency $3"
  sbatch --parsable $d $common --time $2 --job-name $1 --output $here/logs/$1.out --wrap "$4"; }
DEP=$RMCDIR/dep_g30; WXS=$RMCDIR/hpc_out23/xs_water_simple.xml
RN="U235:f,U235:a,U238:f,U238:a,Pu239:f,Pu239:a,Pu240:a,Pu241:f,Pu241:a,Xe135:a,Sm149:a,flux"
for f in $DEP/node_lib.json $WXS; do [ -f $f ] || { echo "missing $f"; exit 1; }; done
L=$O/lattices; mkdir -p $L; B="\"$DEP/node_lib.json\""
echo "{\"pins\": [[0,1],[1,0]], \"fuels\": [\"fresh\", $B]}" > $L/check.json
echo "{\"pins\": [[0,1,0],[1,-1,1],[0,1,0]], \"fuels\": [\"fresh\", $B]}" > $L/ring.json
echo "{\"pins\": [[0,0,0,0,1,1,1,1]], \"fuels\": [\"fresh\", $B]}" > $L/row.json
echo "{\"pins\": [[0,1,0,2],[1,-1,1,0],[0,1,-1,1],[2,0,1,0]], \"fuels\": [\"fresh\", $B, 4.5]}" > $L/mixed.json
WAT="RMC_MODERATOR=water RMC_PITCH=1.26 RMC_MESH_N=12 RMC_XS=$WXS"
declare -A ENVV=(
  [check]="export RMC_RESPONSES=$RN RMC_PITCH=3.0 RMC_MESH_N=28 RMC_LATTICE=$L/check.json"
  [ring]="export RMC_RESPONSES=$RN $WAT RMC_LATTICE=$L/ring.json"
  [row]="export RMC_RESPONSES=$RN $WAT RMC_LATTICE=$L/row.json"
  [mixed]="export RMC_RESPONSES=$RN $WAT RMC_LATTICE=$L/mixed.json")
declare -A PART=([check]=A [ring]=B [row]=C [mixed]=D)
declare -A HRS=([check]=04 [ring]=06 [row]=06 [mixed]=10)
ALL="check ring row mixed"
jb=$(sub rmc_r32build 02:00:00 "" "
  set -e; source $HPC_ENV; $CLEAN; export OMP_NUM_THREADS=1; cd $GW
  cmake --build build -j24
  test -f openmc/lib/libopenmc.so
  echo 'build ok'")
echo "build: job $jb"
ids=":$jb"; add() { ids="$ids:$1"; }
# one job per lattice prepares both sets
declare -A JP
for p in $ALL; do JP[$p]=$jb
  [[ $PARTS == *P* && $PARTS == *${PART[$p]}* ]] || continue
  JP[$p]=$(sub rmc_r32field_$p 06:00:00 "afterok:$jb" "set -e; source $HPC_ENV; $CLEAN; export OMP_NUM_THREADS=$LT; ( ${ENVV[$p]}; bash $H/fast_field.sh $O/field/$p && bash $H/fast_field.sh $O/field/${p}_2 2 ) 2>&1 | tee $O/field/$p.txt; test -f $O/field/${p}_2/proposal.npz")
  add ${JP[$p]}; echo "preparation of $p: job ${JP[$p]}"; done
# reps JOB HOURS COUNT PER_NODE PROBLEM SET NAME OPTIONS
reps() { local i j; for ((i = 1; i <= $3; i += $4)); do local e=$((i + $4 - 1)); [ $e -gt $3 ] && e=$3
    j=$(sub ${1}_$i $2:00:00 "afterok:${JP[$5]}" "source $HPC_ENV; $CLEAN; ${ENVV[$5]}; bash $H/fast_reps.sh $O/field/$6 $O/$5 $7 $i $e $4 $8"); add $j; done; }
G="--inactive 3 --active 100"
for p in $ALL; do
  [[ $PARTS == *${PART[$p]}* ]] || continue
  reps rmc_r32_$p ${HRS[$p]} 48 $NP $p $p base "$G"; reps rmc_r32_${p}2 ${HRS[$p]} 24 $NP $p ${p}_2 second "$G --seed-offset 500"; echo "${PART[$p]} $p: submitted"; done
if [[ $PARTS == *R* ]]; then
  for p in $ALL; do [[ $PARTS == *${PART[$p]}* ]] || continue
    for ((i = 1; i <= 96; i += 48)); do
      j=$(sub rmc_r32an_${p}_$i 12:00:00 "afterok:$jb" "source $HPC_ENV; $CLEAN; ${ENVV[$p]}; bash $H/fast_analog.sh $O/analog_$p $i $((i + 47)) 48"); add $j; done; done
  echo "R analog: submitted"; fi
j=$(sbatch --parsable --dependency afterany$ids --nodes 1 --ntasks 1 --cpus-per-task 4 --mem 48G \
    --wckey $HPC_PROJECT $part --time 01:00:00 --job-name rmc_r32sum --output $here/logs/r32sum_%j.out \
    --wrap "source $HPC_ENV; $CLEAN; bash $H/round32_summary.sh")
echo "summary: job $j (runs after the others)"
