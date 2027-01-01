#!/bin/bash
# Round 31 (Slurm): the fast residual from nothing but cross sections (examples/rmc/fastres, fast_field.sh): one energy march,
# rebalanced exactly per band and material, no start-up, about 400 process-seconds of preparation. Four problems, each against analog.
# Results in $RMCDIR/hpc_out31/report_round31.txt. Independent of rounds 29 and 30.
#   P  two independent preparations per problem (needed by the others)
#   A  graphite pin, fresh          B  graphite pin at the depletion node (twelve responses)
#   C  water pin, fresh             D  water pin with the node's fuel
#      96 replicas on the first preparation, 48 on the second (the constants' error), 3 inactive and 100 active generations
#   E  allocation: states 12 and 48 thousand, bank 50 and 200 thousand, no cancellation, 12 lines with 384 directions (A and C, 48 each)
#   R  analog references with the same responses for A, C, D (240 each; B has round 26's)
#   PARTS=PABCDER bash round31_slurm.sh      NP=12 replicas per node (the analog runs' load), LT=16 threads of the preparations
set -e
: "${HPC_PROJECT:?}"; : "${HPC_ENV:?}"; : "${RMCDIR:?}"
here=$(cd "$(dirname "$0")" && pwd)
part=""; [ -n "$HPC_PARTITION" ] && part="--partition $HPC_PARTITION"
PARTS=${PARTS:-PABCDER}; LT=${LT:-16}; NP=${NP:-12}
O=$RMCDIR/hpc_out31; mkdir -p $here/logs $O/field
CF=$RMCDIR/openmc-cf; GW=$RMCDIR/openmc-r31
sha=$(git -C $CF rev-parse HEAD)
if [ -d $GW ]; then git -C $GW checkout -q -f --detach $sha; else git -C $CF worktree add --detach $GW $sha; fi
echo "openmc-r31 at $(git -C $GW log --oneline -1)"
ver=$(git -C $CF describe --tags --abbrev=0 2>/dev/null || echo v0.15.0)
printf 'commit: %s\nnode: %s\ndescribe-name: %s\n' $sha $sha $ver > $GW/.git_archival.txt
gitexe=$(command -v git)
( source $HPC_ENV; cd $GW && cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo -DOPENMC_USE_OPENMP=off -DOPENMC_USE_MPI=off \
    -DHDF5_ROOT=$CONDA_PREFIX -DCMAKE_PREFIX_PATH=$CONDA_PREFIX -DCMAKE_CXX_COMPILER=${CXX:-g++} -DCMAKE_C_COMPILER=${CC:-gcc} \
    -DGIT_EXECUTABLE=$gitexe > $here/logs/rmc_r31configure.out 2>&1 ) \
  || { echo "configure failed: see $here/logs/rmc_r31configure.out"; exit 1; }
H=$GW/examples/rmc/campaign/hpc
CLEAN="unset WT RMCDIR CAMPAIGN THEORY ROOT RMC_ROOT RMC_FUEL_COMP RMC_RESPONSES RMC_RESP_MIX RMC_ROW_CHECK RMC_XS RMC_PHYSICS RMC_LAT RMC_MODERATOR RMC_PITCH RMC_MESH_N RMC_LAB FC_REPS MARCH AN_TAG AN_EXTRA AN_OUTD AN_SEED0"
common="--nodes 1 --exclusive --mem 0 --wckey $HPC_PROJECT $part"
sub() { local d=""; [ -n "$3" ] && d="--dependency $3"
  sbatch --parsable $d $common --time $2 --job-name $1 --output $here/logs/$1.out --wrap "$4"; }
DEP=$RMCDIR/dep_g30; WXS=$RMCDIR/hpc_out23/xs_water_simple.xml
RP="U235:f,U235:a,U238:f,U238:a,flux"
RN="U235:f,U235:a,U238:f,U238:a,Pu239:f,Pu239:a,Pu240:a,Pu241:f,Pu241:a,Xe135:a,Sm149:a,flux"
declare -A ENVV=(
  [pin]="export RMC_RESPONSES=$RP RMC_PITCH=3.0 RMC_MESH_N=28"
  [node]="export RMC_RESPONSES=$RN RMC_PITCH=3.0 RMC_MESH_N=28 RMC_FUEL_COMP=$DEP/node_lib.json"
  [water]="export RMC_RESPONSES=$RP RMC_MODERATOR=water RMC_PITCH=1.26 RMC_MESH_N=12 RMC_XS=$WXS"
  [waternode]="export RMC_RESPONSES=$RN RMC_MODERATOR=water RMC_PITCH=1.26 RMC_MESH_N=12 RMC_XS=$WXS RMC_FUEL_COMP=$DEP/node_lib.json")
declare -A PART=([pin]=A [node]=B [water]=C [waternode]=D)
for f in $DEP/node_lib.json $WXS; do [ -f $f ] || { echo "missing $f"; exit 1; }; done
jb=$(sub rmc_r31build 02:00:00 "" "
  set -e; source $HPC_ENV; $CLEAN; export OMP_NUM_THREADS=1; cd $GW
  cmake --build build -j24
  test -f openmc/lib/libopenmc.so
  echo 'build ok'")
echo "build: job $jb"
ids=":$jb"; add() { ids="$ids:$1"; }
# one job prepares both sets of all problems in turn
jp=$jb
if [[ $PARTS == *P* ]]; then
  c=""
  for p in pin node water waternode; do
    c="$c ( ${ENVV[$p]}; bash $H/fast_field.sh $O/field/$p && bash $H/fast_field.sh $O/field/${p}_2 2 ) 2>&1 | tee $O/field/$p.txt; test -f $O/field/${p}_2/proposal.npz;"; done
  jp=$(sub rmc_r31fields 03:00:00 "afterok:$jb" "set -e; source $HPC_ENV; $CLEAN; export OMP_NUM_THREADS=$LT; $c"); add $jp; echo "P preparations: job $jp"; fi
# reps JOB HOURS COUNT PER_NODE PROBLEM SET NAME OPTIONS
reps() { local i j; for ((i = 1; i <= $3; i += $4)); do local e=$((i + $4 - 1)); [ $e -gt $3 ] && e=$3
    j=$(sub ${1}_$i $2:00:00 "afterok:$jp" "source $HPC_ENV; $CLEAN; ${ENVV[$5]}; bash $H/fast_reps.sh $O/field/$6 $O/$5 $7 $i $e $4 $8"); add $j; done; }
G="--inactive 3 --active 100"
for p in pin node water waternode; do
  [[ $PARTS == *${PART[$p]}* ]] || continue
  reps rmc_r31_$p 02 96 $NP $p $p base "$G"; reps rmc_r31_${p}2 02 48 $NP $p ${p}_2 second "$G --seed-offset 500"; echo "${PART[$p]} $p: submitted"; done
if [[ $PARTS == *E* ]]; then
  for p in pin water; do
    c() { reps rmc_r31e_${p}_$1 02 48 $NP $p $p $1 "$G $2"; }
    c z12 "--states 12000"; c z48 "--states 48000"; c b50 "--bank 50000"; c b200 "--bank 200000"; c nocancel "--x2-period 0"; c m12 "--lines 12 --dirs 384"; done
  echo "E allocation: submitted"; fi
if [[ $PARTS == *R* ]]; then
  k=0
  for p in pin water waternode; do
    k=$((k + 1))
    j=$(sub rmc_r31an_$p 06:00:00 "afterok:$jb" "source $HPC_ENV; $CLEAN; ${ENVV[$p]}; export OMP_NUM_THREADS=1 AN_TAG=r31 AN_EXTRA=--responses AN_OUTD=$O/analog_$p AN_SEED0=$((2030000 + 100000 * k))
      bash $H/analog_supercells.sh 1 1 240 $NP --mesh"); add $j; done
  echo "R analog: submitted"; fi
j=$(sbatch --parsable --dependency afterany$ids --nodes 1 --ntasks 1 --cpus-per-task 4 --mem 48G \
    --wckey $HPC_PROJECT $part --time 01:00:00 --job-name rmc_r31sum --output $here/logs/r31sum_%j.out \
    --wrap "source $HPC_ENV; $CLEAN; bash $H/round31_summary.sh")
echo "summary: job $j (runs after the others)"
