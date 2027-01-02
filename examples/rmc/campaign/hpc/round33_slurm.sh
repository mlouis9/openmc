#!/bin/bash
# Round 33 (Slurm): whole calculations with the fast residual, each on one core from the cross sections to the rates, against the analog references
# of rounds 31 and 32 (no new ones). Results in $RMCDIR/hpc_out33/report_round33.txt. Needs hpc_out31, hpc_out26; L also hpc_out32's analog runs.
#   W  96 whole calculations of every pin (graphite and water, fresh and burned): a preparation of its own (about 80 s) and 3 + 40 generations.
#      Their spread holds every error and their time every cost. For graphite fresh and water fresh also a leaner and a richer preparation.
#   P  one preparation per pin for V
#   V  96 long runs (3 + 200 generations) of every pin on it: the gain of the run alone, and the slow fluctuation of U-238 fission (the bank's nets
#      of every generation are stored). Graphite fresh and water fresh: importance off, its future term off, twice the states, twice the bank (48 each)
#   L  48 whole calculations of two lattices of round 32: graphite checkerboard, water ring
#   PARTS=PWVL bash round33_slurm.sh      NP=12 replicas per node, as the analog runs were timed
set -e
: "${HPC_PROJECT:?}"; : "${HPC_ENV:?}"; : "${RMCDIR:?}"
here=$(cd "$(dirname "$0")" && pwd)
part=""; [ -n "$HPC_PARTITION" ] && part="--partition $HPC_PARTITION"
PARTS=${PARTS:-PWVL}; LT=${LT:-4}; NP=${NP:-12}
O=$RMCDIR/hpc_out33; mkdir -p $here/logs $O/field
CF=$RMCDIR/openmc-cf; GW=$RMCDIR/openmc-r33
sha=$(git -C $CF rev-parse HEAD)
if [ -d $GW ]; then git -C $GW checkout -q -f --detach $sha; else git -C $CF worktree add --detach $GW $sha; fi
echo "openmc-r33 at $(git -C $GW log --oneline -1)"
ver=$(git -C $CF describe --tags --abbrev=0 2>/dev/null || echo v0.15.0)
printf 'commit: %s\nnode: %s\ndescribe-name: %s\n' $sha $sha $ver > $GW/.git_archival.txt
gitexe=$(command -v git)
( source $HPC_ENV; cd $GW && cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo -DOPENMC_USE_OPENMP=off -DOPENMC_USE_MPI=off \
    -DHDF5_ROOT=$CONDA_PREFIX -DCMAKE_PREFIX_PATH=$CONDA_PREFIX -DCMAKE_CXX_COMPILER=${CXX:-g++} -DCMAKE_C_COMPILER=${CC:-gcc} \
    -DGIT_EXECUTABLE=$gitexe > $here/logs/rmc_r33configure.out 2>&1 ) \
  || { echo "configure failed: see $here/logs/rmc_r33configure.out"; exit 1; }
H=$GW/examples/rmc/campaign/hpc
CLEAN="unset WT RMCDIR CAMPAIGN THEORY ROOT RMC_ROOT RMC_FUEL_COMP RMC_RESPONSES RMC_RESP_MIX RMC_ROW_CHECK RMC_XS RMC_PHYSICS RMC_LAT RMC_MODERATOR RMC_PITCH RMC_MESH_N RMC_LAB RMC_LATTICE FC_REPS MARCH CONST PROP AN_TAG AN_EXTRA AN_OUTD AN_SEED0"
common="--nodes 1 --exclusive --mem 0 --wckey $HPC_PROJECT $part"
sub() { local d=""; [ -n "$3" ] && d="--dependency $3"
  sbatch --parsable $d $common --time $2 --job-name $1 --output $here/logs/$1.out --wrap "$4"; }
DEP=$RMCDIR/dep_g30; WXS=$RMCDIR/hpc_out23/xs_water_simple.xml
RP="U235:f,U235:a,U238:f,U238:a,flux"
RN="U235:f,U235:a,U238:f,U238:a,Pu239:f,Pu239:a,Pu240:a,Pu241:f,Pu241:a,Xe135:a,Sm149:a,flux"
for f in $DEP/node_lib.json $WXS; do [ -f $f ] || { echo "missing $f"; exit 1; }; done
L=$O/lattices; mkdir -p $L; B="\"$DEP/node_lib.json\""
echo "{\"pins\": [[0,1],[1,0]], \"fuels\": [\"fresh\", $B]}" > $L/check.json
echo "{\"pins\": [[0,1,0],[1,-1,1],[0,1,0]], \"fuels\": [\"fresh\", $B]}" > $L/ring.json
WAT="RMC_MODERATOR=water RMC_PITCH=1.26 RMC_MESH_N=12 RMC_XS=$WXS"
declare -A ENVV=(
  [pin]="export RMC_RESPONSES=$RP RMC_PITCH=3.0 RMC_MESH_N=28"
  [node]="export RMC_RESPONSES=$RN RMC_PITCH=3.0 RMC_MESH_N=28 RMC_FUEL_COMP=$DEP/node_lib.json"
  [water]="export RMC_RESPONSES=$RP $WAT"
  [waternode]="export RMC_RESPONSES=$RN $WAT RMC_FUEL_COMP=$DEP/node_lib.json"
  [check]="export RMC_RESPONSES=$RN RMC_PITCH=3.0 RMC_MESH_N=28 RMC_LATTICE=$L/check.json"
  [ring]="export RMC_RESPONSES=$RN $WAT RMC_LATTICE=$L/ring.json")
jb=$(sub rmc_r33build 02:00:00 "" "
  set -e; source $HPC_ENV; $CLEAN; export OMP_NUM_THREADS=1; cd $GW
  cmake --build build -j24
  test -f openmc/lib/libopenmc.so
  echo 'build ok'")
echo "build: job $jb"
ids=":$jb"; add() { ids="$ids:$1"; }
# whole JOB HOURS COUNT PER_JOB PROBLEM NAME SETTINGS OPTIONS
whole() { local i j; for ((i = 1; i <= $3; i += $4)); do local e=$((i + $4 - 1)); [ $e -gt $3 ] && e=$3
    j=$(sub ${1}_$i $2:00:00 "afterok:$jb" "source $HPC_ENV; $CLEAN; ${ENVV[$5]}; export $7; bash $H/fast_whole.sh $O/$5 $6 $i $e $NP $8"); add $j; done; }
# reps JOB HOURS COUNT PER_NODE PROBLEM NAME OPTIONS
reps() { local i j; for ((i = 1; i <= $3; i += $4)); do local e=$((i + $4 - 1)); [ $e -gt $3 ] && e=$3
    j=$(sub ${1}_$i $2:00:00 "afterok:$jp" "source $HPC_ENV; $CLEAN; ${ENVV[$5]}; bash $H/fast_reps.sh $O/field/$5 $O/$5 $6 $i $e $NP $7"); add $j; done; }
S="--inactive 3 --active 40"
if [[ $PARTS == *W* ]]; then
  for p in pin node water waternode; do whole rmc_r33w_$p 03 96 48 $p base "CONST=" "$S"; done
  for p in pin water; do
    whole rmc_r33wl_$p 03 96 48 $p lean "CONST='--many 2048 --lanes 128 --train 128' PROP='--samples 15000 45000'" "$S"
    whole rmc_r33wr_$p 04 96 48 $p rich "MARCH='--rays 1024 --tol 1e-3' CONST='--many 8192 --rays 8' PROP='--samples 50000 150000 400000'" "$S"; done
  echo "W whole calculations: submitted"; fi
jp=$jb
if [[ $PARTS == *P* ]]; then
  c=""; for p in pin node water waternode; do c="$c ( ${ENVV[$p]}; bash $H/fast_field.sh $O/field/$p 7 ) 2>&1 | tee $O/field/$p.txt; test -f $O/field/$p/proposal.npz;"; done
  jp=$(sub rmc_r33fields 02:00:00 "afterok:$jb" "set -e; source $HPC_ENV; $CLEAN; export OMP_NUM_THREADS=$LT; $c"); add $jp; echo "P preparations: job $jp"; fi
if [[ $PARTS == *V* ]]; then
  G="--inactive 3 --active 200"
  for p in pin node water waternode; do reps rmc_r33v_$p 03 96 48 $p long "$G"; done
  G="--inactive 3 --active 100"
  for p in pin water; do
    c() { reps rmc_r33v_${p}_$1 03 48 48 $p $1 "$G $2"; }
    c noimp "--importance 0"; c nofuture "--future 0"; c z48 "--states 48000"; c b400 "--bank 400000"; done
  echo "V long runs: submitted"; fi
if [[ $PARTS == *L* ]]; then
  for p in check ring; do whole rmc_r33l_$p 08 48 24 $p base "CONST=" "$S"; done
  echo "L lattices: submitted"; fi
j=$(sbatch --parsable --dependency afterany$ids --nodes 1 --ntasks 1 --cpus-per-task 4 --mem 48G \
    --wckey $HPC_PROJECT $part --time 01:00:00 --job-name rmc_r33sum --output $here/logs/r33sum_%j.out \
    --wrap "source $HPC_ENV; $CLEAN; bash $H/round33_summary.sh")
echo "summary: job $j (runs after the others)"
