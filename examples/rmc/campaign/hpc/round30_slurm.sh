#!/bin/bash
# Round 30 (Slurm): the fast residual (examples/rmc/fastres): the whole scattering residual of a converged field by vectorized
# continuous-energy lines; no long rays, lanes, difference term or cone. Independent of round 29.
# Results in $RMCDIR/hpc_out30/report_round30.txt.
#   P  two independent fields and constants for the graphite pin and for the depletion node (needed by the others)
#   A  graphite pin: 96 replicas on the first field, 48 on the second (the constants' error)
#   B  depletion node, twelve responses: 96 on the first, 48 on the second
#   C  graphite pin, allocation: 18 and 72 thousand states, bank of 50 and 200 thousand, no cancellation, no balancing (48 each)
#   D  analog at the fresh graphite pin with the same responses (240), the reference of A and C
#   PARTS=PABCD bash round30_slurm.sh        NP=12 replicas per node (A, B; the analog runs used 12 or 24), LT=48 threads of the fields
set -e
: "${HPC_PROJECT:?}"; : "${HPC_ENV:?}"; : "${RMCDIR:?}"
here=$(cd "$(dirname "$0")" && pwd)
part=""; [ -n "$HPC_PARTITION" ] && part="--partition $HPC_PARTITION"
PARTS=${PARTS:-PABCD}; LT=${LT:-48}; NP=${NP:-12}
O=$RMCDIR/hpc_out30; mkdir -p $here/logs $O/pin $O/node $O/field
CF=$RMCDIR/openmc-cf; GW=$RMCDIR/openmc-r30
sha=$(git -C $CF rev-parse HEAD)
if [ -d $GW ]; then git -C $GW checkout -q -f --detach $sha; else git -C $CF worktree add --detach $GW $sha; fi
echo "openmc-r30 at $(git -C $GW log --oneline -1)"
ver=$(git -C $CF describe --tags --abbrev=0 2>/dev/null || echo v0.15.0)
printf 'commit: %s\nnode: %s\ndescribe-name: %s\n' $sha $sha $ver > $GW/.git_archival.txt
gitexe=$(command -v git)
( source $HPC_ENV; cd $GW && cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo -DOPENMC_USE_OPENMP=off -DOPENMC_USE_MPI=off \
    -DHDF5_ROOT=$CONDA_PREFIX -DCMAKE_PREFIX_PATH=$CONDA_PREFIX -DCMAKE_CXX_COMPILER=${CXX:-g++} -DCMAKE_C_COMPILER=${CC:-gcc} \
    -DGIT_EXECUTABLE=$gitexe > $here/logs/rmc_r30configure.out 2>&1 ) \
  || { echo "configure failed: see $here/logs/rmc_r30configure.out"; exit 1; }
H=$GW/examples/rmc/campaign/hpc
CLEAN="unset WT RMCDIR CAMPAIGN THEORY ROOT RMC_ROOT RMC_FUEL_COMP RMC_RESPONSES RMC_RESP_MIX RMC_ROW_CHECK RMC_XS RMC_PHYSICS RMC_LAT RMC_MODERATOR RMC_PITCH RMC_MESH_N RMC_LAB FR_OUT FR_SET FC_REPS AN_TAG AN_EXTRA AN_OUTD AN_SEED0"
common="--nodes 1 --exclusive --mem 0 --wckey $HPC_PROJECT $part"
sub() { local d=""; [ -n "$3" ] && d="--dependency $3"
  sbatch --parsable $d $common --time $2 --job-name $1 --output $here/logs/$1.out --wrap "$4"; }
VW=$RMCDIR/rmc_local_campaign/vwork; FN=$RMCDIR/fieldnode_g30/vwork; DEP=$RMCDIR/dep_g30
RP="U235:f,U235:a,U238:f,U238:a,flux"
RN="U235:f,U235:a,U238:f,U238:a,Pu239:f,Pu239:a,Pu240:a,Pu241:f,Pu241:a,Xe135:a,Sm149:a,flux"
PIN="export RMC_RESPONSES=$RP FR_OUT=$O/pin"
NODE="export RMC_ROOT=$FN RMC_FUEL_COMP=$DEP/node_lib.json RMC_RESPONSES=$RN FR_OUT=$O/node"
for f in $VW/g30/cc/rmc_field.h5 $FN/g30/cc/rmc_field.h5 $DEP/node_lib.json; do [ -f $f ] || { echo "missing $f"; exit 1; }; done
jb=$(sub rmc_r30build 02:00:00 "" "
  set -e; source $HPC_ENV; $CLEAN; export OMP_NUM_THREADS=1; cd $GW
  cmake --build build -j24
  test -f openmc/lib/libopenmc.so
  echo 'build ok'")
echo "build: job $jb"
ids=":$jb"; add() { ids="$ids:$1"; }
# one job per field: the first set, then the second
fld() { echo "set -e; source $HPC_ENV; $CLEAN; $1; export OMP_NUM_THREADS=$LT FC_REPS=8; { bash $H/fast_field.sh && bash $H/fast_field.sh 2; } 2>&1 | tee $2; test -f $3"; }
jp=$jb; jn=$jb
if [[ $PARTS == *P* ]]; then
  jp=$(sub rmc_r30fieldA 04:00:00 "afterok:$jb" "$(fld "$PIN" $O/field/pin.txt $VW/g30/fast_2/constants.npz)"); add $jp
  jn=$(sub rmc_r30fieldB 06:00:00 "afterok:$jb" "$(fld "$NODE" $O/field/node.txt $FN/g30/fast_2/constants.npz)"); add $jn
  echo "P fields: jobs $jp $jn"; fi
# reps JOB HOURS DEP COUNT PER_NODE ENV NAME OPTIONS
reps() { local i j; for ((i = 1; i <= $4; i += $5)); do local e=$((i + $5 - 1)); [ $e -gt $4 ] && e=$4
    j=$(sub ${1}_$i $2:00:00 "$3" "source $HPC_ENV; $CLEAN; $6; bash $H/fast_reps.sh $7 $i $e $5 $8"); add $j; done; }
G="--inactive 20 --active 300"
if [[ $PARTS == *A* ]]; then
  reps rmc_r30a1 04 "afterok:$jp" 96 $NP "$PIN" base "$G"; reps rmc_r30a2 04 "afterok:$jp" 48 $NP "$PIN FR_SET=fast_2" second "$G --seed-offset 500"; echo "A graphite pin: submitted"; fi
if [[ $PARTS == *B* ]]; then
  reps rmc_r30b1 06 "afterok:$jn" 96 $NP "$NODE" base "$G"; reps rmc_r30b2 06 "afterok:$jn" 48 $NP "$NODE FR_SET=fast_2" second "$G --seed-offset 500"; echo "B depletion node: submitted"; fi
if [[ $PARTS == *C* ]]; then
  c() { reps rmc_r30c_$1 05 "afterok:$jp" 48 24 "$PIN" $1 "$G $2"; }
  c z18 "--states 18000"; c z72 "--states 72000"; c b50 "--bank 50000"; c b200 "--bank 200000"; c nocancel "--x2-period 0"; c nobal "--balance comb"
  echo "C allocation: submitted"; fi
if [[ $PARTS == *D* ]]; then
  j=$(sub rmc_r30an 04:00:00 "afterok:$jb" "source $HPC_ENV; $CLEAN; export RMC_RESPONSES=$RP OMP_NUM_THREADS=1 AN_TAG=r30 AN_EXTRA=--responses AN_OUTD=$O/analog_pin AN_SEED0=1930000
    bash $H/analog_supercells.sh 1 1 240 24 --mesh"); add $j; echo "D analog at the pin: submitted"; fi
j=$(sbatch --parsable --dependency afterany$ids --nodes 1 --ntasks 1 --cpus-per-task 4 --mem 48G \
    --wckey $HPC_PROJECT $part --time 01:00:00 --job-name rmc_r30sum --output $here/logs/r30sum_%j.out \
    --wrap "source $HPC_ENV; $CLEAN; bash $H/round30_summary.sh")
echo "summary: job $j (runs after the others)"
