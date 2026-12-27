#!/bin/bash
# Round 21 (Slurm). Results in $RMCDIR/hpc_out21/report_round21.txt.
#   build  openmc-gcl at this commit (configure here, compile on a node), then a short response run at the burned node
#          with the responses on the QOI lanes as a smoke test
#   (p) gate P1 (RMC_Product_Structure_Report, Section 9): the per-region RESOLVE adjoints on the production field
#       (12 blocks on one node, campaign/hpc/p1_tables.sh), then c21p = c16c logging sum_s w_s u_j(s) over every
#       generation's injection (36 replicas, 3 nodes); gates/p1_control.py. Prediction: median region 0.35-0.6,
#       whole fuel 0.3-0.5; above 0.85 region size or routing
#   (r) the depletion responses on the QOI lanes at 10 MWd/kgHM: c21r (36 replicas, 3 nodes) against the 48 analog
#       replicas of round 19 (an_n1md10r12); gates/gcl_responses.py
#   (l) the lattice scaling study, analog half: rows of 1, 4, 16, 64 and 128 pins (reflective), 12 replicas each with
#       batch series (campaign/hpc/analog_lattice.py, one node per row length); gates/lattice_analyze.py
#   bash overnight19_slurm.sh        (PARTS=p, r, l or any combination; the build always runs)
set -e
: "${HPC_PROJECT:?}"; : "${HPC_ENV:?}"; : "${RMCDIR:?}"
here=$(cd "$(dirname "$0")" && pwd)
part=""; [ -n "$HPC_PARTITION" ] && part="--partition $HPC_PARTITION"
PARTS=${PARTS:-prl}
O=$RMCDIR/hpc_out21; mkdir -p $here/logs $O
CF=$RMCDIR/openmc-cf; GW=$RMCDIR/openmc-gcl
sha=$(git -C $CF rev-parse HEAD)
[ -f $GW/openmc/lib/libopenmc.so ] || { echo "no openmc-gcl build: run overnight14_slurm.sh first"; exit 1; }
git -C $GW checkout -q -f --detach $sha; echo "openmc-gcl at $(git -C $GW log --oneline -1)"
ver=$(git -C $CF describe --tags --abbrev=0 2>/dev/null || echo v0.15.0)
printf 'commit: %s\nnode: %s\ndescribe-name: %s\n' $sha $sha $ver > $GW/.git_archival.txt
gitexe=$(command -v git)
( source $HPC_ENV; cd $GW && cmake -S . -B build -DGIT_EXECUTABLE=$gitexe > $here/logs/rmc_r21configure.out 2>&1 ) \
  || { echo "configure failed: see $here/logs/rmc_r21configure.out"; exit 1; }
H=$GW/examples/rmc/campaign/hpc
CLEAN="unset WT RMCDIR CAMPAIGN THEORY ROOT RMC_ROOT RMC_FUEL_COMP RMC_RESPONSES"
common="--nodes 1 --exclusive --mem 0 --wckey $HPC_PROJECT $part"
FN=$RMCDIR/fieldnode_g30; DEP=$RMCDIR/dep_g30
RESP="U235:f,U235:a,U238:f,U238:a,Pu239:f,Pu239:a,Pu240:a,Pu241:f,Pu241:a,Xe135:a,Sm149:a,flux"
NODE="export RMC_ROOT=$FN/vwork RMC_FUEL_COMP=$DEP/node_lib.json RMC_RESPONSES=$RESP OMP_NUM_THREADS=1"
sub() { local d=""; [ -n "$3" ] && d="--dependency $3"
  sbatch --parsable $d $common --time $2 --job-name $1 --output $here/logs/$1.out --wrap "$4"; }
SARGS='--qoi-capture U238 --qoi-alloc 8 256 --const-fixed $ROOT/g30/const_fixed_u238_resp.json --qoi-lanes $ROOT/g30/r2 $LN --qoi-lanes-primary --lr-lhs 12 --lr-rays 60 --lr-K 12 --lr-sites 24 --hybrid 16 1 12000 16 --field-p1 $ROOT/g30/cc_p1/q1_sub.npz --lr-fcur $ROOT/g30/cc_p1/control_J.npy --gcl'
jb=$(sub rmc_r21build 02:00:00 "" "
  set -e; source $HPC_ENV; $CLEAN; export OMP_NUM_THREADS=1; cd $GW
  cmake --build build -j24
  test -f openmc/lib/libopenmc.so
  $NODE; source examples/rmc/campaign/local_env.sh; cd examples/rmc
  rm -f \$ROOT/g30/tq/r21rsmoke.json
  bash production/run_g30.sh r21rsmoke --seed-base 995 $SARGS --run-name r21rsmoke --inactive 3 --active 4 --balance-reset 2
  test -f \$ROOT/g30/tq/r21rsmoke.json
  grep -q 'responses on the QOI lanes' \$ROOT/g30/tq/r21rsmoke.log
  echo 'build and response smoke ok'")
echo "build + response smoke: job $jb"
ids=""
if [[ $PARTS == *p* ]]; then
  jt=$(sub rmc_r21p1tab 08:00:00 "afterok:$jb" "source $HPC_ENV; $CLEAN; export OMP_NUM_THREADS=1; bash $H/p1_tables.sh 12")
  echo "P1 tables: job $jt"
  for r in "101 112" "113 124" "125 136"; do set -- $r
    j=$(sub rmc_c21p_$1 36:00:00 "afterok:$jt" "source $HPC_ENV; $CLEAN; export OMP_NUM_THREADS=1; bash $GW/examples/rmc/campaign/run_campaign.sh c21p $1 $2 12")
    echo "c21p $1-$2: job $j"; ids="$ids:$j"
  done
fi
if [[ $PARTS == *r* ]]; then
  for r in "101 112" "113 124" "125 136"; do set -- $r
    j=$(sub rmc_c21r_$1 36:00:00 "afterok:$jb" "source $HPC_ENV; $CLEAN; $NODE; bash $GW/examples/rmc/campaign/run_campaign.sh c21r $1 $2 12")
    echo "c21r $1-$2: job $j"; ids="$ids:$j"
  done
fi
if [[ $PARTS == *l* ]]; then
  for spec in "1 150 30" "4 150 30" "16 200 50" "64 300 100" "128 400 200"; do set -- $spec
    j=$(sub rmc_r21lat_$1 24:00:00 "afterok:$jb" "source $HPC_ENV; $CLEAN; bash $H/analog_lattices.sh $1 1 12 12 $2 $3")
    echo "lattice row n=$1: job $j"; ids="$ids:$j"
  done
fi
j=$(sbatch --parsable --dependency afterany$ids --nodes 1 --ntasks 1 --cpus-per-task 4 --mem 160G \
    --wckey $HPC_PROJECT $part --time 04:00:00 --job-name rmc_r21sum --output $here/logs/r21sum_%j.out \
    --wrap "source $HPC_ENV; $CLEAN; bash $H/round21_summary.sh")
echo "summary: job $j (runs after the others)"
