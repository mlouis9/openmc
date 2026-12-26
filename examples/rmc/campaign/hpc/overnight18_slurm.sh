#!/bin/bash
# Round 20 (Slurm), after the round 20 patch:
#   build  rebuild openmc-gcl (the field's first-moment part now tallies the depletion responses,
#          p1_first_flight), then a short response run at the node as a smoke test
#   CC1    the production ceiling of the collision-consistent shell field (gates/cc_shell_gate.py,
#          RMC_Collision_Consistent_Field_Report.pdf, Section 8): 12 production g30 runs stopped after
#          their first add-back call, 100 states each, then gates/cc_shell_analyze.py into
#          $RMCDIR/hpc_out_cc1/cc/report_cc1.txt; prediction 0.2-0.45 of production's injected weight
#   c19r   round 19 part (b) again: the depletion responses at 10 MWd/kgHM (36 replicas, 3 nodes; the 48
#          analog replicas exist), then the round 19 summary (report_round19.txt, both parts)
#   bash overnight18_slurm.sh           (PARTS=c or PARTS=r for one part; the build always runs)
set -e
: "${HPC_PROJECT:?}"; : "${HPC_ENV:?}"; : "${RMCDIR:?}"
here=$(cd "$(dirname "$0")" && pwd)
part=""; [ -n "$HPC_PARTITION" ] && part="--partition $HPC_PARTITION"
PARTS=${PARTS:-cr}
CF=$RMCDIR/openmc-cf; GW=$RMCDIR/openmc-gcl
sha=$(git -C $CF rev-parse HEAD)
[ -f $GW/openmc/lib/libopenmc.so ] || { echo "no openmc-gcl build: run overnight14_slurm.sh first"; exit 1; }
git -C $GW checkout -q -f --detach $sha; echo "openmc-gcl at $(git -C $GW log --oneline -1)"
mkdir -p $here/logs
# configure on this node (compute nodes have no git and no internet)
ver=$(git -C $CF describe --tags --abbrev=0 2>/dev/null || echo v0.15.0)
printf 'commit: %s\nnode: %s\ndescribe-name: %s\n' $sha $sha $ver > $GW/.git_archival.txt
gitexe=$(command -v git)
( source $HPC_ENV; cd $GW && cmake -S . -B build -DGIT_EXECUTABLE=$gitexe > $here/logs/rmc_r20configure.out 2>&1 ) \
  || { echo "configure failed: see $here/logs/rmc_r20configure.out"; exit 1; }
CLEAN="unset WT RMCDIR CAMPAIGN THEORY ROOT RMC_ROOT RMC_FUEL_COMP RMC_RESPONSES"
common="--nodes 1 --exclusive --mem 0 --wckey $HPC_PROJECT $part"
FN=$RMCDIR/fieldnode_g30; DEP=$RMCDIR/dep_g30
RESP="U235:f,U235:a,U238:f,U238:a,Pu239:f,Pu239:a,Pu240:a,Pu241:f,Pu241:a,Xe135:a,Sm149:a,flux"
NODE="export RMC_ROOT=$FN/vwork RMC_FUEL_COMP=$DEP/node_lib.json RMC_RESPONSES=$RESP OMP_NUM_THREADS=1"
SARGS='--qoi-capture U238 --qoi-alloc 8 256 --const-fixed $ROOT/g30/const_fixed_u238_resp.json --qoi-lanes $ROOT/g30/r2 $LN --qoi-lanes-primary --lr-lhs 12 --lr-rays 60 --lr-K 12 --lr-sites 24 --hybrid 16 1 12000 16 --field-p1 $ROOT/g30/cc_p1/q1_sub.npz --lr-fcur $ROOT/g30/cc_p1/control_J.npy --gcl'
jb=$(sbatch --parsable $common --time 02:00:00 --job-name rmc_r20build --output $here/logs/rmc_r20build.out --wrap "
  set -e; source $HPC_ENV; $CLEAN; export OMP_NUM_THREADS=1; cd $GW
  cmake --build build -j24
  test -f openmc/lib/libopenmc.so
  $NODE; source examples/rmc/campaign/local_env.sh; cd examples/rmc
  rm -f \$ROOT/g30/tq/r20rsmoke.json
  bash production/run_g30.sh r20rsmoke --seed-base 996 $SARGS --run-name r20rsmoke --inactive 3 --active 4 --balance-reset 2
  test -f \$ROOT/g30/tq/r20rsmoke.json
  echo 'build and response smoke ok'")
echo "build + response smoke: job $jb"
if [[ $PARTS == *c* ]]; then
  j=$(sbatch --parsable --dependency afterok:$jb $common --time 06:00:00 --job-name rmc_cc1 --output $here/logs/rmc_cc1.out \
      --wrap "source $HPC_ENV; $CLEAN; export OMP_NUM_THREADS=1; bash $GW/examples/rmc/campaign/hpc/cc_shell.sh 12 100 cc")
  echo "CC1: job $j (report in $RMCDIR/hpc_out_cc1/cc/report_cc1.txt)"
fi
if [[ $PARTS == *r* ]]; then
  ids=""
  for r in "101 112" "113 124" "125 136"; do set -- $r
    j=$(sbatch --parsable --dependency afterok:$jb $common --time 36:00:00 --job-name rmc_c19r_$1 --output $here/logs/rmc_c19r_$1.out \
        --wrap "source $HPC_ENV; $CLEAN; $NODE; bash $GW/examples/rmc/campaign/run_campaign.sh c19r $1 $2 12")
    echo "c19r $1-$2: job $j"; ids="$ids:$j"
  done
  j=$(sbatch --parsable --dependency afterany$ids --nodes 1 --ntasks 1 --cpus-per-task 4 --mem 160G \
      --wckey $HPC_PROJECT $part --time 04:00:00 --job-name rmc_r19sum --output $here/logs/r19sum_%j.out \
      --wrap "source $HPC_ENV; $CLEAN; bash $GW/examples/rmc/campaign/hpc/round19_summary.sh")
  echo "round 19 summary: job $j (runs after the response runs)"
fi
