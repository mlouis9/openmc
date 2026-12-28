#!/bin/bash
# Round 22a (Slurm): the depletion responses with their own share of the tally-only energies. Results in
# $RMCDIR/hpc_out22/report_round22a.txt.
#   build  openmc-gcl at this commit, then a short response run at the node as a smoke test
#   c22r   c21r with RMC_RESP_MIX (default 0.25: a quarter of the tally-only energies drawn by the responses' own
#          group shares, so that the fast-range responses, U-238 fission and the flux, get bounded record weights),
#          36 replicas at 10 MWd/kgHM; compared with c21r (the same without the mixture) and the 48 analog replicas,
#          with each response's whole-fuel offset from analog in per cent (the U-238 fission offset)
#   bash overnight20_slurm.sh
set -e
: "${HPC_PROJECT:?}"; : "${HPC_ENV:?}"; : "${RMCDIR:?}"
here=$(cd "$(dirname "$0")" && pwd)
part=""; [ -n "$HPC_PARTITION" ] && part="--partition $HPC_PARTITION"
O=$RMCDIR/hpc_out22; mkdir -p $here/logs $O
CF=$RMCDIR/openmc-cf; GW=$RMCDIR/openmc-gcl
sha=$(git -C $CF rev-parse HEAD)
[ -f $GW/openmc/lib/libopenmc.so ] || { echo "no openmc-gcl build: run overnight14_slurm.sh first"; exit 1; }
git -C $GW checkout -q -f --detach $sha; echo "openmc-gcl at $(git -C $GW log --oneline -1)"
ver=$(git -C $CF describe --tags --abbrev=0 2>/dev/null || echo v0.15.0)
printf 'commit: %s\nnode: %s\ndescribe-name: %s\n' $sha $sha $ver > $GW/.git_archival.txt
gitexe=$(command -v git)
( source $HPC_ENV; cd $GW && cmake -S . -B build -DGIT_EXECUTABLE=$gitexe > $here/logs/rmc_r22configure.out 2>&1 ) \
  || { echo "configure failed: see $here/logs/rmc_r22configure.out"; exit 1; }
H=$GW/examples/rmc/campaign/hpc
CLEAN="unset WT RMCDIR CAMPAIGN THEORY ROOT RMC_ROOT RMC_FUEL_COMP RMC_RESPONSES RMC_RESP_MIX"
common="--nodes 1 --exclusive --mem 0 --wckey $HPC_PROJECT $part"
FN=$RMCDIR/fieldnode_g30; DEP=$RMCDIR/dep_g30
RESP="U235:f,U235:a,U238:f,U238:a,Pu239:f,Pu239:a,Pu240:a,Pu241:f,Pu241:a,Xe135:a,Sm149:a,flux"
NODE="export RMC_ROOT=$FN/vwork RMC_FUEL_COMP=$DEP/node_lib.json RMC_RESPONSES=$RESP OMP_NUM_THREADS=1"
sub() { local d=""; [ -n "$3" ] && d="--dependency $3"
  sbatch --parsable $d $common --time $2 --job-name $1 --output $here/logs/$1.out --wrap "$4"; }
SARGS='--qoi-capture U238 --qoi-alloc 8 256 --const-fixed $ROOT/g30/const_fixed_u238_resp.json --qoi-lanes $ROOT/g30/r2 $LN --qoi-lanes-primary --lr-lhs 12 --lr-rays 60 --lr-K 12 --lr-sites 24 --hybrid 16 1 12000 16 --field-p1 $ROOT/g30/cc_p1/q1_sub.npz --lr-fcur $ROOT/g30/cc_p1/control_J.npy --gcl'
jb=$(sub rmc_r22build 02:00:00 "" "
  set -e; source $HPC_ENV; $CLEAN; export OMP_NUM_THREADS=1; cd $GW
  cmake --build build -j24
  test -f openmc/lib/libopenmc.so
  $NODE; source examples/rmc/campaign/local_env.sh; cd examples/rmc
  rm -f \$ROOT/g30/tq/r22rsmoke.json
  bash production/run_g30.sh r22rsmoke --seed-base 994 $SARGS --run-name r22rsmoke --inactive 3 --active 4 --balance-reset 2
  test -f \$ROOT/g30/tq/r22rsmoke.json
  grep -q 'responses on the QOI lanes' \$ROOT/g30/tq/r22rsmoke.log
  ! grep -q 'resp mix: no proposal' \$ROOT/g30/tq/r22rsmoke.log
  echo 'build and response smoke ok'")
echo "build + response smoke: job $jb"
ids=""
for r in "101 112" "113 124" "125 136"; do set -- $r
  j=$(sub rmc_c22r_$1 36:00:00 "afterok:$jb" "source $HPC_ENV; $CLEAN; $NODE; bash $GW/examples/rmc/campaign/run_campaign.sh c22r $1 $2 12")
  echo "c22r $1-$2: job $j"; ids="$ids:$j"
done
j=$(sbatch --parsable --dependency afterany$ids --nodes 1 --ntasks 1 --cpus-per-task 4 --mem 160G \
    --wckey $HPC_PROJECT $part --time 04:00:00 --job-name rmc_r22sum --output $here/logs/r22sum_%j.out \
    --wrap "source $HPC_ENV; $CLEAN; bash $H/round22a_summary.sh")
echo "summary: job $j (runs after the others)"
