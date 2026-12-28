#!/bin/bash
# Round 22b (Slurm): the lattice scaling study, residual Monte Carlo half. Rows of N identical graphite pin cells,
# reflective only at the row's ends (stage8.py --row N, row.py; the C++ row geometry in row.h): the field, the long
# rays and the injection stay in one pin, the injection is spread uniformly over the pins and the bank flies in the
# row, with every exact-cancellation path crossing the pins' faces. Per-pin U-238 capture against the analog rows of
# round 21 (hpc_out21/lattice). Results in $RMCDIR/hpc_out22/report_round22b.txt.
#   build  a separate worktree, openmc-row, at this commit (round 22a keeps running from openmc-gcl), then smoke
#          runs: a row of 4 with the strict geometry check (the same sites flown in the pin cell and in the row on the
#          same random numbers must collide identically up to the mirror), the same with the coarse rebalance, and a
#          row of 1 (the production path, unchanged)
#   row1          36 replicas of the single pin at the rows' bank per pin (25 000), 240 active generations
#   row16, row16r 24 replicas each of a row of 16 (400 000 bank particles), without and with the coarse rebalance
#   row64, row64r 12 replicas each of a row of 64 (1.6 million bank particles)
#   summary       gates/row_analyze.py: per-pin bias against the single pin, pins' spread, dominance ratio,
#                 inflation of the per-pin variance, FOM per pin and its ratio to analog's at the same N
#   bash overnight21_slurm.sh
set -e
: "${HPC_PROJECT:?}"; : "${HPC_ENV:?}"; : "${RMCDIR:?}"
here=$(cd "$(dirname "$0")" && pwd)
part=""; [ -n "$HPC_PARTITION" ] && part="--partition $HPC_PARTITION"
O=$RMCDIR/hpc_out22; mkdir -p $here/logs $O
CF=$RMCDIR/openmc-cf; GW=$RMCDIR/openmc-row
sha=$(git -C $CF rev-parse HEAD)
if [ -d $GW ]; then git -C $GW checkout -q -f --detach $sha; else git -C $CF worktree add --detach $GW $sha; fi
echo "openmc-row at $(git -C $GW log --oneline -1)"
ver=$(git -C $CF describe --tags --abbrev=0 2>/dev/null || echo v0.15.0)
printf 'commit: %s\nnode: %s\ndescribe-name: %s\n' $sha $sha $ver > $GW/.git_archival.txt
gitexe=$(command -v git)
( source $HPC_ENV; cd $GW && cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo -DOPENMC_USE_OPENMP=off -DOPENMC_USE_MPI=off \
    -DHDF5_ROOT=$CONDA_PREFIX -DCMAKE_PREFIX_PATH=$CONDA_PREFIX -DCMAKE_CXX_COMPILER=${CXX:-g++} -DCMAKE_C_COMPILER=${CC:-gcc} \
    -DGIT_EXECUTABLE=$gitexe > $here/logs/rmc_r22bconfigure.out 2>&1 ) \
  || { echo "configure failed: see $here/logs/rmc_r22bconfigure.out"; exit 1; }
H=$GW/examples/rmc/campaign/hpc
CLEAN="unset WT RMCDIR CAMPAIGN THEORY ROOT RMC_ROOT RMC_FUEL_COMP RMC_RESPONSES RMC_RESP_MIX RMC_ROW_CHECK BPP ACT"
common="--nodes 1 --exclusive --mem 0 --wckey $HPC_PROJECT $part"
sub() { local d=""; [ -n "$3" ] && d="--dependency $3"
  sbatch --parsable $d $common --time $2 --job-name $1 --output $here/logs/$1.out --wrap "$4"; }
SARGS='--qoi-capture U238 --qoi-alloc 8 256 --const-fixed $ROOT/g30/const_fixed_u238.json --qoi-lanes $ROOT/g30/r2 $LN --qoi-lanes-primary --lr-lhs 12 --lr-rays 60 --lr-K 12 --lr-sites 24 --hybrid 16 1 12000 16 --field-p1 $ROOT/g30/cc_p1/q1_sub.npz --lr-fcur $ROOT/g30/cc_p1/control_J.npy --gcl'
SM='--inactive 3 --active 4 --balance-reset 2'
jb=$(sub rmc_r22bbuild 03:00:00 "" "
  set -e; source $HPC_ENV; $CLEAN; export OMP_NUM_THREADS=1; cd $GW
  cmake --build build -j24
  test -f openmc/lib/libopenmc.so
  source examples/rmc/campaign/local_env.sh; cd examples/rmc
  T=\$ROOT/g30/tq; rm -f \$T/rowsmoke4.json \$T/rowsmoke4r.json \$T/rowsmoke1.json
  RMC_ROW_CHECK=strict bash production/run_g30.sh rowsmoke4 --seed-base 993 $SARGS --run-name rowsmoke4 $SM --row 4 --N-B 100000 --N-delta 100000
  test -f \$T/rowsmoke4.json
  grep 'row check' \$T/rowsmoke4.log
  grep -q 'row check.*PASS' \$T/rowsmoke4.log
  grep -q B_pin_whole_gen \$T/rowsmoke4.json
  bash production/run_g30.sh rowsmoke4r --seed-base 992 $SARGS --run-name rowsmoke4r $SM --row 4 --row-rebalance mean --N-B 100000 --N-delta 100000
  test -f \$T/rowsmoke4r.json
  bash production/run_g30.sh rowsmoke1 --seed-base 991 $SARGS --run-name rowsmoke1 $SM --N-B 25000 --N-delta 25000
  test -f \$T/rowsmoke1.json
  grep -E ' gen +[0-9]+ ' \$T/rowsmoke1.log | tail -n 2; grep -E ' gen +[0-9]+ ' \$T/rowsmoke4.log | tail -n 2
  echo 'build and row smoke ok'")
echo "build + row smoke: job $jb"
ids=""
run() { # name, config, first, last, time
  local j; j=$(sub $1 $5 "afterok:$jb" "source $HPC_ENV; $CLEAN; export OMP_NUM_THREADS=1; bash $GW/examples/rmc/campaign/run_campaign.sh $2 $3 $4 12")
  echo "$2 $3-$4: job $j"; ids="$ids:$j"; }
run rmc_row1_a row1 1 12 16:00:00
run rmc_row1_b row1 13 24 16:00:00
run rmc_row1_c row1 25 36 16:00:00
run rmc_row16_a row16 1 12 24:00:00
run rmc_row16_b row16 13 24 24:00:00
run rmc_row16r_a row16r 1 12 24:00:00
run rmc_row16r_b row16r 13 24 24:00:00
run rmc_row64 row64 1 12 36:00:00
run rmc_row64r row64r 1 12 36:00:00
j=$(sbatch --parsable --dependency afterany$ids --nodes 1 --ntasks 1 --cpus-per-task 4 --mem 64G \
    --wckey $HPC_PROJECT $part --time 02:00:00 --job-name rmc_r22bsum --output $here/logs/r22bsum_%j.out \
    --wrap "source $HPC_ENV; $CLEAN; bash $H/round22b_summary.sh")
echo "summary: job $j (runs after the others)"
