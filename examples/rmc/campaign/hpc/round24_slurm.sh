#!/bin/bash
# Round 24 (Slurm): the slow coarse mode as the whole-fuel limit. The single pin's bank is moved, before every comb,
# to a fixed table of its mean signed weight per coarse cell (cellrebal.py; table: gates/cell_table.py from round
# 17's 108 c16c replicas). If the whole fuel's excess variance is the bank's coarse content wandering (the conserved
# scattering weight, lambda = 0.995 per collision generation), pinning that content removes it; regions, set by the
# add-back states' first flights, gain little. Predictions (28 Dec, from the regression of the bank tally on the
# incoming bank's coarse content in 144 production replicas, the remainder's own correlation included):
#   c24cr  (84 cells: tag x 6 energy bands x 7 radial classes)  whole fuel x0.22, median region x0.80 (variance)
#   c24crE (12 cells: tag x energy band)                        whole fuel x0.27, median region x0.82
# Refuted if the whole fuel's variance ratio of c24cr is above 0.5. Bias: within 2 standard errors of round 21's
# c21p (independent of the table), the table's error included. Results in $RMCDIR/hpc_out24/report_round24.txt.
#   bash round24_slurm.sh
set -e
: "${HPC_PROJECT:?}"; : "${HPC_ENV:?}"; : "${RMCDIR:?}"
here=$(cd "$(dirname "$0")" && pwd)
part=""; [ -n "$HPC_PARTITION" ] && part="--partition $HPC_PARTITION"
O=$RMCDIR/hpc_out24; mkdir -p $here/logs $O
CF=$RMCDIR/openmc-cf; GW=$RMCDIR/openmc-cellrb
sha=$(git -C $CF rev-parse HEAD)
if [ -d $GW ]; then git -C $GW checkout -q -f --detach $sha; else git -C $CF worktree add --detach $GW $sha; fi
echo "openmc-cellrb at $(git -C $GW log --oneline -1)"
ver=$(git -C $CF describe --tags --abbrev=0 2>/dev/null || echo v0.15.0)
printf 'commit: %s\nnode: %s\ndescribe-name: %s\n' $sha $sha $ver > $GW/.git_archival.txt
gitexe=$(command -v git)
( source $HPC_ENV; cd $GW && cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo -DOPENMC_USE_OPENMP=off -DOPENMC_USE_MPI=off \
    -DHDF5_ROOT=$CONDA_PREFIX -DCMAKE_PREFIX_PATH=$CONDA_PREFIX -DCMAKE_CXX_COMPILER=${CXX:-g++} -DCMAKE_C_COMPILER=${CC:-gcc} \
    -DGIT_EXECUTABLE=$gitexe > $here/logs/rmc_r24configure.out 2>&1 ) \
  || { echo "configure failed: see $here/logs/rmc_r24configure.out"; exit 1; }
# the table's source: round 17's 108 c16c replicas (any of the hand-offs that hold them)
SRC=""
for f in $RMCDIR/hpc_out17/hpc_c16cGF.npz $RMCDIR/hpc_out16/hpc_c16cGF.npz $RMCDIR/hpc_out15/hpc_c16cGF.npz; do
  [ -f $f ] && { SRC=$f; break; }
done
[ -n "$SRC" ] || { echo "no hpc_c16cGF.npz in hpc_out15-17 (round 17's c16c replicas)"; exit 1; }
echo "table source: $SRC"
H=$GW/examples/rmc/campaign/hpc
CLEAN="unset WT RMCDIR CAMPAIGN THEORY ROOT RMC_ROOT RMC_FUEL_COMP RMC_RESPONSES RMC_RESP_MIX RMC_ROW_CHECK BPP ACT RMC_XS RMC_PHYSICS RMC_LAT RMC_CELL_REBAL RMC_CELL_REBAL_MODE"
common="--nodes 1 --exclusive --mem 0 --wckey $HPC_PROJECT $part"
sub() { local d=""; [ -n "$3" ] && d="--dependency $3"
  sbatch --parsable $d $common --time $2 --job-name $1 --output $here/logs/$1.out --wrap "$4"; }
SARGS='--qoi-capture U238 --qoi-alloc 8 256 --const-fixed $ROOT/g30/const_fixed_u238.json --qoi-lanes $ROOT/g30/r2 $LN --qoi-lanes-primary --lr-lhs 12 --lr-rays 60 --lr-K 12 --lr-sites 24 --hybrid 16 1 12000 16 --field-p1 $ROOT/g30/cc_p1/q1_sub.npz --lr-fcur $ROOT/g30/cc_p1/control_J.npy --gcl'
SM='--inactive 3 --active 4 --balance-reset 2'
jb=$(sub rmc_r24build 03:00:00 "" "
  set -e; source $HPC_ENV; $CLEAN; export OMP_NUM_THREADS=1; cd $GW
  cmake --build build -j24
  test -f openmc/lib/libopenmc.so
  source examples/rmc/campaign/local_env.sh; cd examples/rmc
  mkdir -p \$ROOT/g30/cellreb
  \$PYTHON gates/cell_table.py \$ROOT/g30/cellreb/table.npz $SRC $RMCDIR/hpc_out21/hpc_c21pGF.npz | tee $O/table_check.txt
  \$PYTHON gates/cell_table.py \$ROOT/g30/cellreb/table.npz $SRC | tee -a $O/table_check.txt
  T=\$ROOT/g30/tq; rm -f \$T/crsmoke.json \$T/crsmoke.cells.npz
  RMC_CELL_REBAL=\$ROOT/g30/cellreb/table.npz RMC_CELL_LOG=\$T/crsmoke.cells.npz \
    bash production/run_g30.sh crsmoke --seed-base 989 $SARGS --run-name crsmoke $SM
  test -f \$T/crsmoke.json
  grep -q cell_rebalance \$T/crsmoke.json
  \$PYTHON -c \"
import json, numpy as np
r = json.load(open('\$T/crsmoke.json'))
r = r[0] if isinstance(r, list) else next((r[k][0] for k in ('replicas', 'results') if k in r), r)
c = [x['cell_rebalance'] for x in r['rows'] if x.get('cell_rebalance')]
print('rebalance smoke:', len(c), 'generations; moved', [round(x['rel_shift'], 4) for x in c], 'alpha_max', max(x['alpha_max'] for x in c), 'clipped', sum(x['clipped'] for x in c))
z = np.load('\$T/crsmoke.cells.npz'); t = np.load('\$ROOT/g30/cellreb/table.npz')['target84']
print('combed - table, last generation, relative to sum |t|:', float(np.abs(z['combed'][-1, 0] - t).sum() / np.abs(t).sum()))\"
  echo 'build and rebalance smoke ok'")
echo "build + table + smoke: job $jb"
ids=""
run() { # name, config, first, last, time
  local j; j=$(sub $1 $5 "afterok:$jb" "source $HPC_ENV; $CLEAN; export OMP_NUM_THREADS=1; bash $GW/examples/rmc/campaign/run_campaign.sh $2 $3 $4 12")
  echo "$2 $3-$4: job $j"; ids="$ids:$j"; }
run rmc_c24cr_a c24cr 1 12 08:00:00
run rmc_c24cr_b c24cr 13 24 08:00:00
run rmc_c24cr_c c24cr 25 36 08:00:00
run rmc_c24cr_d c24cr 37 48 08:00:00
run rmc_c24crE_a c24crE 1 12 08:00:00
run rmc_c24crE_b c24crE 13 24 08:00:00
run rmc_c24crE_c c24crE 25 36 08:00:00
j=$(sbatch --parsable --dependency afterany$ids --nodes 1 --ntasks 1 --cpus-per-task 4 --mem 96G \
    --wckey $HPC_PROJECT $part --time 03:00:00 --job-name rmc_r24sum --output $here/logs/r24sum_%j.out \
    --wrap "source $HPC_ENV; $CLEAN; SRC=$SRC bash $H/round24_summary.sh")
echo "summary: job $j (runs after the others)"
