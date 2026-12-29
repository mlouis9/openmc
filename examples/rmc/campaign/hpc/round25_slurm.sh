#!/bin/bash
# Round 25 (Slurm): pin totals. Where their variance comes from, how much of it exact balancing removes, and what a
# field with a smaller residual would give, so that the round decides whether 20x is within reach and by which route.
# Report: RMC_Pin_Totals_Report.tex. Results in $RMCDIR/hpc_out25/report_round25.txt.
#   A  exact balancing on the graphite pin (balance.py), against 144 production replicas:
#      b the comb on the sorted bank; bh with the children at their expectation; bhi with the injection's nets at a
#      six-band law; bhj at a thirty-band law fitted from bh's own logs (runs after them)
#   B  the smaller-residual oracle (--field-scale 0.3): alone, with balancing, and with balancing at a quarter of the
#      add-back states and a third of the bank; production's field at smaller allocations with balancing
#   C  round 24, the coarse rebalance to a table (c24cr, c24crE): the ceiling of any method that fixes coarse nets
#   D  the depletion node with the twelve depletion responses: bh, then bhj with the node's own law
#   E  water under the same laws: bh, then bhj with water's own law
#   F  rows of pins again, with the flights' pin crossing fixed (rounds 22b and 23 kept most flights in their own
#      pin): 16 and 64 pins, with and without the pin rebalance, and 16 with the balancing per pin (bh, bhi)
#   G  the variance budget by response (gates/value_lab.py): graphite, node, water
#   H  the frozen field's constants from 24 000 new samples (the k offset)
#   I  round 23's fission groups of 32 (whole-fuel variance 0.37 of the base from 12 replicas): 24 more replicas
#   PARTS=ABCDEFGHI bash round25_slurm.sh     (default all; every part can be submitted on its own later)
set -e
: "${HPC_PROJECT:?}"; : "${HPC_ENV:?}"; : "${RMCDIR:?}"
here=$(cd "$(dirname "$0")" && pwd)
part=""; [ -n "$HPC_PARTITION" ] && part="--partition $HPC_PARTITION"
PARTS=${PARTS:-ABCDEFGHI}
O=$RMCDIR/hpc_out25; mkdir -p $here/logs $O/law
CF=$RMCDIR/openmc-cf; GW=$RMCDIR/openmc-bal
sha=$(git -C $CF rev-parse HEAD)
if [ -d $GW ]; then git -C $GW checkout -q -f --detach $sha; else git -C $CF worktree add --detach $GW $sha; fi
echo "openmc-bal at $(git -C $GW log --oneline -1)"
ver=$(git -C $CF describe --tags --abbrev=0 2>/dev/null || echo v0.15.0)
printf 'commit: %s\nnode: %s\ndescribe-name: %s\n' $sha $sha $ver > $GW/.git_archival.txt
gitexe=$(command -v git)
( source $HPC_ENV; cd $GW && cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo -DOPENMC_USE_OPENMP=off -DOPENMC_USE_MPI=off \
    -DHDF5_ROOT=$CONDA_PREFIX -DCMAKE_PREFIX_PATH=$CONDA_PREFIX -DCMAKE_CXX_COMPILER=${CXX:-g++} -DCMAKE_C_COMPILER=${CC:-gcc} \
    -DGIT_EXECUTABLE=$gitexe > $here/logs/rmc_r25configure.out 2>&1 ) \
  || { echo "configure failed: see $here/logs/rmc_r25configure.out"; exit 1; }
SRC=""
for f in $RMCDIR/hpc_out17/hpc_c16cGF.npz $RMCDIR/hpc_out16/hpc_c16cGF.npz $RMCDIR/hpc_out15/hpc_c16cGF.npz; do
  [ -f $f ] && { SRC=$f; break; }
done
[ -n "$SRC" ] || { echo "no hpc_c16cGF.npz in hpc_out15-17 (round 17's c16c replicas)"; exit 1; }
IND=$RMCDIR/hpc_out21/hpc_c21pGF.npz
H=$GW/examples/rmc/campaign/hpc; RC=$GW/examples/rmc/campaign/run_campaign.sh
CLEAN="unset WT RMCDIR CAMPAIGN THEORY ROOT RMC_ROOT RMC_FUEL_COMP RMC_RESPONSES RMC_RESP_MIX RMC_ROW_CHECK BPP ACT RMC_XS RMC_PHYSICS RMC_LAT RMC_MODERATOR RMC_PITCH RMC_MESH_N RMC_CELL_REBAL RMC_CELL_REBAL_MODE RMC_CELLS CELL_LOG SCOPE_EXTRA RMC_VALUE_LAB VL_EXTRA VL_R"
common="--nodes 1 --exclusive --mem 0 --wckey $HPC_PROJECT $part"
sub() { local d=""; [ -n "$3" ] && d="--dependency $3"
  sbatch --parsable $d $common --time $2 --job-name $1 --output $here/logs/$1.out --wrap "$4"; }
FN=$RMCDIR/fieldnode_g30; DEP=$RMCDIR/dep_g30; WXS=$RMCDIR/hpc_out23/xs_water_simple.xml; WR=$RMCDIR/scope_ws/vwork
RESP="U235:f,U235:a,U238:f,U238:a,Pu239:f,Pu239:a,Pu240:a,Pu241:f,Pu241:a,Xe135:a,Sm149:a,flux"
NODE="export RMC_ROOT=$FN/vwork RMC_FUEL_COMP=$DEP/node_lib.json RMC_RESPONSES=$RESP OMP_NUM_THREADS=1"
WATER="export RMC_ROOT=$WR RMC_LAT=water RMC_PHYSICS=simple RMC_XS=$WXS OMP_NUM_THREADS=1"
SARGS='--qoi-capture U238 --qoi-alloc 8 256 --const-fixed $ROOT/g30/const_fixed_u238.json --qoi-lanes $ROOT/g30/r2 $LN --qoi-lanes-primary --lr-lhs 12 --lr-rays 60 --lr-K 12 --lr-sites 24 --hybrid 16 1 3000 16 --field-p1 $ROOT/g30/cc_p1/q1_sub.npz --lr-fcur $ROOT/g30/cc_p1/control_J.npy --gcl'
SM='--inactive 3 --active 4 --balance-reset 2'
jb=$(sub rmc_r25build 03:00:00 "" "
  set -e; source $HPC_ENV; $CLEAN; export OMP_NUM_THREADS=1; cd $GW
  cmake --build build -j24
  test -f openmc/lib/libopenmc.so
  source examples/rmc/campaign/local_env.sh; cd examples/rmc
  mkdir -p \$ROOT/g30/cellreb \$ROOT/g30/bal
  T=\$ROOT/g30/tq; rm -f \$T/r25sm*.json \$T/r25sm*.cells.npz
  # children's expectation against 40 flights of one bank, with the comb on the sorted bank
  RMC_BAL_CHECK=5,40 bash production/run_g30.sh r25sm1 --seed-base 981 $SARGS --run-name r25sm1 $SM --balance comb,child --balance-bins 24
  grep 'balance check: chi2' \$T/r25sm1.log | tee $O/smoke_check.txt
  # the tables: round 24's cell means and the injection's six-band law
  \$PYTHON gates/cell_table.py \$ROOT/g30/cellreb/table.npz $SRC $IND | tee $O/table_check.txt
  \$PYTHON gates/cell_table.py \$ROOT/g30/cellreb/table.npz $SRC | tee -a $O/table_check.txt
  CONST=\$ROOT/g30/const_fixed_u238.json P1JSON=\$T/r25sm1.json \$PYTHON gates/balance_law.py \$ROOT/g30/bal/law.npz $SRC $IND | tee $O/law_check.txt
  # every device once: the full balancing with the oracle, round 24's rebalance, a row with the balancing per pin
  bash production/run_g30.sh r25sm2 --seed-base 982 $SARGS --run-name r25sm2 $SM --balance comb,child,inj --balance-bins 24 \
    --balance-law \$ROOT/g30/bal/law.npz --field-scale 0.3 --N-B 30000 --N-delta 30000
  RMC_CELL_REBAL=\$ROOT/g30/cellreb/table.npz bash production/run_g30.sh r25sm3 --seed-base 983 $SARGS --run-name r25sm3 $SM
  RMC_BAL_CHECK=5,40 bash production/run_g30.sh r25sm4 --seed-base 984 $SARGS --run-name r25sm4 $SM --row 4 --N-B 100000 --N-delta 100000 \
    --balance comb,child,inj --balance-bins 24 --balance-law \$ROOT/g30/bal/law.npz
  grep 'balance check: chi2' \$T/r25sm4.log | tee -a $O/smoke_check.txt
  # the gate: the children's nets agree with their expectation, in one pin and per pin of a row
  awk '/chi2.dof/ {if (\$4 + 0 > 1.8) bad = 1} END {exit bad}' $O/smoke_check.txt || { echo 'children expectation gate FAILED'; exit 1; }
  for i in 1 2 3 4; do test -f \$T/r25sm\$i.json; done
  grep -q cell_rebalance \$T/r25sm3.json
  echo 'build, tables and round 25 smoke ok'")
echo "build + tables + smoke: job $jb"
ids=""
add() { ids="$ids:$1"; }
# reps NAME FIRSTDEP HOURS REPLICAS ENV CMD: replicas in node jobs of 12; LAST holds their ids
reps() { LAST=""; local i j; for ((i = 1; i <= $4; i += 12)); do
    j=$(sub ${1}_$i $3:00:00 "$2" "source $HPC_ENV; $CLEAN; export OMP_NUM_THREADS=1; $5; $6 $i $((i + 11)) 12"); add $j; LAST="$LAST:$j"; done; }
if [[ $PARTS == *A* ]]; then
  reps rmc_r25b "afterok:$jb" 08 36 true "bash $RC c25_b"
  reps rmc_r25bh "afterok:$jb" 08 48 "export RMC_CELLS=bands" "bash $RC c25_bh"
  bhj=$LAST; reps rmc_r25bhq "afterok:$jb" 08 12 true "bash $RC c25_bh_q"; LAST=$bhj     # the difference term's energies stratified across rays
  jl=$(sub rmc_r25law30 01:00:00 "afterok$LAST" "source $HPC_ENV; $CLEAN; cd $GW/examples/rmc; source campaign/local_env.sh
    \$PYTHON campaign/hpc/summarize.py \$ROOT/g30/tq $O/law c25_bh
    RMC_CELLS=bands \$PYTHON gates/balance_law.py \$ROOT/g30/bal/law30.npz $O/law/hpc_c25_bh.npz | tee $O/law30_check.txt"); add $jl
  reps rmc_r25bhi "afterok:$jb" 08 48 true "bash $RC c25_bhi"
  reps rmc_r25bhj "afterok:$jl" 08 48 true "bash $RC c25_bhj"
  echo "A balancing: submitted"
fi
if [[ $PARTS == *B* ]]; then
  for c in n_r30 bhi_r30 bhi_r30_Z3_B30 bh_B30 bhi_Z6_B50; do
    reps rmc_r25$c "afterok:$jb" 08 36 true "bash $RC c25_$c"
  done
  echo "B oracle and allocations: submitted"
fi
if [[ $PARTS == *C* ]]; then
  reps rmc_r25cr "afterok:$jb" 08 48 true "bash $RC c24cr"
  reps rmc_r25crE "afterok:$jb" 08 36 true "bash $RC c24crE"
  echo "C round 24: submitted"
fi
if [[ $PARTS == *D* ]]; then
  reps rmc_r25node "afterok:$jb" 24 36 "$NODE; export RMC_CELLS=bands" "bash $RC c25_bh"
  jl=$(sub rmc_r25lawN 01:00:00 "afterok$LAST" "source $HPC_ENV; $CLEAN; $NODE; cd $GW/examples/rmc; source campaign/local_env.sh; mkdir -p \$ROOT/g30/bal $O/law/node
    \$PYTHON campaign/hpc/summarize.py \$ROOT/g30/tq $O/law/node c25_bh
    RMC_CELLS=bands \$PYTHON gates/balance_law.py \$ROOT/g30/bal/law30.npz $O/law/node/hpc_c25_bh.npz | tee $O/law30_node_check.txt"); add $jl
  reps rmc_r25nodej "afterok:$jl" 24 36 "$NODE" "bash $RC c25_bhj"
  echo "D depletion node: submitted"
fi
if [[ $PARTS == *E* ]]; then
  if [ -f $WR/water/cc_p1/q1_sub.npz ] && [ -f $WXS ]; then
    reps rmc_r25ws "afterok:$jb" 12 24 "$WATER; export RMC_CELLS=bands CELL_LOG=1" "bash $H/scope_runs.sh bal_bh"
    jl=$(sub rmc_r25lawW 01:00:00 "afterok$LAST" "source $HPC_ENV; $CLEAN; $WATER; cd $GW/examples/rmc; source campaign/local_env.sh; mkdir -p \$ROOT/water/bal $O/law/water
      \$PYTHON campaign/hpc/summarize.py \$ROOT/water/tq $O/law/water water_bal_bh
      RMC_CELLS=bands \$PYTHON gates/balance_law.py \$ROOT/water/bal/law30.npz $O/law/water/hpc_water_bal_bh.npz | tee $O/law30_water_check.txt"); add $jl
    reps rmc_r25wsj "afterok:$jl" 12 24 "$WATER" "bash $H/scope_runs.sh bal_bhj"
    echo "E water: submitted"
  else echo "E water: SKIPPED (round 23's water field is missing in $WR)"; fi
fi
if [[ $PARTS == *F* ]]; then
  for c in row16x row16rx row16zx row16rzx row16zxBbh row16zxBbhi; do reps rmc_r25$c "afterok:$jb" 36 12 true "bash $RC $c"; done
  reps rmc_r25row64x "afterok:$jb" 48 12 true "bash $RC row64x"
  reps rmc_r25row64rx "afterok:$jb" 48 12 true "bash $RC row64rx"
  echo "F rows: submitted"
fi
if [[ $PARTS == *G* ]]; then
  VLN="VL_EXTRA=Pu239:f,Pu239:c,Pu240:c,Pu241:f,Xe135:c,Sm149:c,U235:c"
  j=$(sub rmc_r25vl 08:00:00 "afterok:$jb" "source $HPC_ENV; $CLEAN; export OMP_NUM_THREADS=1; bash $H/round25_value.sh g30 12 $O/value"); add $j
  j=$(sub rmc_r25vlN 08:00:00 "afterok:$jb" "source $HPC_ENV; $CLEAN; $NODE; export $VLN; bash $H/round25_value.sh node 12 $O/value"); add $j
  if [ -f $WR/water/cc_p1/q1_sub.npz ] && [ -f $WXS ]; then
    j=$(sub rmc_r25vlW 08:00:00 "afterok:$jb" "source $HPC_ENV; $CLEAN; $WATER; bash $H/round25_value.sh water 12 $O/value"); add $j
  fi
  echo "G variance budgets: submitted"
fi
if [[ $PARTS == *H* ]]; then
  j=$(sub rmc_r25const 08:00:00 "afterok:$jb" "source $HPC_ENV; $CLEAN; export OMP_NUM_THREADS=1; bash $H/round25_const.sh 12 2000 $O/const"); add $j
  echo "H constants: submitted"
fi
if [[ $PARTS == *I* ]]; then
  for r in "13 24" "25 36"; do set -- $r
    j=$(sub rmc_r25fg32_$1 08:00:00 "afterok:$jb" "source $HPC_ENV; $CLEAN; export OMP_NUM_THREADS=1; bash $H/scope_runs.sh fg32 $1 $2 12"); add $j
  done
  echo "I fission groups: submitted"
fi
j=$(sbatch --parsable --dependency afterany$ids --nodes 1 --ntasks 1 --cpus-per-task 4 --mem 96G \
    --wckey $HPC_PROJECT $part --time 04:00:00 --job-name rmc_r25sum --output $here/logs/r25sum_%j.out \
    --wrap "source $HPC_ENV; $CLEAN; SRC=$SRC bash $H/round25_summary.sh")
echo "summary: job $j (runs after the others)"
