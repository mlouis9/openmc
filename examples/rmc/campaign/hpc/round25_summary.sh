#!/bin/bash
# Round 25 summary into $RMCDIR/hpc_out25/report_round25.txt (safe to rerun: parts still missing are named).
here=$(cd "$(dirname "$0")" && pwd)
unset WT RMCDIR CAMPAIGN THEORY ROOT RMC_ROOT RMC_FUEL_COMP RMC_RESPONSES RMC_RESP_MIX RMC_XS RMC_PHYSICS RMC_LAT RMC_CELLS
source $here/../local_env.sh
O=$RMCDIR/hpc_out25; R=$O/report_round25.txt; A=$RMCDIR/hpc_out3/analog; G=$ROOT/g30/cc_p1/gcl_geom.npz
SRC=${SRC:-$RMCDIR/hpc_out17/hpc_c16cGF.npz}; IND=$RMCDIR/hpc_out21/hpc_c21pGF.npz
FN=$RMCDIR/fieldnode_g30/vwork; WR=$RMCDIR/scope_ws/vwork
cd $WT/examples/rmc
: > $R
sec() { echo "################ $1" >> $R; }
sec "smoke: the children's expectation; the tables and the injection's laws"
cat $O/smoke_check.txt $O/law_check.txt $O/law30_check.txt $O/law30_node_check.txt $O/law30_water_check.txt $O/table_check.txt >> $R 2>/dev/null
C="c25_b c25_bh c25_bh_q c25_bhi c25_bhj c25_n_r30 c25_bhi_r30 c25_bhi_r30_Z3_B30 c25_bh_B30 c25_bhi_Z6_B50 c24cr c24crE"
sec "replicas (graphite pin)"
$PYTHON campaign/hpc/summarize.py $ROOT/g30/tq $O $C >> $R 2>&1
T=""
for c in $C; do
  if [ -f $O/hpc_$c.npz ]; then
    $PYTHON gates/gcl_control.py $O $O/hpc_$c.npz --kbar $G > $O/gcl_$c.txt 2>&1
    [ -f $O/hpc_${c}GF.npz ] && T="$T $O/hpc_${c}GF.npz"
  else echo "missing: $c" >> $R; fi
done
sec "A, B, C: balancing, oracle, round 24's table, against production"
$PYTHON gates/bal_analyze.py --base $SRC $IND -- $T >> $R 2>&1
sec "C: round 24's own analysis"
M=""; TT=""
for c in c24cr:cells c24crE:tagE; do f=$O/hpc_${c%%:*}GF.npz; [ -f $f ] && { TT="$TT $f"; M="$M ${c##*:}"; }; done
[ -n "$TT" ] && $PYTHON gates/cellreb_analyze.py --base $SRC $IND --indep $IND --table $ROOT/g30/cellreb/table.npz --modes $M -- $TT >> $R 2>&1
sec "A: balanced production against analog, by region"
for c in c25_bh c25_bhi c25_bhj; do
  [ -f $O/hpc_${c}GF.npz ] && ANALOG_GLOB='an_n1ml12_s*.json' $PYTHON gates/region_compare.py $A $O/hpc_${c}GF.npz >> $R 2>&1
done
sec "D: depletion responses at the node"
mkdir -p $O/node
$PYTHON campaign/hpc/summarize.py $FN/g30/tq $O/node c25_bh c25_bhj >> $R 2>&1
for c in c25_bh c25_bhj; do
  if [ -f $O/node/hpc_$c.npz ]; then
    $PYTHON gates/gcl_control.py $O/node $O/node/hpc_$c.npz --kbar $G > $O/node/gcl_$c.txt 2>&1
    $PYTHON gates/gcl_responses.py $A 'an_n1md10r12_s*.json' $O/node/hpc_$c.npz --kbar $G >> $R 2>&1
  else echo "missing: node $c" >> $R; fi
done
sec "E: water (the evaluable laws), against its own analog"
$PYTHON gates/scope_analyze.py $WR/water/tq water_base water_bal_bh water_bal_bhj --analog $RMCDIR/hpc_out23/analog_ws --analog-glob 'an_n1ms4_s*.json' >> $R 2>&1
sec "F: rows of 16"
$PYTHON gates/row_analyze.py $ROOT/g30/tq --analog $RMCDIR/hpc_out23/lattice_rb --configs row1 row16 row16r row16z row16rz row64 row64r row16x row16rx row16zx row16rzx row16zxBbh row16zxBbhi row64x row64rx >> $R 2>&1
sec "G: variance budgets (gates/value_lab.py)"
for w in g30 node water; do
  f=$(ls $O/value/$w/v*_3[45].npz 2>/dev/null)
  if [ -n "$f" ]; then echo "---- $w" >> $R; $PYTHON gates/value_lab.py $f >> $R 2>&1; else echo "missing: $w" >> $R; fi
done
sec "H: the frozen field's constants and the k offset"
f=$(ls $O/const/const_*.json 2>/dev/null)
[ -n "$f" ] && $PYTHON gates/const_merge.py $ROOT/g30/const_fixed_u238.json $O/const_pooled.json $f >> $R 2>&1 || echo "missing" >> $R
sec "I: fission groups of 32 (240 generations, without control lanes)"
$PYTHON gates/scope_analyze.py $ROOT/g30/tq g30_base g30_fg32 --analog $A --analog-glob 'an_n1ml12_s*.json' >> $R 2>&1
cat $R
