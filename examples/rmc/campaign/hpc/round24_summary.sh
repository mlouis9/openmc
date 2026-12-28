#!/bin/bash
# Round 24 summary (the coarse rebalance to a table) into $RMCDIR/hpc_out24/report_round24.txt.
here=$(cd "$(dirname "$0")" && pwd)
unset WT RMCDIR CAMPAIGN THEORY ROOT RMC_ROOT RMC_FUEL_COMP RMC_RESPONSES RMC_RESP_MIX RMC_XS RMC_PHYSICS RMC_LAT
source $here/../local_env.sh
O=$RMCDIR/hpc_out24; R=$O/report_round24.txt; A=$RMCDIR/hpc_out3/analog; G=$ROOT/g30/cc_p1/gcl_geom.npz
SRC=${SRC:-$RMCDIR/hpc_out17/hpc_c16cGF.npz}; IND=$RMCDIR/hpc_out21/hpc_c21pGF.npz
cd $WT/examples/rmc
: > $R
echo "################ the table (gates/cell_table.py)" >> $R
cat $O/table_check.txt >> $R 2>/dev/null
echo "################ replicas" >> $R
$PYTHON campaign/hpc/summarize.py $ROOT/g30/tq $O c24cr c24crE >> $R 2>&1
for c in c24cr c24crE; do
  [ -f $O/hpc_$c.npz ] && $PYTHON gates/gcl_control.py $O $O/hpc_$c.npz --kbar $G >> $R 2>&1
done
echo "################ against production (variance, inflation, FOM, bias, the rebalance's moves)" >> $R
T=""; M=""
for c in c24cr:cells c24crE:tagE; do f=$O/hpc_${c%%:*}GF.npz; [ -f $f ] && { T="$T $f"; M="$M ${c##*:}"; }; done
[ -n "$T" ] && $PYTHON gates/cellreb_analyze.py --base $SRC $IND --indep $IND --table $ROOT/g30/cellreb/table.npz \
  --modes $M -- $T >> $R 2>&1
echo "################ against analog (an_n1ml12, round 10)" >> $R
for c in c24cr c24crE; do
  [ -f $O/hpc_${c}GF.npz ] && ANALOG_GLOB='an_n1ml12_s*.json' $PYTHON gates/region_compare.py $A $O/hpc_${c}GF.npz >> $R 2>&1
done
cat $R
