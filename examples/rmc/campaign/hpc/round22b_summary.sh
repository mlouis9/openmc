#!/bin/bash
# Round 22b summary (the lattice scaling study, residual Monte Carlo half) into $RMCDIR/hpc_out22/report_round22b.txt.
here=$(cd "$(dirname "$0")" && pwd)
unset WT RMCDIR CAMPAIGN THEORY ROOT RMC_ROOT RMC_FUEL_COMP RMC_RESPONSES RMC_RESP_MIX RMC_ROW_CHECK BPP ACT
source $here/../local_env.sh
O=$RMCDIR/hpc_out22; R=$O/report_round22b.txt; T=$ROOT/g30/tq
cd $WT/examples/rmc
: > $R
echo "################ geometry check and smoke runs" >> $R
grep -h 'row check' $T/rowsmoke4.log >> $R 2>&1
for s in rowsmoke1 rowsmoke4 rowsmoke4r; do echo "-- $s"; grep -E ' gen +[0-9]+ ' $T/$s.log | tail -n 2; done >> $R 2>&1
echo "################ analog rows (round 21)" >> $R
$PYTHON gates/lattice_analyze.py $RMCDIR/hpc_out21/lattice >> $R 2>&1
echo "################ residual Monte Carlo rows" >> $R
$PYTHON gates/row_analyze.py $T --analog $RMCDIR/hpc_out21/lattice >> $R 2>&1
echo "################ failures" >> $R
for c in row1 row16 row16r row64 row64r; do
  n=$(ls $T/${c}c*.json 2>/dev/null | wc -l); echo "$c: $n runs"
  for f in $T/${c}c*.log; do [ -f "${f%.log}.json" ] || { echo "  no result: $f"; tail -n 3 $f; }; done
done >> $R 2>&1
mkdir -p $O/rows; cp $T/row*c*.json $T/row*c*.row.npz $O/rows/ 2>/dev/null || true
cat $R
