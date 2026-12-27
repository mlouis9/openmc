#!/bin/bash
# Round 21 summary into $RMCDIR/hpc_out21/report_round21.txt.
here=$(cd "$(dirname "$0")" && pwd)
unset WT RMCDIR CAMPAIGN THEORY ROOT RMC_ROOT RMC_FUEL_COMP RMC_RESPONSES
source $here/../local_env.sh
O=$RMCDIR/hpc_out21; R=$O/report_round21.txt; A=$RMCDIR/hpc_out3/analog; G=$ROOT/g30/cc_p1/gcl_geom.npz
FN=$RMCDIR/fieldnode_g30/vwork
cd $WT/examples/rmc
mkdir -p $O/node
: > $R
cp -n $RMCDIR/hpc_out6/hpc_iidP1L.npz $O/ 2>/dev/null || true
echo "################ (p) gate P1: the region-resolved importance control on today's field" >> $R
cat $ROOT/g30/p1/blk_0.log 2>/dev/null | tail -n 3 >> $R
$PYTHON gates/p1_tables.py $O/p1_tables_check.npz $ROOT/g30/p1/blk_*.npz >> $R 2>&1 || true
$PYTHON campaign/hpc/summarize.py $ROOT/g30/tq $O c21p >> $R 2>&1
if [ -f $O/hpc_c21p.npz ]; then
  $PYTHON gates/gcl_control.py $O $O/hpc_c21p.npz --kbar $G >> $R 2>&1
  $PYTHON gates/p1_control.py $O/hpc_c21pGF.npz >> $R 2>&1
  P1_LAG=40 $PYTHON gates/p1_control.py $O/hpc_c21pGF.npz >> $R 2>&1
  $PYTHON gates/hpc_control.py $O c21pGF --law iidP1L >> $R 2>&1
  ANALOG_GLOB='an_n1ml12_s*.json' $PYTHON gates/region_compare.py $A $O/hpc_c21pGF.npz >> $R 2>&1
fi
echo "################ (r) depletion responses on the QOI lanes at 10 MWd/kgHM" >> $R
$PYTHON campaign/hpc/summarize.py $FN/g30/tq $O/node c21r >> $R 2>&1
if [ -f $O/node/hpc_c21r.npz ]; then
  $PYTHON gates/gcl_control.py $O/node $O/node/hpc_c21r.npz --kbar $G >> $R 2>&1
  ANALOG_GLOB='an_n1md10r12_s*.json' $PYTHON gates/region_compare.py $A $O/node/hpc_c21rGF.npz >> $R 2>&1
  $PYTHON gates/gcl_responses.py $A 'an_n1md10r12_s*.json' $O/node/hpc_c21r.npz --kbar $G >> $R 2>&1
fi
echo "################ (l) lattice scaling, analog: rows of pins" >> $R
$PYTHON gates/lattice_analyze.py $O/lattice >> $R 2>&1
cat $R
