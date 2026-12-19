#!/bin/bash
# Round 12 summary into $RMCDIR/hpc_out10/report_round12.txt.
source "$(cd "$(dirname "$0")/.." && pwd)/local_env.sh"
O=$RMCDIR/hpc_out10; R=$O/report_round12.txt; A=$RMCDIR/hpc_out3/analog
cd $WT/examples/rmc
: > $R
$PYTHON campaign/hpc/summarize.py $ROOT/g30/tq $O d12r1kL d12P1r1kL d12P1S24kr1kL >> $R 2>&1
for c in iidL2 iidP1L; do cp -n $RMCDIR/hpc_out6/hpc_$c.npz $O/ 2>/dev/null || true; done
echo "######## whole-fuel exact control" >> $R
$PYTHON gates/hpc_control.py $O d12r1kL --law iidL2 >> $R 2>&1
$PYTHON gates/hpc_control.py $O d12P1r1kL d12P1S24kr1kL --law iidP1L >> $R 2>&1
echo "######## per-region variance by part (d12L = 250 rays, production length)" >> $R
$PYTHON gates/region_parts.py $RMCDIR/hpc_out2/hpc_d12L.npz $RMCDIR/hpc_out5/hpc_d12P1L.npz $O/hpc_d12r1kL.npz $O/hpc_d12P1r1kL.npz $O/hpc_d12P1S24kr1kL.npz >> $R 2>&1
echo "######## against analog at 12 per node, with regional controls" >> $R
export ANALOG_GLOB='an_n1ml12_s*.json'
$PYTHON gates/region_compare.py $A $RMCDIR/hpc_out2/hpc_d12L.npz $O/hpc_d12r1kL.npz --law $O/hpc_iidL2.npz >> $R 2>&1
$PYTHON gates/region_compare.py $A $RMCDIR/hpc_out5/hpc_d12P1L.npz $O/hpc_d12P1r1kL.npz $O/hpc_d12P1S24kr1kL.npz --law $O/hpc_iidP1L.npz >> $R 2>&1
cat $R
