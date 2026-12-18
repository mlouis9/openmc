#!/bin/bash
# Analyses of round 8 into $RMCDIR/hpc_out6/report_round8.txt.
source "$(cd "$(dirname "$0")/.." && pwd)/local_env.sh"
O=$RMCDIR/hpc_out6; R=$O/report_round8.txt
cd $WT/examples/rmc
: > $R
echo "######## production length" >> $R
$PYTHON campaign/hpc/summarize.py $ROOT/g30/tq $O d12P1mgL iidP1mgL iidP1L d12mg2048L2 >> $R 2>&1
for c in d12L d12mg2048L d12P1L iidL2; do [ -f $O/hpc_$c.npz ] || cp $RMCDIR/hpc_out5/hpc_$c.npz $O/ 2>/dev/null || true; done
echo "######## exact injection control, each table from the same field" >> $R
$PYTHON gates/hpc_control.py $O d12P1mgL --law iidP1mgL >> $R 2>&1
$PYTHON gates/hpc_control.py $O d12P1L --law iidP1L >> $R 2>&1
$PYTHON gates/hpc_control.py $O d12mg2048L2 d12mg2048L d12L --law iidL2 >> $R 2>&1
echo "######## cross-check: the P1 tables applied to each other's configuration" >> $R
$PYTHON gates/hpc_control.py $O d12P1L --law iidP1mgL >> $R 2>&1
du -sh $O; cat $R
