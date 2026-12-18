#!/bin/bash
# Round 10 summary into $RMCDIR/hpc_out8/report_round10.txt.
source "$(cd "$(dirname "$0")/.." && pwd)/local_env.sh"
O=$RMCDIR/hpc_out8; R=$O/report_round10.txt; A=$RMCDIR/hpc_out3/analog
cd $WT/examples/rmc
: > $R
pk() { for p in "$@"; do [ -f $p ] && echo -n " $p"; done; }
prod="$(pk $RMCDIR/hpc_out2/hpc_d12L.npz $RMCDIR/hpc_out4/hpc_d12S24kL.npz $RMCDIR/hpc_out5/hpc_d12mg2048L.npz $RMCDIR/hpc_out6/hpc_d12mg2048L2.npz)"
p1="$(pk $RMCDIR/hpc_out5/hpc_d12P1L.npz)"; p1mg="$(pk $RMCDIR/hpc_out6/hpc_d12P1mgL.npz)"
for tag in l12 ""; do
  echo "######## analog set an_n1m${tag}_s*.json $( [ -n "$tag" ] && echo '(12 per node, like RMC)' || echo '(96 per node, round 9)')" >> $R
  export ANALOG_GLOB="an_n1m${tag}_s*.json"
  [ $(ls $A/$ANALOG_GLOB 2>/dev/null | wc -l) -gt 10 ] || { echo "  missing" >> $R; continue; }
  echo "#### production field (control table iidL2)" >> $R
  $PYTHON gates/region_compare.py $A $prod --law $RMCDIR/hpc_out6/hpc_iidL2.npz >> $R 2>&1
  [ -n "$p1" ] && { echo "#### current-carrying field (table iidP1L)" >> $R; $PYTHON gates/region_compare.py $A $p1 --law $RMCDIR/hpc_out6/hpc_iidP1L.npz >> $R 2>&1; }
  [ -n "$p1mg" ] && { echo "#### current-carrying field + 2048 directions (table iidP1mgL)" >> $R; $PYTHON gates/region_compare.py $A $p1mg --law $RMCDIR/hpc_out6/hpc_iidP1mgL.npz >> $R 2>&1; }
done
cat $R
