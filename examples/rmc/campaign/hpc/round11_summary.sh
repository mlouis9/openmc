#!/bin/bash
# Round 11 summary into $RMCDIR/hpc_out9/report_round11.txt.
source "$(cd "$(dirname "$0")/.." && pwd)/local_env.sh"
O=$RMCDIR/hpc_out9; R=$O/report_round11.txt; A=$RMCDIR/hpc_out3/analog
cd $WT/examples/rmc
: > $R
$PYTHON campaign/hpc/summarize.py $ROOT/g30/tq $O d12r500 d12r1k d12r2k >> $R 2>&1
ref=""; for p in $RMCDIR/hpc_out/hpc_d12.npz $RMCDIR/hpc_out2/hpc_d12L.npz; do [ -f $p ] && ref="$ref $p"; done
echo "######## per-region variance by part (d12 = 250 rays)" >> $R
$PYTHON gates/region_parts.py $ref $O/hpc_d12r500.npz $O/hpc_d12r1k.npz $O/hpc_d12r2k.npz >> $R 2>&1
echo "######## regional FOM against analog at 12 per node" >> $R
ANALOG_GLOB='an_n1ml12_s*.json' $PYTHON gates/region_compare.py $A $ref $O/hpc_d12r500.npz $O/hpc_d12r1k.npz $O/hpc_d12r2k.npz >> $R 2>&1
cat $R
