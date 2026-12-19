#!/bin/bash
# Round 14 summary into $RMCDIR/hpc_out12/report_round14.txt.
source "$(cd "$(dirname "$0")/.." && pwd)/local_env.sh"
O=$RMCDIR/hpc_out12; R=$O/report_round14.txt
cd $WT/examples/rmc
: > $R
cfgs=""; for a in 120 250; do for b in 8 32; do for c in 4 16; do for d in 6 24; do cfgs="$cfgs facR${a}s${b}K${c}Z${d}"; done; done; done; done
$PYTHON campaign/hpc/summarize.py $ROOT/g30/tq $O $cfgs >> $R 2>&1
echo "######## per-region variance by part" >> $R
$PYTHON gates/region_parts.py $O/hpc_facR*.npz >> $R 2>&1
echo "######## factorial model and allocation" >> $R
$PYTHON gates/factorial.py $O >> $R 2>&1
cat $R
