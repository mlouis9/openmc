#!/bin/bash
# Analyses of round 4 into $RMCDIR/hpc_out3.
source "$(cd "$(dirname "$0")/.." && pwd)/local_env.sh"
O=$RMCDIR/hpc_out3
cd $WT/examples/rmc
pairs=""
for s in $O/pod256/pod_*.npz; do i=$(basename $s .npz); i=${i#pod_}; pairs="$pairs $s=$O/pod256/hd_${i}_001.npz"; done
iid=""; [ -f $RMCDIR/hpc_out/hpc_iid.npz ] && iid="--iid $RMCDIR/hpc_out/hpc_iid.npz"
$PYTHON gates/pod_defect_analyze.py $pairs $iid > $O/report_pod256.txt 2>&1
$PYTHON campaign/hpc/summarize.py $ROOT/g30/tq $O iidN4 d12N4 > $O/report_N4.txt 2>&1
du -sh $O; head -3 $O/report_pod256.txt; cat $O/report_N4.txt
