#!/bin/bash
# Analyses of round 3 into $RMCDIR/hpc_out3 (report_pod.txt, report_analog.txt).
source "$(cd "$(dirname "$0")/.." && pwd)/local_env.sh"
O=$RMCDIR/hpc_out3
cd $WT/examples/rmc
pairs=""
for s in $O/pod/pod_*.npz; do i=$(basename $s .npz); i=${i#pod_}; pairs="$pairs $s=$O/pod/hd_${i}_001.npz"; done
iid=""; [ -f $RMCDIR/hpc_out/hpc_iid.npz ] && iid="--iid $RMCDIR/hpc_out/hpc_iid.npz"
$PYTHON gates/pod_defect_analyze.py $pairs $iid > $O/report_pod.txt 2>&1
$PYTHON campaign/hpc/analog_summary.py $O/analog > $O/report_analog.txt 2>&1
du -sh $O; cat $O/report_analog.txt; head -4 $O/report_pod.txt
