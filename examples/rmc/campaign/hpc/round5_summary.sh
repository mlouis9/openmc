#!/bin/bash
# Analyses of round 5 into $RMCDIR/hpc_out3.
source "$(cd "$(dirname "$0")/.." && pwd)/local_env.sh"
O=$RMCDIR/hpc_out3
cd $WT/examples/rmc
: > $O/report_noise.txt
for v in base J256 norr not1 nolcv nocone; do
  pairs=""
  for s in $O/noise_$v/pod_*.npz; do i=$(basename $s .npz); i=${i#pod_}; pairs="$pairs $s=$O/noise_$v/hd_${i}_001.npz"; done
  echo "######## variant $v" >> $O/report_noise.txt
  $PYTHON gates/pod_defect_analyze.py $pairs >> $O/report_noise.txt 2>&1
done
$PYTHON campaign/hpc/summarize.py $ROOT/g30/tq $O d12N4L > $O/report_d12N4L.txt 2>&1
$PYTHON gates/hpc_control.py $O d12N4L --law iidN4 >> $O/report_d12N4L.txt 2>&1
du -sh $O; grep -A1 "weight: flat" $O/report_noise.txt | head -30; cat $O/report_d12N4L.txt
