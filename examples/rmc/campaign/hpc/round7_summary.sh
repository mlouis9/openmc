#!/bin/bash
# Analyses of round 7 into $RMCDIR/hpc_out5/report_round7.txt.
source "$(cd "$(dirname "$0")/.." && pwd)/local_env.sh"
O=$RMCDIR/hpc_out5; P=$RMCDIR/hpc_out4; R=$O/report_round7.txt
cd $WT/examples/rmc
: > $R
echo "######## T1 (current-carrying field), snapshot level: mass, noise-free power and noise by class" >> $R
$PYTHON gates/snapshot_compare.py $O/t1_base $O/t1_p1 $O/t1_p1p2 >> $R 2>&1
for v in t1_base t1_p1 t1_p1p2; do echo "#### angular moments, $v" >> $R; $PYTHON gates/angular_moments.py $O/$v >> $R 2>&1; done
echo "######## lattice-control directions (128 = round 6 lines_*), same states" >> $R
$PYTHON gates/snapshot_compare.py $P/lines_16 $O/mg512_M16 $O/mg2048_M16 >> $R 2>&1
$PYTHON gates/snapshot_compare.py $P/lines_64 $O/mg512_M64 $O/mg2048_M64 >> $R 2>&1
echo "######## production length" >> $R
$PYTHON campaign/hpc/summarize.py $ROOT/g30/tq $O d12mg512L d12mg2048L d12P1L >> $R 2>&1
for c in d12L iidL2; do [ -f $O/hpc_$c.npz ] || cp $P/hpc_$c.npz $O/ 2>/dev/null || true; done
echo "######## exact injection control, table from iidL2" >> $R
$PYTHON gates/hpc_control.py $O d12L d12mg512L d12mg2048L d12P1L --law iidL2 >> $R 2>&1
echo "######## laboratory A2" >> $R
$PYTHON theory_lab/analyze_campaign.py $RMCDIR/theory_lab/mc >> $R 2>&1
du -sh $O; head -100 $R
