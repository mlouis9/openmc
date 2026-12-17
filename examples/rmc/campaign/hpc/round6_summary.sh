#!/bin/bash
# Analyses of round 6 into $RMCDIR/hpc_out4/report_round6.txt.
source "$(cd "$(dirname "$0")/.." && pwd)/local_env.sh"
O=$RMCDIR/hpc_out4; R=$O/report_round6.txt
cd $WT/examples/rmc
: > $R
echo "######## line scan" >> $R
$PYTHON gates/linescan_analyze.py $O >> $R 2>&1
echo "######## production-length configurations" >> $R
$PYTHON campaign/hpc/summarize.py $ROOT/g30/tq $O d12S12kL d12S24kL iidL2 >> $R 2>&1
for c in iidL d12L; do [ -f $O/hpc_$c.npz ] || cp $RMCDIR/hpc_out2/hpc_$c.npz $O/ 2>/dev/null || true; done
echo "######## exact injection control, table from iidL2 (72 x 480 generations)" >> $R
$PYTHON gates/hpc_control.py $O iidL d12L d12S12kL d12S24kL --law iidL2 >> $R 2>&1
echo "######## laboratory" >> $R
$PYTHON theory_lab/analyze_campaign.py $RMCDIR/theory_lab/mc >> $R 2>&1
$PYTHON theory_lab/analyze_campaign.py $RMCDIR/theory_lab/sweep >> $R 2>&1
echo "lab: $(ls $RMCDIR/theory_lab/mc/mc_*.json | wc -l)/256 mc, $(ls $RMCDIR/theory_lab/sweep/sweep_*.json | wc -l)/168 sweep" >> $R
du -sh $O; cat $R | head -80
