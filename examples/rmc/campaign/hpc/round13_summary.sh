#!/bin/bash
# Round 13 summary into $RMCDIR/hpc_out11/report_round13.txt.
source "$(cd "$(dirname "$0")/.." && pwd)/local_env.sh"
O=$RMCDIR/hpc_out11; R=$O/report_round13.txt; A=$RMCDIR/hpc_out3/analog; CC=$ROOT/g30/cc_p1
cd $WT/examples/rmc
: > $R
for f in ql_A ql_B; do $PYTHON -c "import numpy as np; z=np.load('$CC/$f.npz'); print('$f', int(z['gens']), 'blocks of', int(z['rays_gen']), 'rays,', round(float(z['time'])/3600, 2), 'process-hours')" >> $R 2>&1; done
$PYTHON campaign/hpc/summarize.py $ROOT/g30/tq $O d12P1FAL d12P1FBL d12P1r90FAL d12P1r90FBL >> $R 2>&1
cp -n $RMCDIR/hpc_out6/hpc_iidP1L.npz $O/ 2>/dev/null || true
echo "######## frozen against accumulated, and the file term (250 rays, then 90)" >> $R
$PYTHON gates/frozen_file.py $O/hpc_d12P1FAL.npz $O/hpc_d12P1FBL.npz >> $R 2>&1
$PYTHON gates/frozen_file.py $O/hpc_d12P1r90FAL.npz $O/hpc_d12P1r90FBL.npz >> $R 2>&1
echo "######## whole-fuel exact control" >> $R
$PYTHON gates/hpc_control.py $O d12P1FAL d12P1FBL d12P1r90FAL d12P1r90FBL --law iidP1L >> $R 2>&1
echo "######## per-region variance by part" >> $R
$PYTHON gates/region_parts.py $RMCDIR/hpc_out5/hpc_d12P1L.npz $O/hpc_d12P1FAL.npz $O/hpc_d12P1FBL.npz $O/hpc_d12P1r90FAL.npz $O/hpc_d12P1r90FBL.npz >> $R 2>&1
echo "######## against analog at 12 per node, with regional controls (within one file: the file counted free)" >> $R
export ANALOG_GLOB='an_n1ml12_s*.json'
$PYTHON gates/region_compare.py $A $RMCDIR/hpc_out5/hpc_d12P1L.npz $O/hpc_d12P1FAL.npz $O/hpc_d12P1FBL.npz $O/hpc_d12P1r90FAL.npz $O/hpc_d12P1r90FBL.npz --law $O/hpc_iidP1L.npz >> $R 2>&1
cat $R
