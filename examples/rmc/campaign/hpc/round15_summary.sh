#!/bin/bash
# Round 15 summary into $RMCDIR/hpc_out13/report_round15.txt.
source "$(cd "$(dirname "$0")/.." && pwd)/local_env.sh"
O=$RMCDIR/hpc_out13; R=$O/report_round15.txt; A=$RMCDIR/hpc_out3/analog
cd $WT/examples/rmc
: > $R
$PYTHON campaign/hpc/summarize.py $ROOT/g30/tq $O d12P1GL d12P1r120GL d12P1t10L d12P1t20L >> $R 2>&1
cp -n $RMCDIR/hpc_out6/hpc_iidP1L.npz $O/ 2>/dev/null || true
echo "######## geometric control lanes, applied offline (proxy means: leave-one-out over both configurations)" >> $R
$PYTHON gates/gcl_control.py $O $O/hpc_d12P1GL.npz $O/hpc_d12P1r120GL.npz >> $R 2>&1
echo "######## whole-fuel exact control" >> $R
$PYTHON gates/hpc_control.py $O d12P1GL d12P1GLGC d12P1r120GL d12P1r120GLGC d12P1t10L d12P1t20L --law iidP1L >> $R 2>&1
echo "######## per-region variance by part" >> $R
$PYTHON gates/region_parts.py $RMCDIR/hpc_out5/hpc_d12P1L.npz $O/hpc_d12P1GL.npz $O/hpc_d12P1GLGC.npz $O/hpc_d12P1r120GL.npz $O/hpc_d12P1r120GLGC.npz $O/hpc_d12P1t10L.npz $O/hpc_d12P1t20L.npz >> $R 2>&1
echo "######## dead zone: mean against d12P1L (bias check)" >> $R
$PYTHON - >> $R 2>&1 <<PY
import numpy as np
ref = np.load('$RMCDIR/hpc_out5/hpc_d12P1L.npz')['R']
for c in ('d12P1t10L', 'd12P1t20L', 'd12P1GL'):
    x = np.load('$O/hpc_' + c + '.npz')['R']
    d = x.mean() - ref.mean(); s = np.sqrt(x.var(ddof=1) / len(x) + ref.var(ddof=1) / len(ref))
    print(f'{c}: R {x.mean():.6f} against d12P1L {ref.mean():.6f}: {d / s:+.2f} sd ({d / ref.mean() * 1e5:+.1f} pcm)')
PY
echo "######## against analog at 12 per node, with regional controls" >> $R
export ANALOG_GLOB='an_n1ml12_s*.json'
$PYTHON gates/region_compare.py $A $RMCDIR/hpc_out5/hpc_d12P1L.npz $O/hpc_d12P1GL.npz $O/hpc_d12P1GLGC.npz $O/hpc_d12P1r120GL.npz $O/hpc_d12P1r120GLGC.npz $O/hpc_d12P1t10L.npz $O/hpc_d12P1t20L.npz --law $O/hpc_iidP1L.npz >> $R 2>&1
cat $R
