#!/bin/bash
# Round 16 summary into $RMCDIR/hpc_out14/report_round16.txt.
source "$(cd "$(dirname "$0")/.." && pwd)/local_env.sh"
O=$RMCDIR/hpc_out14; R=$O/report_round16.txt; A=$RMCDIR/hpc_out3/analog; G=$ROOT/g30/cc_p1/gcl_geom.npz; P=$RMCDIR/hpc_out13
cd $WT/examples/rmc
: > $R
$PYTHON gates/gcl_file.py info $G >> $R 2>&1
$PYTHON campaign/hpc/summarize.py $ROOT/g30/tq $O c16a c16b c16c c16d >> $R 2>&1
cp -n $RMCDIR/hpc_out6/hpc_iidP1L.npz $O/ 2>/dev/null || true
echo "######## control with the geometry file's means: round 15 runs, then the candidates" >> $R
$PYTHON gates/gcl_control.py $O $P/hpc_d12P1GL.npz $P/hpc_d12P1r120GL.npz --kbar $G >> $R 2>&1
for c in c16a c16b c16c c16d; do $PYTHON gates/gcl_control.py $O $O/hpc_$c.npz --kbar $G >> $R 2>&1; done
echo "######## whole-fuel exact control" >> $R
cp -n $P/hpc_d12P1GLGC.npz $P/hpc_d12P1r120GLGC.npz $O/ 2>/dev/null || true
$PYTHON gates/hpc_control.py $O d12P1GLGC d12P1GLGF d12P1r120GLGF c16a c16aGF c16bGF c16cGF c16dGF --law iidP1L >> $R 2>&1
echo "######## per-region variance by part" >> $R
$PYTHON gates/region_parts.py $O/hpc_d12P1GLGF.npz $O/hpc_d12P1r120GLGF.npz $O/hpc_c16aGF.npz $O/hpc_c16bGF.npz $O/hpc_c16cGF.npz $O/hpc_c16dGF.npz >> $R 2>&1
echo "######## mean of the file-controlled runs against the leave-one-out control and against d12P1L" >> $R
$PYTHON - >> $R 2>&1 <<PY
import numpy as np
ref = np.load('$RMCDIR/hpc_out5/hpc_d12P1L.npz')['R']
for c in ('d12P1GLGF', 'd12P1GLGC', 'd12P1r120GLGF', 'c16aGF', 'c16bGF', 'c16cGF', 'c16dGF'):
    try:
        x = np.load('$O/hpc_' + c + '.npz')['R']
    except FileNotFoundError:
        continue
    d = x.mean() - ref.mean(); s = np.sqrt(x.var(ddof=1) / len(x) + ref.var(ddof=1) / len(ref))
    print(f'{c}: R {x.mean():.6f} against d12P1L {ref.mean():.6f}: {d / s:+.2f} sd ({d / ref.mean() * 1e5:+.1f} pcm)')
PY
echo "######## against analog at 12 per node, with regional controls" >> $R
export ANALOG_GLOB='an_n1ml12_s*.json'
$PYTHON gates/region_compare.py $A $O/hpc_d12P1GLGC.npz $O/hpc_d12P1GLGF.npz $O/hpc_d12P1r120GLGF.npz $O/hpc_c16aGF.npz $O/hpc_c16bGF.npz $O/hpc_c16cGF.npz $O/hpc_c16dGF.npz --law $O/hpc_iidP1L.npz >> $R 2>&1
cat $R
