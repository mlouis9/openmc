#!/bin/bash
# Round 18 summary into $RMCDIR/hpc_out16/report_round18.txt.
here=$(cd "$(dirname "$0")" && pwd)
unset WT RMCDIR CAMPAIGN THEORY ROOT RMC_ROOT RMC_FUEL_COMP
source $here/../local_env.sh
O=$RMCDIR/hpc_out16; R=$O/report_round18.txt; A=$RMCDIR/hpc_out3/analog; G=$ROOT/g30/cc_p1/gcl_geom.npz
CONFIGS=${CONFIGS:-"c18cap c18mix c18none c18capZ6 c18capZ24 c18capB50"}
cd $WT/examples/rmc
: > $R
cp -n $RMCDIR/hpc_out6/hpc_iidP1L.npz $O/ 2>/dev/null || true
# the baseline: c16c with the fission-shape table, round 17's 108 replicas if present, else round 16's 36
BASE=$RMCDIR/hpc_out15/hpc_c16cGF.npz; [ -f $BASE ] || BASE=$RMCDIR/hpc_out14/hpc_c16cGF.npz
cp -n $BASE $O/hpc_c16cGF.npz 2>/dev/null || true
export ANALOG_GLOB='an_n1ml12_s*.json'
echo "################ importance tables: capture / fission shape (m, each normalized to unit mean m^2)" >> $R
$PYTHON gates/imp_compare.py $ROOT/g30/shi_g30c.npz $ROOT/g30/shi_g30_capr.npz >> $R 2>&1
echo "################ the generation's time split (c16c, then c18cap)" >> $R
$PYTHON gates/time_breakdown.py "$ROOT/g30/tq/c16cc1[0-9][0-9].json" "$ROOT/g30/tq/c18capc1[0-9][0-9].json" >> $R 2>&1
echo "################ replicas" >> $R
$PYTHON campaign/hpc/summarize.py $ROOT/g30/tq $O $CONFIGS >> $R 2>&1
for c in $CONFIGS; do [ -f $O/hpc_$c.npz ] && $PYTHON gates/gcl_control.py $O $O/hpc_$c.npz --kbar $G >> $R 2>&1; done
GF="c16cGF"; for c in $CONFIGS; do [ -f $O/hpc_${c}GF.npz ] && GF="$GF ${c}GF"; done
$PYTHON gates/hpc_control.py $O $GF --law iidP1L >> $R 2>&1
P=""; for c in $GF; do P="$P $O/hpc_$c.npz"; done
$PYTHON gates/region_parts.py $P >> $R 2>&1
$PYTHON gates/region_compare.py $A $P --law $O/hpc_iidP1L.npz >> $R 2>&1
echo "################ scalability inputs: L and the per-generation net emission per tag (gates/fission_net.py)" >> $R
NP=""; for c in $CONFIGS; do [ -f $O/hpc_$c.npz ] && NP="$NP $O/hpc_$c.npz"; done
[ -f $O/hpc_c16c.npz ] || cp -n $RMCDIR/hpc_out14/hpc_c16c.npz $O/ 2>/dev/null || true
[ -f $O/hpc_c16c.npz ] && NP="$O/hpc_c16c.npz $NP"
$PYTHON gates/fission_net.py $NP --L-json "$O/analogL/anL_s*.json" --L 120 >> $R 2>&1
echo "################ means against c16c (exactness: the table only shapes the proposal)" >> $R
$PYTHON - >> $R 2>&1 <<PY
import numpy as np, os
b = np.load('$O/hpc_c16cGF.npz')['R']
for c in '$CONFIGS'.split():
    p = '$O/hpc_' + c + 'GF.npz'
    if not os.path.exists(p): continue
    r = np.load(p)['R']; d = r.mean() - b.mean(); s = np.sqrt(b.var(ddof=1) / len(b) + r.var(ddof=1) / len(r))
    print(f'{c}: R {r.mean():.6f} vs c16c {b.mean():.6f}: {d / s:+.2f} sd ({len(r)} and {len(b)} replicas)')
PY
cat $R
