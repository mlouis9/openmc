#!/bin/bash
# Round 29 summary into $RMCDIR/hpc_out29/report_round29.txt (safe to rerun; parts still missing are named).
here=$(cd "$(dirname "$0")" && pwd)
unset WT RMCDIR CAMPAIGN THEORY ROOT RMC_ROOT RMC_FUEL_COMP RMC_RESPONSES RMC_RESP_MIX RMC_XS RMC_PHYSICS RMC_LAT RMC_CELLS BAL_LAW
source $here/../local_env.sh
O=$RMCDIR/hpc_out29; R=$O/report_round29.txt; A=$RMCDIR/hpc_out3/analog; G=$ROOT/g30/cc_p1/gcl_geom.npz
SRC=$RMCDIR/hpc_out17/hpc_c16cGF.npz; IND=$RMCDIR/hpc_out21/hpc_c21pGF.npz; P26=$RMCDIR/hpc_out26; P27=$RMCDIR/hpc_out27
for f in $SRC $RMCDIR/hpc_out16/hpc_c16cGF.npz $RMCDIR/hpc_out15/hpc_c16cGF.npz; do [ -f $f ] && { SRC=$f; break; }; done
FN=$RMCDIR/fieldnode_g30/vwork; WR=$RMCDIR/scope_ws/vwork
cd $WT/examples/rmc
: > $R
sec() { echo "################ $1" >> $R; }
sec "L: laws and constants from sweeps"
for f in g30_d g30_p node_d node_p water_d; do [ -f $O/law/$f.txt ] && { echo "== $f"; cat $O/law/$f.txt; } >> $R || echo "missing: law $f" >> $R; done
sec "A, C: the graphite pin"
C="c25_bhj_s_d c25_bhj_Z6_B50_s_d c25_bhj_Z4_B30_s_d"
$PYTHON campaign/hpc/summarize.py $ROOT/g30/tq $O $C >> $R 2>&1
T=""
for c in $C; do
  if [ -f $O/hpc_$c.npz ]; then
    $PYTHON gates/gcl_control.py $O $O/hpc_$c.npz --kbar $G > $O/gcl_$c.txt 2>&1
    [ -f $O/hpc_${c}GF.npz ] && T="$T $O/hpc_${c}GF.npz" || echo "no control pack for $c, see gcl_$c.txt" >> $R
  else echo "missing: $c" >> $R; fi
done
X=""; for f in $P27/hpc_c25_n_s_dGF.npz $P27/hpc_c25_bhj_sGF.npz; do [ -f $f ] && X="$X $f"; done
$PYTHON gates/bal_analyze.py --base $SRC $IND -- $T $X >> $R 2>&1
for f in $T; do ANALOG_GLOB='an_n1ml12_s*.json' $PYTHON gates/region_compare.py $A $f >> $R 2>&1; done
sec "A, C: capture and k with the sweeps' law against the same field without balancing (round 27) and analog"
for f in $T; do echo "$(basename $f)" >> $R; $PYTHON gates/field_pair.py $f $P27/hpc_c25_n_s_dGF.npz --analog $A 'an_n1ml12_s*.json' >> $R 2>&1; done
sec "B: depletion responses at the node"
mkdir -p $O/node
$PYTHON campaign/hpc/summarize.py $FN/g30/tq $O/node c25_bhj_s_d >> $R 2>&1
if [ -f $O/node/hpc_c25_bhj_s_d.npz ]; then
  $PYTHON gates/gcl_control.py $O/node $O/node/hpc_c25_bhj_s_d.npz --kbar $G > $O/node/gcl_c25_bhj_s_d.txt 2>&1
  $PYTHON gates/gcl_responses.py $P26/analog_node 'an_n1mr26_s*.json' $O/node/hpc_c25_bhj_s_d.npz --kbar $G >> $R 2>&1
  sec "B: the unbiased field's sets pooled against analog"
  set -f; $PYTHON gates/offset_pool.py --rmc $O/node/hpc_c25_bhj_s_dRC.npz $P27/node/hpc_c25_bh_s_dRC.npz --analog $A an_n1md10r12_s*.json \
    --analog $RMCDIR/hpc_out23/analog_s1 an_n1mx23_s*.json --analog $P26/analog_node an_n1mr26_s*.json >> $R 2>&1; set +f
else echo "missing at the node" >> $R; fi
sec "D: water (the evaluable laws), against its own analog"
$PYTHON gates/scope_analyze.py $WR/water/tq water_base water_bal_bh_s water_bal_n_s_d water_bal_bhj_s_d --analog $RMCDIR/hpc_out23/analog_ws --analog-glob 'an_n1ms4_s*.json' >> $R 2>&1
cat $R
