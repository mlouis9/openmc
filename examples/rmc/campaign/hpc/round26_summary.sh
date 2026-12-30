#!/bin/bash
# Round 26 summary into $RMCDIR/hpc_out26/report_round26.txt (safe to rerun; parts still missing are named).
here=$(cd "$(dirname "$0")" && pwd)
unset WT RMCDIR CAMPAIGN THEORY ROOT RMC_ROOT RMC_FUEL_COMP RMC_RESPONSES RMC_RESP_MIX RMC_XS RMC_PHYSICS RMC_LAT RMC_CELLS
source $here/../local_env.sh
O=$RMCDIR/hpc_out26; R=$O/report_round26.txt; A=$RMCDIR/hpc_out3/analog; G=$ROOT/g30/cc_p1/gcl_geom.npz
SRC=$RMCDIR/hpc_out17/hpc_c16cGF.npz; IND=$RMCDIR/hpc_out21/hpc_c21pGF.npz
for f in $SRC $RMCDIR/hpc_out16/hpc_c16cGF.npz $RMCDIR/hpc_out15/hpc_c16cGF.npz; do [ -f $f ] && { SRC=$f; break; }; done
FN=$RMCDIR/fieldnode_g30/vwork; WR=$RMCDIR/scope_ws/vwork
cd $WT/examples/rmc
: > $R
sec() { echo "################ $1" >> $R; }
sec "the lanes: size, accuracy, build time"
cat $O/snap_build.txt >> $R 2>/dev/null
C="c25_n_s c25_bh_s c25_bhi_r30_Z3_B30_s"
$PYTHON campaign/hpc/summarize.py $ROOT/g30/tq $O $C >> $R 2>&1
T=""
for c in $C; do
  if [ -f $O/hpc_$c.npz ]; then
    $PYTHON gates/gcl_control.py $O $O/hpc_$c.npz --kbar $G > $O/gcl_$c.txt 2>&1
    [ -f $O/hpc_${c}GF.npz ] && T="$T $O/hpc_${c}GF.npz" || echo "no control pack for $c, see gcl_$c.txt" >> $R
  else echo "missing: $c" >> $R; fi
done
sec "A, B: against production (round 25's runs of the same configurations without the lanes, if they are there)"
for c in c25_bh c25_bhi_r30_Z3_B30; do [ -f $RMCDIR/hpc_out25/hpc_${c}GF.npz ] && T="$T $RMCDIR/hpc_out25/hpc_${c}GF.npz"; done
$PYTHON gates/bal_analyze.py --base $SRC $IND -- $T >> $R 2>&1
for c in c25_n_s c25_bh_s; do
  [ -f $O/hpc_${c}GF.npz ] && ANALOG_GLOB='an_n1ml12_s*.json' $PYTHON gates/region_compare.py $A $O/hpc_${c}GF.npz >> $R 2>&1
done
sec "C: depletion responses at the node, against the new analog replicas"
mkdir -p $O/node
$PYTHON campaign/hpc/summarize.py $FN/g30/tq $O/node c25_bh_s >> $R 2>&1
if [ -f $O/node/hpc_c25_bh_s.npz ]; then
  $PYTHON gates/gcl_control.py $O/node $O/node/hpc_c25_bh_s.npz --kbar $G > $O/node/gcl_c25_bh_s.txt 2>&1
  $PYTHON gates/gcl_responses.py $O/analog_node 'an_n1mr26_s*.json' $O/node/hpc_c25_bh_s.npz --kbar $G >> $R 2>&1
fi
sec "C, E: every set of replicas at the node pooled (U-238 fission)"
$PYTHON gates/offset_pool.py --rmc $RMCDIR/hpc_out17/node/hpc_c19rRC.npz $RMCDIR/hpc_out21/node/hpc_c21rRC.npz $RMCDIR/hpc_out22/node/hpc_c22rRC.npz \
  $RMCDIR/hpc_out23/packs/hpc_g30x_baseRC.npz $RMCDIR/hpc_out25/node/hpc_c25_bhRC.npz $RMCDIR/hpc_out25/node/hpc_c25_bhjRC.npz $O/node/hpc_c25_bh_sRC.npz \
  --analog $A 'an_n1md10r12_s*.json' --analog $RMCDIR/hpc_out23/analog_s1 'an_n1mx23_s*.json' --analog $O/analog_node 'an_n1mr26_s*.json' >> $R 2>&1
sec "D: water"
$PYTHON gates/scope_analyze.py $WR/water/tq water_base water_bal_bh water_bal_bh_s --analog $RMCDIR/hpc_out23/analog_ws --analog-glob 'an_n1ms4_s*.json' >> $R 2>&1
cat $R
