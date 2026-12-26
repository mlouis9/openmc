#!/bin/bash
# Round 19 summary into $RMCDIR/hpc_out17/report_round19.txt.
here=$(cd "$(dirname "$0")" && pwd)
unset WT RMCDIR CAMPAIGN THEORY ROOT RMC_ROOT RMC_FUEL_COMP RMC_RESPONSES
source $here/../local_env.sh
O=$RMCDIR/hpc_out17; R=$O/report_round19.txt; A=$RMCDIR/hpc_out3/analog; G=$ROOT/g30/cc_p1/gcl_geom.npz
FN=$RMCDIR/fieldnode_g30/vwork
cd $WT/examples/rmc
: > $R
cp -n $RMCDIR/hpc_out6/hpc_iidP1L.npz $O/ 2>/dev/null || true
cp -n $RMCDIR/hpc_out15/hpc_c16cGF.npz $O/ 2>/dev/null || true
echo "################ (a) the bank scan" >> $R
CF="c18shapeB200 c18shapeB400 c18mixB200 c18mixB400"
$PYTHON campaign/hpc/summarize.py $ROOT/g30/tq $O $CF >> $R 2>&1
GF="c16cGF"; for c in $CF; do [ -f $O/hpc_$c.npz ] && $PYTHON gates/gcl_control.py $O $O/hpc_$c.npz --kbar $G >> $R 2>&1 && GF="$GF ${c}GF"; done
$PYTHON gates/hpc_control.py $O $GF --law iidP1L >> $R 2>&1
P=""; for c in $GF; do P="$P $O/hpc_$c.npz"; done
$PYTHON gates/region_parts.py $P >> $R 2>&1
ANALOG_GLOB='an_n1ml12_s*.json' $PYTHON gates/region_compare.py $A $P --law $O/hpc_iidP1L.npz >> $R 2>&1
echo "################ (b) depletion responses at 10 MWd/kgHM" >> $R
mkdir -p $O/node
$PYTHON campaign/hpc/summarize.py $FN/g30/tq $O/node c19r >> $R 2>&1
if [ -f $O/node/hpc_c19r.npz ]; then
  $PYTHON gates/gcl_control.py $O/node $O/node/hpc_c19r.npz --kbar $G >> $R 2>&1
  ANALOG_GLOB='an_n1md10r12_s*.json' $PYTHON gates/region_compare.py $A $O/node/hpc_c19rGF.npz >> $R 2>&1
  $PYTHON gates/gcl_responses.py $A 'an_n1md10r12_s*.json' $O/node/hpc_c19r.npz --kbar $G >> $R 2>&1
fi
cat $R
