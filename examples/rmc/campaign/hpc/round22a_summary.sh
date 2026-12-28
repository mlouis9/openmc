#!/bin/bash
# Round 22a summary into $RMCDIR/hpc_out22/report_round22a.txt.
here=$(cd "$(dirname "$0")" && pwd)
unset WT RMCDIR CAMPAIGN THEORY ROOT RMC_ROOT RMC_FUEL_COMP RMC_RESPONSES RMC_RESP_MIX
source $here/../local_env.sh
O=$RMCDIR/hpc_out22; R=$O/report_round22a.txt; A=$RMCDIR/hpc_out3/analog; G=$ROOT/g30/cc_p1/gcl_geom.npz
FN=$RMCDIR/fieldnode_g30/vwork
cd $WT/examples/rmc
mkdir -p $O/node
: > $R
for c in c21r c22r; do
  echo "################ $c: depletion responses on the QOI lanes at 10 MWd/kgHM" >> $R
  $PYTHON campaign/hpc/summarize.py $FN/g30/tq $O/node $c >> $R 2>&1
  if [ -f $O/node/hpc_$c.npz ]; then
    $PYTHON gates/gcl_control.py $O/node $O/node/hpc_$c.npz --kbar $G >> $R 2>&1
    ANALOG_GLOB='an_n1md10r12_s*.json' $PYTHON gates/region_compare.py $A $O/node/hpc_${c}GF.npz >> $R 2>&1
    $PYTHON gates/gcl_responses.py $A 'an_n1md10r12_s*.json' $O/node/hpc_$c.npz --kbar $G >> $R 2>&1
  fi
done
cat $R
