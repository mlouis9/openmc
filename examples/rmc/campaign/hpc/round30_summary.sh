#!/bin/bash
# Round 30 summary into $RMCDIR/hpc_out30/report_round30.txt (safe to rerun).
here=$(cd "$(dirname "$0")" && pwd)
unset WT RMCDIR CAMPAIGN THEORY ROOT RMC_ROOT RMC_FUEL_COMP RMC_RESPONSES RMC_LAT
source $here/../local_env.sh
O=$RMCDIR/hpc_out30; R=$O/report_round30.txt; FN=$RMCDIR/fieldnode_g30/vwork
cd $WT/examples/rmc; : > $R
sec() { echo; echo "################ $1"; }
# process-seconds of one field's preparation: wall time x threads of every step
cost() { awk '{s += $2 * $5} END {printf "%.0f", s}' $1/times.txt 2>/dev/null || echo 0; }
{
sec "P: fields"
for f in pin node; do echo "== $f"; grep -v -i warn $O/field/$f.txt; done
sec "A: the graphite pin (U238:c is capture; last columns: gain at the target accuracy with one field's preparation counted)"
$PYTHON fastres/pool.py "$O/pin/fr_base_s*.npz" "$O/pin/fr_second_s*.npz" --analog "$O/analog_pin/an_n1mr30_s*.json" --precompute $(cost $ROOT/g30/fast)
sec "B: the depletion node"
$PYTHON fastres/pool.py "$O/node/fr_base_s*.npz" "$O/node/fr_second_s*.npz" --analog "$RMCDIR/hpc_out26/analog_node/an_n1mr26_s*.json" --precompute $(cost $FN/g30/fast)
sec "gate: the sampled residual against the law of the constants (chi2 per cell near 1)"
grep -h gate: $O/pin/fr_base_s*.log | head -5; echo; grep -h gate: $O/node/fr_base_s*.log | head -5
sec "C: allocation at the graphite pin"
$PYTHON fastres/pool.py "$O/pin/fr_z18_s*.npz" "$O/pin/fr_z72_s*.npz" "$O/pin/fr_b50_s*.npz" "$O/pin/fr_b200_s*.npz" "$O/pin/fr_nocancel_s*.npz" "$O/pin/fr_nobal_s*.npz" \
  --analog "$O/analog_pin/an_n1mr30_s*.json"
} > $R 2>&1
cat $R
