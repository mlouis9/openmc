#!/bin/bash
# Round 31 summary into $RMCDIR/hpc_out31/report_round31.txt (safe to rerun).
here=$(cd "$(dirname "$0")" && pwd)
unset WT RMCDIR CAMPAIGN THEORY ROOT RMC_ROOT RMC_FUEL_COMP RMC_RESPONSES RMC_LAT RMC_XS RMC_MODERATOR
source $here/../local_env.sh
O=$RMCDIR/hpc_out31; R=$O/report_round31.txt
cd $WT/examples/rmc
sec() { echo; echo "################ $1"; }
cost() { awk '{s += $2 * $5} END {printf "%.0f", s}' $1/times.txt 2>/dev/null || echo 0; }       # process-seconds of a preparation
an() { [ $1 = node ] && echo "$RMCDIR/hpc_out26/analog_node/an_n1mr26_s*.json" || echo "$O/analog_$1/an_n1mr31_s*.json"; }
{
sec "preparations (wall time and threads of every step)"
for p in pin node water waternode; do echo "== $p: $(cost $O/field/$p) process-seconds"; cat $O/field/$p/times.txt; grep "X \[\|boxes, root" $O/field/$p.txt; done
for p in pin node water waternode; do
  sec "$p (U238:c is capture)"
  $PYTHON fastres/pool.py "$O/$p/fr_base_s*.npz" "$O/$p/fr_second_s*.npz" --analog "$(an $p)" --precompute $(cost $O/field/$p)
  echo "gate (residual against the law of the constants, chi2 per cell near 1):"; grep -h gate: $O/$p/fr_base_s*.log | head -3
done
for p in pin water; do
  sec "allocation, $p"
  set -f; $PYTHON fastres/pool.py $(for c in z12 z48 b50 b200 nocancel m12; do echo "$O/$p/fr_${c}_s*.npz"; done) --analog "$(an $p)" --precompute $(cost $O/field/$p)
done
} > $R 2>&1
cat $R
