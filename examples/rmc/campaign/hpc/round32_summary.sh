#!/bin/bash
# Round 32 summary into $RMCDIR/hpc_out32/report_round32.txt (safe to rerun).
here=$(cd "$(dirname "$0")" && pwd)
unset WT RMCDIR CAMPAIGN THEORY ROOT RMC_ROOT RMC_FUEL_COMP RMC_RESPONSES RMC_LAT RMC_XS RMC_MODERATOR RMC_LATTICE
source $here/../local_env.sh
O=$RMCDIR/hpc_out32; R=$O/report_round32.txt
cd $WT/examples/rmc
sec() { echo; echo "################ $1"; }
cost() { awk '{s += $2 * $5} END {printf "%.0f", s}' $1/times.txt 2>/dev/null || echo 0; }       # process-seconds of a preparation
{
sec "preparations (wall time and threads of every step)"
for p in check ring row mixed; do [ -d $O/field/$p ] || continue
  echo "== $p: $(cat $O/lattices/$p.json)"; echo "$(cost $O/field/$p) process-seconds"; cat $O/field/$p/times.txt; grep "^  X \[\|boxes, root\|Error\|rror:" $O/field/$p.txt; done
for p in check ring row mixed; do [ -d $O/$p ] || continue
  sec "$p (U238:c is capture; rates summed over the pins that hold the nuclide)"
  $PYTHON fastres/pool.py "$O/$p/fr_base_s*.npz" "$O/$p/fr_second_s*.npz" --analog "$O/analog_$p/an_s*.json" --precompute $(cost $O/field/$p) --pins
done
} > $R 2>&1
cat $R
