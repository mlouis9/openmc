#!/bin/bash
# Round 33 summary into $RMCDIR/hpc_out33/report_round33.txt (safe to rerun).
here=$(cd "$(dirname "$0")" && pwd)
unset WT RMCDIR CAMPAIGN THEORY ROOT RMC_ROOT RMC_FUEL_COMP RMC_RESPONSES RMC_LAT RMC_XS RMC_MODERATOR RMC_LATTICE
source $here/../local_env.sh
O=$RMCDIR/hpc_out33; R=$O/report_round33.txt
cd $WT/examples/rmc
sec() { echo; echo "################ $1"; }
an() { case $1 in node) echo "$RMCDIR/hpc_out26/analog_node/an_n1mr26_s*.json";; check|ring) echo "$RMCDIR/hpc_out32/analog_$1/an_s*.json";; *) echo "$RMCDIR/hpc_out31/analog_$1/an_n1mr31_s*.json";; esac; }
{
for p in pin node water waternode check ring; do ls $O/$p/fw_*.npz > /dev/null 2>&1 || continue
  sec "whole calculations, $p (every one with its own preparation, on one core; U238:c is capture)"
  for c in base lean rich; do ls $O/$p/fw_${c}_s*.npz > /dev/null 2>&1 || continue
    $PYTHON fastres/whole.py "$O/$p/fw_${c}_s*.npz" --analog "$(an $p)"
    echo "  steps of the preparation, mean seconds: $(cat $O/$p/fw_${c}_s*.times | awk '/threads/ {s[$1] += $2; n[$1]++} END {for (k in s) printf "%s %.1f  ", k, s[k] / n[k]}')"; done
done
for p in pin node water waternode; do ls $O/$p/fr_*.npz > /dev/null 2>&1 || continue
  sec "the run alone, $p (one preparation)"
  cat $O/field/$p/times.txt
  set -f; $PYTHON fastres/pool.py $(for c in long noimp nofuture z48 b400; do [ -f $O/$p/fr_${c}_s1.npz ] && echo "$O/$p/fr_${c}_s*.npz"; done) --analog "$(an $p)"; set +f
done
} > $R 2>&1
cat $R
