#!/bin/bash
# Round 23 summary (the scoping campaign) into $RMCDIR/hpc_out23/report_round23.txt.
here=$(cd "$(dirname "$0")" && pwd)
unset WT RMCDIR CAMPAIGN THEORY ROOT RMC_ROOT RMC_FUEL_COMP RMC_RESPONSES RMC_RESP_MIX RMC_XS RMC_PHYSICS RMC_LAT
source $here/../local_env.sh
O=$RMCDIR/hpc_out23; R=$O/report_round23.txt; A=$RMCDIR/hpc_out3/analog
FN=$RMCDIR/fieldnode_g30/vwork
cd $WT/examples/rmc
mkdir -p $O/packs
# the build job's smoke runs (replica 900, four generations) are not part of any configuration
for d in $ROOT/g30/tq $FN/g30/tq; do mkdir -p $d/smoke23; mv -f $d/g30*_*c900.* $d/smoke23/ 2>/dev/null || true; done
: > $R
sec() { echo; echo "################ $*"; } >> $R
sec "S1 the U-238 fission offset by incident-energy band (node, 10 MWd/kgHM)"
$PYTHON campaign/hpc/summarize.py $FN/g30/tq $O/packs g30x_base >> $R 2>&1
[ -f $O/packs/hpc_g30x_base.npz ] && $PYTHON gates/gcl_responses.py $O/analog_s1 'an_n1mx23_s*.json' $O/packs/hpc_g30x_base.npz >> $R 2>&1
sec "S2 variance law (null injection) and S3 cancellation per cost, g30 fresh, against analog an_n1ml12"
$PYTHON gates/scope_analyze.py $ROOT/g30/tq g30_base g30_nl25 g30_nl50 g30_nl100 --analog $A --analog-glob 'an_n1ml12_s*.json' --law >> $R 2>&1
$PYTHON gates/scope_analyze.py $ROOT/g30/tq g30_base g30_xg64 g30_xg128 g30_xd15 g30_xe g30_fg32 --analog $A --analog-glob 'an_n1ml12_s*.json' >> $R 2>&1
sec "S4 water under the evaluable laws (against its own analog)"
for spec in "ws water"; do set -- $spec
  T=$RMCDIR/scope_$1/vwork; lat=g30; [[ $2 == water* ]] && lat=water
  echo "-- $1: field build stages (s)"; awk 'NR>1{print $1, $2-p} {p=$2}' $T/$lat/times.txt 2>/dev/null | tr '\n' ' '; echo
  [ -d $O/analog_$1 ] && $PYTHON gates/scope_analyze.py $T/$lat/tq ${2}_base --analog $O/analog_$1 --analog-glob 'an_n1ms4_s*.json'
  ls $T/$lat/tq/${2}_basec*.log >/dev/null 2>&1 && for f in $T/$lat/tq/${2}_basec*.log; do [ -f ${f%.log}.json ] || { echo "  no result: $f"; tail -n 4 $f; }; done | head -40
done >> $R 2>&1
sec "S5 representation floor: collision-consistent ceiling by shell resolution (fuel,moderator shells)"
for spec in "ccA 4,8" "ccC 16,32" "ccD 32,64"; do set -- $spec
  echo "-- $1 ($2)"; tail -n 30 $O/$1/report_cc1.txt 2>/dev/null
done >> $R 2>&1
echo "-- production's run (8,16): $RMCDIR/hpc_out_cc1/cc/report_cc1.txt" >> $R
sec "S6 rows: analog with the pin-wise rebalance against analog without and RMC (round 22b)"
$PYTHON gates/lattice_analyze.py $O/lattice_rb >> $R 2>&1
$PYTHON gates/row_analyze.py $ROOT/g30/tq --analog $O/lattice_rb >> $R 2>&1
sec "failures"
for d in $ROOT/g30/tq $FN/g30/tq; do for f in $d/g30*_*c[0-9]*.log; do [ -f "$f" ] || continue
  [ -f "${f%.log}.json" ] || { echo "no result: $f"; tail -n 3 $f; }; done; done >> $R 2>&1
cat $R
