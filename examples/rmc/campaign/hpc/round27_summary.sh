#!/bin/bash
# Round 27 summary into $RMCDIR/hpc_out27/report_round27.txt (safe to rerun; parts still missing are named).
here=$(cd "$(dirname "$0")" && pwd)
unset WT RMCDIR CAMPAIGN THEORY ROOT RMC_ROOT RMC_FUEL_COMP RMC_RESPONSES RMC_RESP_MIX RMC_XS RMC_PHYSICS RMC_LAT RMC_CELLS
source $here/../local_env.sh
O=$RMCDIR/hpc_out27; R=$O/report_round27.txt; A=$RMCDIR/hpc_out3/analog; G=$ROOT/g30/cc_p1/gcl_geom.npz
SRC=$RMCDIR/hpc_out17/hpc_c16cGF.npz; IND=$RMCDIR/hpc_out21/hpc_c21pGF.npz; P26=$RMCDIR/hpc_out26
for f in $SRC $RMCDIR/hpc_out16/hpc_c16cGF.npz $RMCDIR/hpc_out15/hpc_c16cGF.npz; do [ -f $f ] && { SRC=$f; break; }; done
FN=$RMCDIR/fieldnode_g30/vwork
cd $WT/examples/rmc
: > $R
sec() { echo "################ $1" >> $R; }
sec "the finer field and its lanes"
cat $O/field.txt >> $R 2>/dev/null
sec "A, E: the graphite pin"
$PYTHON campaign/hpc/summarize.py $ROOT/g30/tq $O c25_n_s_d c25_bhj_s >> $R 2>&1
T=""
for c in c25_n_s_d c25_bhj_s; do
  if [ -f $O/hpc_$c.npz ]; then
    $PYTHON gates/gcl_control.py $O $O/hpc_$c.npz --kbar $G > $O/gcl_$c.txt 2>&1
    [ -f $O/hpc_${c}GF.npz ] && T="$T $O/hpc_${c}GF.npz" || echo "no control pack for $c, see gcl_$c.txt" >> $R
  else echo "missing: $c" >> $R; fi
done
for c in c25_n_s c25_bh_s; do [ -f $P26/hpc_${c}GF.npz ] && T="$T $P26/hpc_${c}GF.npz"; done
$PYTHON gates/bal_analyze.py --base $SRC $IND -- $T >> $R 2>&1
for c in $T; do ANALOG_GLOB='an_n1ml12_s*.json' $PYTHON gates/region_compare.py $A $c >> $R 2>&1; done
sec "A: the two fields against each other and against analog"
$PYTHON gates/field_pair.py $O/hpc_c25_n_s_dGF.npz $P26/hpc_c25_n_sGF.npz --analog $A 'an_n1ml12_s*.json' >> $R 2>&1
sec "B, E: depletion responses at the node"
mkdir -p $O/node
$PYTHON campaign/hpc/summarize.py $FN/g30/tq $O/node c25_bh_s_d c25_bhj_s >> $R 2>&1
for c in c25_bh_s_d c25_bhj_s; do
  [ -f $O/node/hpc_$c.npz ] || { echo "missing at the node: $c" >> $R; continue; }
  $PYTHON gates/gcl_control.py $O/node $O/node/hpc_$c.npz --kbar $G > $O/node/gcl_$c.txt 2>&1
  $PYTHON gates/gcl_responses.py $P26/analog_node 'an_n1mr26_s*.json' $O/node/hpc_$c.npz --kbar $G >> $R 2>&1
done
AN="--analog $A an_n1md10r12_s*.json --analog $RMCDIR/hpc_out23/analog_s1 an_n1mx23_s*.json --analog $P26/analog_node an_n1mr26_s*.json"
sec "B: the finer field pooled against analog"
set -f; $PYTHON gates/offset_pool.py --rmc $O/node/hpc_c25_bh_s_dRC.npz $AN >> $R 2>&1; set +f
sec "B: every set on the production field, pooled against analog"
set -f; $PYTHON gates/offset_pool.py --rmc $RMCDIR/hpc_out17/node/hpc_c19rRC.npz $RMCDIR/hpc_out21/node/hpc_c21rRC.npz $RMCDIR/hpc_out22/node/hpc_c22rRC.npz \
  $RMCDIR/hpc_out23/packs/hpc_g30x_baseRC.npz $RMCDIR/hpc_out25/node/hpc_c25_bhRC.npz $P26/node/hpc_c25_bh_sRC.npz $O/node/hpc_c25_bhj_sRC.npz $AN >> $R 2>&1; set +f
for v in s s_d; do
  sec "C: one-generation identity at the node, field $v (s: production, s_d: four sub-bins)"
  f=($(ls $O/identity/ig_${v}_[0-9]*.npz 2>/dev/null | grep -v part))
  if [ ${#f[@]} -ge 2 ]; then $PYTHON gates/identity_gate.py ${f[@]} >> $R 2>&1; else echo "missing: ${#f[@]} processes" >> $R; fi
done
sec "D: round 25's failed jobs"
cat $O/r25_failures.txt >> $R 2>/dev/null
cat $R
