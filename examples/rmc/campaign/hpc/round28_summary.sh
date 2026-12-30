#!/bin/bash
# Round 28 summary into $RMCDIR/hpc_out28/report_round28.txt (safe to rerun; parts still missing are named).
here=$(cd "$(dirname "$0")" && pwd)
unset WT RMCDIR CAMPAIGN THEORY ROOT RMC_ROOT RMC_FUEL_COMP RMC_RESPONSES RMC_RESP_MIX RMC_XS RMC_PHYSICS RMC_LAT RMC_CELLS
source $here/../local_env.sh
O=$RMCDIR/hpc_out28; R=$O/report_round28.txt; A=$RMCDIR/hpc_out3/analog; G=$ROOT/g30/cc_p1/gcl_geom.npz
SRC=$RMCDIR/hpc_out17/hpc_c16cGF.npz; IND=$RMCDIR/hpc_out21/hpc_c21pGF.npz; P26=$RMCDIR/hpc_out26; P27=$RMCDIR/hpc_out27
for f in $SRC $RMCDIR/hpc_out16/hpc_c16cGF.npz $RMCDIR/hpc_out15/hpc_c16cGF.npz; do [ -f $f ] && { SRC=$f; break; }; done
cd $WT/examples/rmc
: > $R
sec() { echo "################ $1" >> $R; }
sec "A: the field, its lanes and constants"
tail -n 1 $ROOT/g30/M_march.log >> $R; cat $O/field.txt >> $R 2>/dev/null
grep -h '^sum' $O/law30_m.txt >> $R 2>/dev/null
C="c25_n_s_m c25_bh_Z6_M64_s_m c25_bhj_Z6_M64_s_m c25_bhj_Z3_M64_B50_s_m"
sec "B: production on the new field"
$PYTHON campaign/hpc/summarize.py $ROOT/g30/tq $O $C >> $R 2>&1
T=""
for c in $C; do
  if [ -f $O/hpc_$c.npz ]; then
    $PYTHON gates/gcl_control.py $O $O/hpc_$c.npz --kbar $G > $O/gcl_$c.txt 2>&1
    [ -f $O/hpc_${c}GF.npz ] && T="$T $O/hpc_${c}GF.npz" || echo "no control pack for $c, see gcl_$c.txt" >> $R
  else echo "missing: $c" >> $R; fi
done
for f in $P26/hpc_c25_n_sGF.npz $P26/hpc_c25_bh_sGF.npz $P27/hpc_c25_bhj_sGF.npz; do [ -f $f ] && T="$T $f"; done
$PYTHON gates/bal_analyze.py --base $SRC $IND -- $T >> $R 2>&1
for f in $T; do ANALOG_GLOB='an_n1ml12_s*.json' $PYTHON gates/region_compare.py $A $f >> $R 2>&1; done
sec "B: capture and k on the new field against the finer present field (round 27) and analog"
for c in c25_n_s_m c25_bhj_Z6_M64_s_m; do
  o=$P27/hpc_c25_n_s_dGF.npz; [ -f $o ] || o=$P26/hpc_c25_n_sGF.npz
  echo "$c against $(basename $o)" >> $R
  $PYTHON gates/field_pair.py $O/hpc_${c}GF.npz $o --analog $A 'an_n1ml12_s*.json' >> $R 2>&1
done
sec "C: one-generation identity on the new field"
f=($(ls $O/identity/ig_s_m_[0-9]*.npz 2>/dev/null | grep -v part))
if [ ${#f[@]} -ge 2 ]; then $PYTHON gates/identity_gate.py ${f[@]} >> $R 2>&1; else echo "missing: ${#f[@]} processes" >> $R; fi
cat $R
