#!/bin/bash
# Round 17 summary into $RMCDIR/hpc_out15/report_round17.txt.
here=$(cd "$(dirname "$0")" && pwd)
unset WT RMCDIR CAMPAIGN THEORY ROOT RMC_ROOT RMC_FUEL_COMP
source $here/../local_env.sh
O=$RMCDIR/hpc_out15; R=$O/report_round17.txt; A=$RMCDIR/hpc_out3/analog; G=$ROOT/g30/cc_p1/gcl_geom.npz
FCB=$RMCDIR/fieldcost_boc/vwork; FN=$RMCDIR/fieldnode_g30/vwork; DEP=$RMCDIR/dep_g30
cd $WT/examples/rmc
: > $R
cp -n $RMCDIR/hpc_out6/hpc_iidP1L.npz $O/ 2>/dev/null || true
export ANALOG_GLOB='an_n1ml12_s*.json'
echo "################ part 1: c16c to 108 replicas and the allocation search" >> $R
CF="c16c gR40K12s24Z12 gR90K12s24Z12 gR60K12s24Z8 gR60K12s24Z16 gR60K16s24Z12 gR60K12s48Z12"
$PYTHON campaign/hpc/summarize.py $ROOT/g30/tq $O $CF >> $R 2>&1
for c in $CF; do [ -f $O/hpc_$c.npz ] && $PYTHON gates/gcl_control.py $O $O/hpc_$c.npz --kbar $G >> $R 2>&1; done
GF=""; for c in $CF; do [ -f $O/hpc_${c}GF.npz ] && GF="$GF ${c}GF"; done
$PYTHON gates/hpc_control.py $O $GF --law iidP1L >> $R 2>&1
P=""; for c in $GF; do P="$P $O/hpc_$c.npz"; done
$PYTHON gates/region_parts.py $P >> $R 2>&1
$PYTHON gates/region_compare.py $A $P --law $O/hpc_iidP1L.npz >> $R 2>&1
echo "################ part 2: the field's cost (fresh rebuild) and c16c on the rebuilt field" >> $R
timing() {  # timing TIMES.txt LABEL
  $PYTHON - "$1" "$2" <<'PY'
import sys
rows = [l.split() for l in open(sys.argv[1]) if l.strip()]
t = [(n, int(s)) for n, s in rows]
print(f'{sys.argv[2]}: stage wall times (one process; restart-safe stages that were already present show ~0)')
tot = 0
for (n0, s0), (n1, s1) in zip(t, t[1:]):
    print(f'  {n1:16s} {(s1 - s0) / 3600:6.2f} h'); tot += s1 - s0
print(f'  {"total":16s} {tot / 3600:6.2f} h')
PY
}
[ -f $FCB/g30/times.txt ] && timing $FCB/g30/times.txt "fresh field (fieldcost_boc)" >> $R 2>&1
grep -h -i "const-fixed\|state importance\|importance table" $FCB/g30/tq/fbsmoke.log 2>/dev/null | tail -5 >> $R
$PYTHON - >> $R 2>&1 <<PY
import numpy as np
d = np.load('$O/hpc_iidP1L.npz'); t = d['t_gen'] if 't_gen' in d.files else None
if t is not None:
    print(f"control table (iidP1L, the whole-fuel exact control): {len(t)} runs, {np.nansum(t) / 3600:.1f} process-hours of active generations")
print('geometry file of the proxies: 2.70 process-hours (round 16), shared by every field and composition on the mesh')
PY
$PYTHON campaign/hpc/summarize.py $FCB/g30/tq $O/fresh c16c >> $R 2>&1
if [ -f $O/fresh/hpc_c16c.npz ]; then
  $PYTHON gates/gcl_control.py $O/fresh $O/fresh/hpc_c16c.npz --kbar $G >> $R 2>&1
  $PYTHON gates/region_compare.py $A $O/hpc_c16cGF.npz $O/fresh/hpc_c16cGF.npz >> $R 2>&1
  $PYTHON - >> $R 2>&1 <<PY
import numpy as np
a = np.load('$O/hpc_c16cGF.npz')['R']; b = np.load('$O/fresh/hpc_c16cGF.npz')['R']
d = b.mean() - a.mean(); s = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
print(f'rebuilt field against the production field (c16c, file control): R {b.mean():.6f} vs {a.mean():.6f}: {d / s:+.2f} sd')
PY
fi
echo "################ part 3: the burned state (10 MWd/kgHM)" >> $R
tail -3 $DEP.burn.log >> $R 2>/dev/null
[ -f $FN/g30/times.txt ] && timing $FN/g30/times.txt "field at the node (fieldnode_g30)" >> $R 2>&1
$PYTHON campaign/hpc/summarize.py $FN/g30/tq $O/node c16c >> $R 2>&1
if [ -f $O/node/hpc_c16c.npz ]; then
  $PYTHON gates/gcl_control.py $O/node $O/node/hpc_c16c.npz --kbar $G >> $R 2>&1
  ANALOG_GLOB='an_n1md10l12_s*.json' $PYTHON gates/region_compare.py $A $O/node/hpc_c16cGF.npz >> $R 2>&1
  $PYTHON - >> $R 2>&1 <<PY
import glob, json, numpy as np
def an(pat):
    v = []
    for f in glob.glob('$A/' + pat):
        d = json.load(open(f)); v.append(float(np.sum(d['u238_ng_mesh'])))
    return np.array(v)
for lab, pat, pk in (('fresh fuel', 'an_n1ml12_s*.json', '$O/hpc_c16cGF.npz'), ('10 MWd/kg', 'an_n1md10l12_s*.json', '$O/node/hpc_c16cGF.npz')):
    a = an(pat); r = np.load(pk)['R']
    if len(a) < 2:
        print(lab, 'no analog replicas'); continue
    d = r.mean() - a.mean(); s = np.sqrt(a.var(ddof=1) / len(a) + r.var(ddof=1) / len(r))
    print(f'{lab}: RMC R {r.mean():.6f} +- {r.std(ddof=1) / np.sqrt(len(r)):.1e} ({len(r)}), analog {a.mean():.6f} +- {a.std(ddof=1) / np.sqrt(len(a)):.1e} ({len(a)}): {d / s:+.2f} sd')
PY
fi
cat $R
