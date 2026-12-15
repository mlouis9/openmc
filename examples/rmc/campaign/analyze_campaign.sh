#!/bin/bash
# usage: bash analyze_campaign.sh   (run after or during the campaign; uses every finished replica)
source "$(cd "$(dirname "$0")" && pwd)/local_env.sh"
T=$ROOT/g30/tq; O=$ROOT/g30/oplog; mkdir -p $O; cd $WT/examples/rmc
IID=$(ls $T/iidc*.json 2>/dev/null | grep -v '\.qoi\.json'); D12=$(ls $T/d12c*.json 2>/dev/null | grep -v '\.qoi\.json')
M4=$(ls $T/m4c*.json 2>/dev/null | grep -v '\.qoi\.json'); M16=$(ls $T/m16c*.json 2>/dev/null | grep -v '\.qoi\.json')
echo "iid replicas: $(echo $IID | wc -w), d12: $(echo $D12 | wc -w), m4: $(echo $M4 | wc -w), m16: $(echo $M16 | wc -w)"
echo "== 1. legacy audit (theory acceptance step 1)"
for f in $IID $D12; do $PYTHON $THEORY/legacy_audit.py $f > ${f%.json}.audit.txt 2>&1 || echo "audit failed: $f"; done
echo "== 2. replica comparison (unpaired, chi-square/F intervals; heavy tail: read the R list too)"
[ -n "$D12" ] && $PYTHON gates/capture_replicas.py --a iid $IID --b d12 $D12 2>/dev/null
[ -n "$M4" ] && $PYTHON gates/capture_replicas.py --a iid $IID --b m4 $M4 2>/dev/null
[ -n "$M16" ] && $PYTHON gates/capture_replicas.py --a iid $IID --b m16 $M16 2>/dev/null
echo "== 3. in-run lane error and non-lane remainder per replica"
for s in IID D12 M4 M16; do [ -n "${!s}" ] && { echo "-- $s"; $PYTHON gates/lane_inrun.py ${!s} 2>/dev/null | tail -1; }; done
echo "== 4. operation logs and calibration (iid: calibration set; d12: separate file)"
CELLS=""; ls $T/iidc*.cells.npz >/dev/null 2>&1 && CELLS=--cells
$PYTHON gates/to_operation_log.py $O/iid.npz $IID --theory $THEORY $CELLS 2>/dev/null
[ -n "$D12" ] && $PYTHON gates/to_operation_log.py $O/d12.npz $D12 --theory $THEORY 2>/dev/null
sed 's/allow_nan=False/allow_nan=True/' $THEORY/calibrate_logs.py > $O/calibrate_logs_nan.py
(PYTHONPATH=$THEORY:$PYTHONPATH $PYTHON $O/calibrate_logs_nan.py $O/iid.npz --holdout-fraction 0.25 --bootstrap-samples 200 \
   --out $O/iid_calibration_audit.json --model-out $O/iid_frozen_closure.npz)
$PYTHON -c "
import json; d=json.load(open('$O/iid_calibration_audit.json'))['audit']
p=d['point']; v=d['validation_bootstrap']
print('holdout/predicted variance %.3f, 90%% interval [%.3f, %.3f], unity covered %s' % (p['variance_ratio'][0], v['variance_ratio_q05'][0], v['variance_ratio_q95'][0], v['unit_ratio_covered'][0]))"
