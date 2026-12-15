#!/bin/bash
# 2 inactive + 4 active generations of the campaign configuration, with timing and peak memory.
source "$(cd "$(dirname "$0")" && pwd)/local_env.sh"
[ -f "$CAMPAIGN/.paths_prefix" ] || { echo "run setup_local.sh first (it rewrites the input paths and creates $ROOT/g30/tq)"; exit 1; }
mkdir -p $ROOT/g30/tq
cd $WT/examples/rmc
TIMECMD=""; [ -x /usr/bin/time ] && TIMECMD="/usr/bin/time -v"
$TIMECMD bash production/run_g30.sh smoke_local --inactive 2 --balance-reset 1 --active 4 \
  --qoi-capture U238 --qoi-alloc 8 256 --const-fixed $ROOT/g30/const_fixed_u238.json \
  --qoi-lanes $ROOT/g30/r2 $LN --qoi-lanes-primary 2> $ROOT/g30/tq/smoke_local.time
echo "exit $?"; grep -E "Maximum resident|Elapsed" $ROOT/g30/tq/smoke_local.time || echo "(no /usr/bin/time: watch RSS with top or ps -o rss -C python during the run)"
grep "gen " $ROOT/g30/tq/smoke_local.log | tail -3
$PYTHON - <<PY
import sys; sys.path.insert(0, 'gates')
from vr_analyze import load
import numpy as np
q = load('$ROOT/g30/tq/smoke_local.json')['ray_qoi']
print('capture R', q['R'], ' lane logs', np.array(q['lane_I_gen']).shape, np.array(q['lane_length_gen']).shape)
PY
