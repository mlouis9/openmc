#!/bin/bash
# Prints every path the campaign uses and whether it exists. Run it first in a new environment.
source "$(cd "$(dirname "$0")" && pwd)/local_env.sh"
ok=1
for v in WT RMCDIR CAMPAIGN THEORY ROOT XS LN; do
  p=${!v}; if [ -e "$p" ]; then s=ok; else s=MISSING; ok=0; fi
  printf '%-9s %-8s %s\n' "$v" "$s" "$p"
done
for f in $ROOT/e2e/g30/consts.json $ROOT/g30/r2/lo.pkl $ROOT/g30/const_fixed_u238.json $THEORY/calibrate_logs.py $WT/examples/rmc/stage8.py; do
  [ -e "$f" ] || { echo "MISSING $f"; ok=0; }
done
echo "python: $PYTHON ($($PYTHON --version 2>&1))"
$PYTHON -c "import numpy, scipy, h5py; print('numpy', numpy.__version__, 'scipy', scipy.__version__, 'h5py', h5py.__version__)" || ok=0
$PYTHON -c "import openmc, openmc.lib; print('openmc package:', openmc.__file__); print('libopenmc:', openmc.lib._dll._name)" || ok=0
grep -q -- "'--macrostep'" $WT/examples/rmc/stage8.py && echo "stage8 has --macrostep" || echo "stage8 lacks --macrostep (git pull the worktree for sets m4/m16)"
nproc; free -g 2>/dev/null | head -2
[ $ok = 1 ] && echo "ALL PATHS OK" || echo "fix the MISSING lines (export WT/RMCDIR/CAMPAIGN/THEORY before running)"
