#!/bin/bash
# NPAR short replicas started at the same moment (2 inactive + 2 active generations), to catch
# shared-file races before a campaign. Run on a compute node:  bash concurrency_test.sh [NPAR]
source "$(cd "$(dirname "$0")/.." && pwd)/local_env.sh"
[ -f "$CAMPAIGN/.paths_prefix" ] || { echo "run ../setup_local.sh first"; exit 1; }
npar=${1:-8}
mkdir -p $ROOT/g30/tq; cd $WT/examples/rmc
rm -f $ROOT/g30/tq/conc*.json
seq 1 $npar | xargs -P $npar -I{} bash -c '
  n=conc{}
  bash production/run_g30.sh $n --run-name $n --seed-base $((9900000 + 1000 * {})) --inactive 2 --balance-reset 1 --active 2 \
    --qoi-capture U238 --qoi-alloc 8 256 --const-fixed $ROOT/g30/const_fixed_u238.json \
    --qoi-lanes $ROOT/g30/r2 $LN --qoi-lanes-primary --macrostep 2
  if [ -f $ROOT/g30/tq/$n.json ]; then echo "ok $n"; else echo "FAILED $n:"; tail -n 4 $ROOT/g30/tq/$n.log; fi'
echo "$(ls $ROOT/g30/tq/conc*.json 2>/dev/null | wc -l) of $npar finished"
