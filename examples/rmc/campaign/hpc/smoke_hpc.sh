#!/bin/bash
# Smoke run on a compute node: 2 inactive + 4 active generations of one configuration, with peak memory.
#   bash smoke_hpc.sh [CONFIG_EXTRA_ARGS...]     e.g.  bash smoke_hpc.sh --N-B 400000 --N-delta 400000
source "$(cd "$(dirname "$0")/.." && pwd)/local_env.sh"
[ -f "$CAMPAIGN/.paths_prefix" ] || { echo "run ../setup_local.sh first"; exit 1; }
mkdir -p $ROOT/g30/tq; cd $WT/examples/rmc
name=smoke_hpc$( [ $# -gt 0 ] && echo _x )
/usr/bin/time -v bash production/run_g30.sh $name --inactive 2 --balance-reset 1 --active 4 \
  --qoi-capture U238 --qoi-alloc 8 256 --const-fixed $ROOT/g30/const_fixed_u238.json \
  --qoi-lanes $ROOT/g30/r2 $LN --qoi-lanes-primary --macrostep 2 "$@" 2> $ROOT/g30/tq/$name.time
echo "exit $?"; grep -E "Maximum resident|Elapsed" $ROOT/g30/tq/$name.time
grep "gen " $ROOT/g30/tq/$name.log | tail -3
