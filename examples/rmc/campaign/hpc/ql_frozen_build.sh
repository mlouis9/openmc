#!/bin/bash
# Build part J of the frozen QOI-lane flux of the current-carrying field (round 13, Volume III test L1):
# 500 lane-only blocks of 250 rays with seeds from block 500*J, the same run arguments as d12P1L.
#   bash ql_frozen_build.sh J
source "$(cd "$(dirname "$0")/.." && pwd)/local_env.sh"
j=$1; P=$ROOT/g30/cc_p1/ql_parts; mkdir -p $P
cd $WT/examples/rmc
n=qlbuild_$j
bash production/run_g30.sh $n --seed-base $((36000000 + 1000 * j)) --qoi-capture U238 --qoi-alloc 8 256 \
  --const-fixed $ROOT/g30/const_fixed_u238.json --qoi-lanes $ROOT/g30/r2 $LN --qoi-lanes-primary --run-name $n \
  --lr-lhs 12 --active 480 --field-p1 $ROOT/g30/cc_p1/q1_sub.npz --lr-fcur $ROOT/g30/cc_p1/control_J.npy \
  --ql-frozen $P/part_$j.npz --ql-frozen-gens 500 --ql-frozen-rays 250 --ql-frozen-block0 $((500 * j))
if [ -f $P/part_$j.npz ]; then echo "$(date +%F\ %T) built part $j"; else echo "$(date +%F\ %T) FAILED part $j (see $ROOT/g30/tq/$n.log)"; fi
