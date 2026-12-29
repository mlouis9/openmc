#!/bin/bash
# Round 25 part G: the variance budget by step and response (gates/value_lab.py) inside NPROC production runs, each
# measuring the injections and banks of generations 34 and 35 (one with and one without the exact cancellation).
#   bash round25_value.sh g30|node|water NPROC OUTDIR      (environment as for scope_runs.sh)
source "$(cd "$(dirname "$0")/.." && pwd)/local_env.sh"
what=$1; np=${2:-12}; O=$3/$what; mkdir -p $O
lat=${RMC_LAT:-g30}; export RMC_LAT=$lat; L=$ROOT/$lat; export L O what
cd $WT/examples/rmc
rh=""; [ -n "$RMC_RESPONSES" ] && rh=_resp
CF=$L/const_fixed_u238$rh.json; export CF
[ -f $CF ] || { echo "missing $CF"; exit 1; }
seq 1 $np | xargs -P $np -I{} bash -c '
  [ -f $O/v{}_35.pre.npz ] && exit 0
  rm -f $L/tq/r25vl_$what{}.json
  RMC_VALUE_LAB=34:35,${VL_SITES:-8000},${VL_HIST:-20},$O/v{}.npz bash production/run_lat.sh r25vl_$what{} --seed-base $((986000 + {})) \
    --qoi-capture U238 --qoi-alloc 8 256 --const-fixed $CF --qoi-lanes $L/r2 $L/vr2/u_resolve_lanes.npz --qoi-lanes-primary \
    --run-name r25vl_$what{} --lr-lhs 12 --lr-rays 60 --lr-K 12 --lr-sites 24 --hybrid 16 1 12000 16 \
    --field-p1 $L/cc_p1/q1_sub.npz --lr-fcur $L/cc_p1/control_J.npy --gcl --inactive 34 --balance-reset 33 --active 3
  [ -f $O/v{}_35.pre.npz ] && echo "ok {}" || { echo "FAILED {}"; tail -n 5 $L/tq/r25vl_$what{}.log; }'
