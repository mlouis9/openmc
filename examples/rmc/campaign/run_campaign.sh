#!/bin/bash
# usage: bash run_campaign.sh CONFIG FIRST LAST NPAR
#   CONFIG iid  : production rays (calibration set)
#   CONFIG d12  : designed rays, --lr-lhs 12 (intervention set)
#   CONFIG m4, m16 : history macrosteps --macrostep 4 / 16 (normalization, k and amplitudes every m generations)
# Replica i runs with seed base SEEDBASE+1000*i; FIRST..LAST is inclusive. NPAR replicas run at once.
# Restart-safe: finished replicas (NAME.json present) are skipped, interrupted ones start again.
source "$(cd "$(dirname "$0")" && pwd)/local_env.sh"
[ -f "$CAMPAIGN/.paths_prefix" ] || { echo "run setup_local.sh first"; exit 1; }
mkdir -p $ROOT/g30/tq
cfg=$1; first=$2; last=$3; npar=${4:-2}
case $cfg in
  iid) extra=""; base=200000 ;;
  d12) extra="--lr-lhs 12"; base=400000 ;;
  m4)  extra="--macrostep 4"; base=600000 ;;
  m16) extra="--macrostep 16"; base=800000 ;;
  *) echo "unknown CONFIG $cfg"; exit 1 ;;
esac
export cfg extra base
cd $WT/examples/rmc
seq $first $last | xargs -P $npar -I{} bash -c '
  n=${cfg}c{}; s=$((base + 1000 * {}))
  export RMC_CELL_LOG=$ROOT/g30/tq/$n.cells.npz   # bank signed/absolute weight per tag x energy x radial cell, every generation
  bash production/job.sh $n $ROOT/g30/tq 1000000 \
    bash production/run_g30.sh $n --seed-base $s --qoi-capture U238 --qoi-alloc 8 256 \
      --const-fixed $ROOT/g30/const_fixed_u238.json --qoi-lanes $ROOT/g30/r2 $LN --qoi-lanes-primary $extra
  if [ -f $ROOT/g30/tq/$n.json ]; then echo "$(date +%F\ %T) done $n"; else echo "$(date +%F\ %T) FAILED $n (see $ROOT/g30/tq/$n.log)"; fi'
