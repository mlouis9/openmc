#!/bin/bash
# Round 25: the frozen field's constants X, L (production and net loss of the field's first-flight flux) from NPROC
# independent seed blocks of SAMPLES samples each. Every graphite run of the project shares one file of 1000 samples
# whose loss has a standard error of 1.2e-4, i.e. 16 pcm in k common to all of them; this is the candidate for the
# +30 to +41 pcm offset against analog. gates/const_merge.py combines the blocks and corrects the runs' k.
#   bash round25_const.sh NPROC SAMPLES OUTDIR
source "$(cd "$(dirname "$0")/.." && pwd)/local_env.sh"
np=${1:-12}; ns=${2:-2000}; O=$3; mkdir -p $O; export O ns
cd $WT/examples/rmc
seq 1 $np | xargs -P $np -I{} bash -c '
  [ -f $O/const_{}.json ] && exit 0
  rm -f $ROOT/g30/tq/r25const_{}.json
  RMC_CONST_SEED=$((1700000000 + 100000000 * {})) bash production/run_g30.sh r25const_{} --seed-base $((995000 + {})) --qoi-capture U238 \
    --qoi-alloc 8 256 --const-fixed $O/const_{}.json --const-fixed-samples $ns --qoi-lanes $ROOT/g30/r2 $LN --qoi-lanes-primary \
    --run-name r25const_{} --lr-lhs 12 --lr-rays 60 --lr-K 12 --lr-sites 24 --hybrid 16 1 3000 16 \
    --field-p1 $ROOT/g30/cc_p1/q1_sub.npz --lr-fcur $ROOT/g30/cc_p1/control_J.npy --gcl --inactive 3 --active 4 --balance-reset 2
  [ -f $O/const_{}.json ] && echo "ok {}" || { echo "FAILED {}"; tail -n 5 $ROOT/g30/tq/r25const_{}.log; }'
