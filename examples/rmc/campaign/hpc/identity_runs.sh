#!/bin/bash
# gates/identity_gate.py in NPROC independent processes: bash identity_runs.sh VARIANT NPROC GENERATIONS HISTORIES_QF HISTORIES_RS OUTDIR
#   VARIANT  s: the production field, s_d: four energy sub-bins, s_m: the converged solution's field (bal_config.sh). QF histories are per process and generation.
# The amplitudes are one and k is the field's own, but the cone correction's regional rates come from the constants file and
# enter the difference tallies, with an error common to every process: the full file has to exist.
source "$(cd "$(dirname "$0")/.." && pwd)/local_env.sh"
v=$1; np=$2; export G=$3 NF=$(( $4 * $3 )) NH=$5 O=$6 v; L=$ROOT/g30; mkdir -p $O
cd $WT/examples/rmc; source campaign/bal_config.sh; bal_parse n_$v $L || exit 1
export BALX FLD=$L/cc CF=$L/const_fixed_u238${RMC_RESPONSES:+_resp}.json
[ $v = s_m ] && { FLD=$L/ccm4; CF=$L/const_ccm4${RMC_RESPONSES:+_resp}.json; }
[ $v = s_d ] && { FLD=$L/cc4; CF=$L/const_cc4${RMC_RESPONSES:+_resp}.json; }
[ -f $CF ] || { echo "missing $CF"; exit 1; }
one='i=$1; n=ig_${v}_$i; f=$O/$n.npz; [ -f $f ] && exit 0
  RMC_LAB=identity_gate IG=$G,$NF,$NH,$f IG_FIELD=$FLD bash production/run_g30.sh $n --seed-base $((990000 + 7 * i)) --qoi-capture U238 --qoi-alloc 8 256 \
    --const-fixed $CF --qoi-lanes $ROOT/g30/r2 $LN --qoi-lanes-primary --run-name $n --lr-lhs 12 --lr-rays 60 --lr-K 12 --lr-sites 24 \
    --hybrid 16 1 12000 16 --field-p1 $ROOT/g30/cc_p1/q1_sub.npz --lr-fcur $ROOT/g30/cc_p1/control_J.npy --gcl $BALX --inactive 2 --active 4 --balance-reset 1
  [ -f $f ] && echo "ok $n" || { echo "FAILED $n"; tail -n 4 $ROOT/g30/tq/$n.log; }'
seq 1 $np | xargs -P $np -I{} bash -c "$one" _ {}
