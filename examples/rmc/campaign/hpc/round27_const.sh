#!/bin/bash
# Constants of a field from independent blocks: bash round27_const.sh NAME NPROC SAMPLES OUTDIR [d|m], in the environment of the
# work area. d: four sub-bins, writes $ROOT/g30/const_cc4.json; m: the converged solution's field, const_ccm4.json (bal_config.sh);
# const_*_resp.json when RMC_RESPONSES is set.
source "$(cd "$(dirname "$0")/.." && pwd)/local_env.sh"
nm=$1; np=$2; v=${5:-d}; export ns=$3 O=$4 nm; L=$ROOT/g30; f=cc4; [ $v = m ] && f=ccm4; T=$L/const_$f${RMC_RESPONSES:+_resp}.json
[ -f $T ] && { echo "$T exists"; exit 0; }
cd $WT/examples/rmc; source campaign/bal_config.sh; bal_parse n_s_$v $L || exit 1; export BALX
seq 1 $np | xargs -P $np -I{} bash -c '
  f=$O/${nm}_{}.json; [ -f $f ] && exit 0
  n=r27const${nm}_{}; rm -f $ROOT/g30/tq/$n.json
  RMC_CONST_SEED=$((1700000000 + 100000000 * {})) bash production/run_g30.sh $n --seed-base $((994000 + {})) --qoi-capture U238 --qoi-alloc 8 256 \
    --qoi-lanes $ROOT/g30/r2 $LN --qoi-lanes-primary --run-name $n --lr-lhs 12 --lr-rays 60 --lr-K 12 --lr-sites 24 --hybrid 16 1 3000 16 --gcl $BALX \
    --const-fixed $f --const-fixed-samples $ns --inactive 3 --active 4 --balance-reset 2
  [ -f $f ] && echo "ok $f" || { echo "FAILED {}"; tail -n 5 $ROOT/g30/tq/$n.log; }'
b=($(ls $O/${nm}_*.json)); [ ${#b[@]} -ge 2 ] || { echo "too few blocks"; exit 1; }
$PYTHON gates/const_merge.py ${b[0]} $T.tmp ${b[@]:1} && mv $T.tmp $T && echo "wrote $T from ${#b[@]} blocks"
