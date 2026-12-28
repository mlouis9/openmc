#!/bin/bash
# CC1: production ceiling of the collision-consistent shell field (gates/cc_shell_gate.py) on one node:
# NPROC independent production g30 runs, each stopping after its first add-back call has been
# measured, with the add-back dump of the same call for the state weights.
#   bash cc_shell.sh NPROC [N0 per run, default 100] [subfolder, default cc]
# Then: $PYTHON gates/cc_shell_analyze.py $(for i in ...; do echo cc_$i.npz hd_${i}_001.npz; done)
source "$(cd "$(dirname "$0")/.." && pwd)/local_env.sh"
[ -f "$CAMPAIGN/.paths_prefix" ] || { echo "run ../setup_local.sh first"; exit 1; }
np=${1:-12}; n0=${2:-100}; sub=${3:-cc}
OUTD=$RMCDIR/${CC_OUTROOT:-hpc_out_cc1}/$sub; mkdir -p $OUTD $ROOT/g30/tq
cd $WT/examples/rmc
export n0 OUTD sub CC_EXTRA CC_M CC_NP CC_MD CC_NSHELLS PYTHON
first=${CC_FIRST:-1}
seq $first $((first + np - 1)) | xargs -P $np -I{} bash -c '
  i={}
  [ -f $OUTD/cc_$i.npz ] && { echo "skip $i"; exit 0; }
  PYTHON="$PYTHON gates/cc_shell_gate.py" CC_OUT=$OUTD/cc_$i.npz CC_SEED=$i CC_N0=$n0 RMC_HYB_DUMP=$OUTD/hd_$i \
    bash production/run_g30.sh ${sub}_$i --run-name ${sub}_$i --seed-base $((97000 + 1000 * i)) \
      --inactive 1 --balance-reset 0 --active 1 $CC_EXTRA
  if [ -f $OUTD/cc_$i.npz ]; then echo "ok $i"; rm -f $OUTD/hd_${i}_002.npz $ROOT/g30/tq/${sub}_$i.json $ROOT/g30/tq/${sub}_$i.qoi.json
  else echo "FAILED $i"; tail -n 5 $ROOT/g30/tq/${sub}_$i.log; fi'
echo "$(ls $OUTD/cc_*.npz | wc -l) files"
$PYTHON gates/cc_shell_analyze.py $(for f in $OUTD/cc_*.npz; do i=${f##*cc_}; i=${i%.npz}; echo $f $OUTD/hd_${i}_001.npz; done) | tee $OUTD/report_cc1.txt
