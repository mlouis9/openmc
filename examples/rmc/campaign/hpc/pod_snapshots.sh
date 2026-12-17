#!/bin/bash
# Reduced-basis laboratory snapshots on one node: NPROC independent production g30 runs, each
# stopping after its first add-back call has been sampled (gates/pod_defect_g30.py), with a common
# energy design (POD_DESIGN_SEED=1) so all snapshots can be pooled.
#   bash pod_snapshots.sh NPROC [N0 per run, default 200] [lines, default 64] [subfolder, default pod]
# POD_FIXSTATES=1 makes the run seeds independent of the line count, so runs with different line
# counts sample the same states (round 6 line scan).
source "$(cd "$(dirname "$0")/.." && pwd)/local_env.sh"
[ -f "$CAMPAIGN/.paths_prefix" ] || { echo "run ../setup_local.sh first"; exit 1; }
np=${1:-24}; n0=${2:-200}; M=${3:-64}; sub=${4:-pod}
OUTD=$RMCDIR/${POD_OUTROOT:-hpc_out3}/$sub; mkdir -p $OUTD $ROOT/g30/tq
cd $WT/examples/rmc
export n0 M OUTD sub POD_EXTRA POD_J POD_RRTAU POD_RRP POD_FIXSTATES
first=${POD_FIRST:-1}
seq $first $((first + np - 1)) | xargs -P $np -I{} bash -c '
  i={}
  [ -f $OUTD/pod_$i.npz ] && { echo "skip $i"; exit 0; }
  PYTHON="$PYTHON gates/pod_defect_g30.py" POD_OUT=$OUTD/pod_$i.npz POD_SEED=$i POD_N0=$n0 POD_M=$M \
  POD_DESIGN_SEED=1 RMC_HYB_DUMP=$OUTD/hd_$i \
    bash production/run_g30.sh ${sub}_$i --run-name ${sub}_$i --seed-base $((95000 + 1000 * i + (1 - ${POD_FIXSTATES:-0}) * 100000 * M)) \
      --inactive 1 --balance-reset 0 --active 1 $POD_EXTRA
  if [ -f $OUTD/pod_$i.npz ]; then echo "ok $i"; rm -f $OUTD/hd_${i}_002.npz $ROOT/g30/tq/${sub}_$i.json $ROOT/g30/tq/${sub}_$i.qoi.json
  else echo "FAILED $i"; tail -n 5 $ROOT/g30/tq/${sub}_$i.log; fi'
echo "$(ls $OUTD/pod_*.npz | wc -l) snapshot files"
