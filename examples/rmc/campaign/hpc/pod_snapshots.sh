#!/bin/bash
# Reduced-basis laboratory snapshots on one node: NPROC independent production g30 runs, each
# stopping after its first add-back call has been sampled (gates/pod_defect_g30.py), with a common
# energy design (POD_DESIGN_SEED=1) so all snapshots can be pooled.
#   bash pod_snapshots.sh NPROC [N0 per run, default 200] [lines, default 64]
source "$(cd "$(dirname "$0")/.." && pwd)/local_env.sh"
[ -f "$CAMPAIGN/.paths_prefix" ] || { echo "run ../setup_local.sh first"; exit 1; }
np=${1:-24}; n0=${2:-200}; M=${3:-64}
OUTD=$RMCDIR/hpc_out3/pod; mkdir -p $OUTD $ROOT/g30/tq
cd $WT/examples/rmc
export n0 M OUTD
seq 1 $np | xargs -P $np -I{} bash -c '
  i={}
  [ -f $OUTD/pod_$i.npz ] && { echo "skip $i"; exit 0; }
  PYTHON="$PYTHON gates/pod_defect_g30.py" POD_OUT=$OUTD/pod_$i.npz POD_SEED=$i POD_N0=$n0 POD_M=$M \
  POD_DESIGN_SEED=1 RMC_HYB_DUMP=$OUTD/hd_$i \
    bash production/run_g30.sh pod$i --run-name pod$i --seed-base $((95000 + 1000 * i)) \
      --inactive 1 --balance-reset 0 --active 1
  if [ -f $OUTD/pod_$i.npz ]; then echo "ok $i"; rm -f $OUTD/hd_${i}_002.npz $ROOT/g30/tq/pod$i.json $ROOT/g30/tq/pod$i.qoi.json
  else echo "FAILED $i"; tail -n 5 $ROOT/g30/tq/pod$i.log; fi'
echo "$(ls $OUTD/pod_*.npz | wc -l) snapshot files"
