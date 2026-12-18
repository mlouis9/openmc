#!/bin/bash
# Analyses of round 9 into $RMCDIR/hpc_out7/report_round9.txt (run again by hand once round 8 is in hpc_out6).
source "$(cd "$(dirname "$0")/.." && pwd)/local_env.sh"
O=$RMCDIR/hpc_out7; R=$O/report_round9.txt
cd $WT/examples/rmc
: > $R
packs=""
for p in $RMCDIR/hpc_out2/hpc_iidL.npz $RMCDIR/hpc_out2/hpc_d12L.npz $RMCDIR/hpc_out4/hpc_d12S24kL.npz \
         $RMCDIR/hpc_out5/hpc_d12mg2048L.npz $RMCDIR/hpc_out5/hpc_d12P1L.npz $RMCDIR/hpc_out6/hpc_d12P1mgL.npz \
         $RMCDIR/hpc_out6/hpc_d12mg2048L2.npz; do [ -f $p ] && packs="$packs $p"; done
echo "######## per-region U-238 capture FOM against analog (uncontrolled RMC)" >> $R
$PYTHON gates/region_compare.py $RMCDIR/hpc_out3/analog $packs >> $R 2>&1
echo "######## clean snapshots: per-snapshot basis (POD) and region-level basis" >> $R
(cd $O/clean && $PYTHON $WT/examples/rmc/gates/pod_defect_analyze.py $(for f in pod_*.npz; do k=${f#pod_}; k=${k%.npz}; echo $f=hd_${k}_001.npz; done) --iid $RMCDIR/hpc_out/hpc_iid.npz) >> $R 2>&1
$PYTHON gates/region_basis.py $O/clean >> $R 2>&1
echo "######## angular moments and same-point pairing, clean snapshots" >> $R
$PYTHON gates/angular_moments.py $O/clean >> $R 2>&1
PAIR_IID=$RMCDIR/hpc_out/hpc_iid.npz $PYTHON gates/samepoint_pairing.py $O/clean >> $R 2>&1
echo "######## injected weight in production's measure" >> $R
$PYTHON gates/injected_weight.py $RMCDIR/hpc_out/hpc_iid.npz $RMCDIR/hpc_out5/t1_base $RMCDIR/hpc_out5/t1_p1 $O/clean >> $R 2>&1
du -sh $O; head -60 $R
