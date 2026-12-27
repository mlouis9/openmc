#!/bin/bash
# Gate P1 (round 21): the per-region generalized RESOLVE adjoints of U-238 capture per unit production on
# the production field (vr_resolve.py --regions-block, NB blocks in parallel), merged into
# ROOT/g30/p1/p1_tables.npz (gates/p1_tables.py). Restart-safe per block.
#   bash p1_tables.sh [NB]          (environment: RMC_ROOT or the campaign's default work area)
set -e
here=$(cd "$(dirname "$0")" && pwd)
source $here/../local_env.sh
export RMC_PITCH=3.0 RMC_MESH_N=28 RMC_DT_NSUB=1 RMC_CUTOFF=1e-5 OMP_NUM_THREADS=1 OPENMC_CROSS_SECTIONS=$XS \
       HDF5_USE_FILE_LOCKING=FALSE PATH=$WT/build/bin:$PATH
NB=${1:-12}
W=$ROOT/e2e/g30; L=$ROOT/g30; O=$L/p1; mkdir -p $O
export W L O NB
cd $WT/examples/rmc
seq 0 $((NB - 1)) | xargs -P $NB -I{} bash -c '
  o=$O/blk_{}.npz
  [ -f $o ] && exit 0
  $PYTHON vr_resolve.py --work $W --mg-lifts $L/relift/lifts_sweep10.h5 --resolve $L/r2 --out $o \
    --regions-block {} $NB > $O/blk_{}.log 2>&1 && echo "ok block {}" || { echo "FAILED block {}"; tail -n 5 $O/blk_{}.log; }'
$PYTHON gates/p1_tables.py $O/p1_tables.npz $(seq -f "$O/blk_%g.npz" 0 $((NB - 1)))
