#!/bin/bash
# Analog replicas of a row of N graphite pincells with batch series (analog_lattice.py) on one node.
#   bash analog_lattices.sh N FIRST LAST NPAR BATCHES INACTIVE [PER_PIN]
source "$(cd "$(dirname "$0")/.." && pwd)/local_env.sh"
n=$1; first=$2; last=$3; npar=$4; nb=$5; ni=$6; pp=${7:-5000}
export RMC_PITCH=3.0 RMC_MESH_N=28 RMC_CUTOFF=1e-5 OMP_NUM_THREADS=1 OPENMC_CROSS_SECTIONS=$XS HDF5_USE_FILE_LOCKING=FALSE
export PATH=$WT/build/bin:$PATH
OUTD=${AN_OUTD:-$RMCDIR/hpc_out21/lattice}; mkdir -p $OUTD   # AN_OUTD, LAT_EXTRA (e.g. --rebalance): round 23
export n OUTD nb ni pp LAT_EXTRA
here=$(cd "$(dirname "$0")" && pwd); export here
seq $first $last | xargs -P $npar -I{} bash -c '
  o=$OUTD/lat_n${n}_s{}.json
  [ -f $o ] && exit 0
  $PYTHON $here/analog_lattice.py $n $((910000 + 1000 * n + {})) $o --batches $nb --inactive $ni --per-pin $pp ${LAT_EXTRA:-} \
    > $OUTD/lat_n${n}_s{}.log 2>&1 && echo "ok n$n s{}" || { echo "FAILED n$n s{}"; tail -n 3 $OUTD/lat_n${n}_s{}.log; }'
echo "$(ls $OUTD/lat_n${n}_s*.json 2>/dev/null | wc -l) replicas of the row n=$n"
