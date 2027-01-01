#!/bin/bash
# Analog references of a lattice (fastres/analog.py) on one node:   bash fast_analog.sh OUT FIRST LAST NPAR [options]
set -e
source "$(cd "$(dirname "$0")/.." && pwd)/local_env.sh"
O=$1; first=$2; last=$3; npar=$4; shift 4; mkdir -p $O
export RMC_CUTOFF=${RMC_CUTOFF:-1e-5} OMP_NUM_THREADS=1 OPENMC_CROSS_SECTIONS=$XS HDF5_USE_FILE_LOCKING=FALSE O OPTS="$*"
cd $WT/examples/rmc
seq $first $last | xargs -P $npar -I{} bash -c '
  [ -f $O/an_s{}.json ] && exit 0
  $PYTHON fastres/analog.py $((2040000 + {})) $O/an_s{}.json $OPTS > $O/an_s{}.log 2>&1 && tail -n 1 $O/an_s{}.log || { echo "FAILED {}"; tail -n 3 $O/an_s{}.log; }'
echo "$(ls $O/an_s*.json | wc -l) analog replicas in $O"
