#!/bin/bash
# Replicas of fastres/run.py on one node:   bash fast_reps.sh NAME FIRST LAST NPAR [run.py options]
#   ->  $FR_OUT/fr_NAME_s{seed}.npz  (FR_OUT: directory of the results; FR_SET: the field's directory, default fast)
set -e
source "$(cd "$(dirname "$0")/.." && pwd)/local_env.sh"
name=$1; first=$2; last=$3; npar=$4; shift 4
lat=${RMC_LAT:-g30}; L=$ROOT/$lat; D=$L/${FR_SET:-fast}; O=${FR_OUT:-$L/fr}; mkdir -p $O
for f in tables proposal constants; do [ -f $D/$f.npz ] || { echo "missing $D/$f.npz (fast_field.sh)"; exit 1; }; done
export RMC_PITCH=${RMC_PITCH:-3.0} RMC_MESH_N=${RMC_MESH_N:-28} RMC_CUTOFF=${RMC_CUTOFF:-1e-5} OMP_NUM_THREADS=1 OPENMC_CROSS_SECTIONS=$XS HDF5_USE_FILE_LOCKING=FALSE
export L D O name OPTS="$*"
cd $WT/examples/rmc
$PYTHON -c "import sys; sys.path[:0] = ['fastres']; import fastres; fastres.library()"     # compiled once per node, before the replicas
seq $first $last | xargs -P $npar -I{} bash -c '
  o=$O/fr_${name}_s{}
  [ -f $o.npz ] && exit 0
  $PYTHON fastres/run.py --work $ROOT/e2e/${RMC_LAT:-g30} --field $L/cc --xs $XS --tables $D/tables.npz --proposal $D/proposal.npz --constants $D/constants.npz \
    --seed $((5000 + {})) --out $o.json $OPTS > $o.log 2>&1 && { rm -rf ${o}_work $o.json.law.npz; echo "ok $name {}"; } || { echo "FAILED $name {}"; tail -n 3 $o.log; }'
echo "$(ls $O/fr_${name}_s*.npz | wc -l) replicas of $name"
