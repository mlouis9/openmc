#!/bin/bash
# Whole calculations on one node, each on one core from the cross sections to the rates: its own preparation, then a short run.
#   bash fast_whole.sh OUT NAME FIRST LAST NPAR [run.py options]   ->  OUT/fw_NAME_s{seed}.npz and .times
# The problem from the environment, as for fast_field.sh; MARCH, CONST, PROP as there. The spread of these replicas holds every error of the
# method, and their time all of its cost (fastres/whole.py).
set -e
source "$(cd "$(dirname "$0")/.." && pwd)/local_env.sh"
H=$(cd "$(dirname "$0")" && pwd)
O=$1; name=$2; first=$3; last=$4; npar=$5; shift 5; mkdir -p $O; O=$(cd $O && pwd)
export RMC_PITCH=${RMC_PITCH:-3.0} RMC_MESH_N=${RMC_MESH_N:-28} RMC_CUTOFF=${RMC_CUTOFF:-1e-5} OMP_NUM_THREADS=1 OPENMC_CROSS_SECTIONS=$XS HDF5_USE_FILE_LOCKING=FALSE
export O H name OPTS="$*"
cd $WT/examples/rmc
$PYTHON -c "import sys; sys.path[:0] = ['fastres']; import fastres; fastres.library(); fastres.sf.library()"     # compiled once per node
seq $first $last | xargs -P $npar -I{} bash -c '
  o=$O/fw_${name}_s{}; D=${o}_prep
  [ -f $o.npz ] && exit 0
  rm -rf $D; t0=$(date +%s.%N)
  bash $H/fast_field.sh $D $((1000 + {})) > $o.prep.log 2>&1 || { echo "FAILED preparation $name {}"; tail -n 3 $o.prep.log; exit 0; }
  t1=$(date +%s.%N)
  $PYTHON fastres/run.py --field $D/geo --xs $XS --tables $D/tables.npz --proposal $D/proposal.npz --constants $D/constants.npz \
    --seed {} --out $o.json $OPTS > $o.log 2>&1 || { echo "FAILED $name {}"; tail -n 3 $o.log; rm -f $o.npz; exit 0; }
  echo "$t0 $t1 $(date +%s.%N)" | awk "{printf \"preparation %.1f run %.1f\n\", \$2 - \$1, \$3 - \$2}" > $o.times; cat $D/times.txt >> $o.times
  rm -rf $D ${o}_work $o.json.law.npz $o.json; echo "ok $name {}: $(head -n 1 $o.times)"'
echo "$(ls $O/fw_${name}_s*.npz | wc -l) whole calculations of $name"
