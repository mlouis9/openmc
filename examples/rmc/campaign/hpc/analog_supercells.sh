#!/bin/bash
# Analog replicas of the n x n graphite supercell (analog_supercell.py) on one node.
#   bash analog_supercells.sh N FIRST LAST NPAR [--mesh]   (--mesh: per-region capture, n = 1; files an_n1m_*)
source "$(cd "$(dirname "$0")/.." && pwd)/local_env.sh"
n=$1; first=$2; last=$3; npar=$4; mflag=$5; tag=""; [ "$mflag" = --mesh ] && tag=m
tag="$tag${AN_TAG:-}"   # AN_TAG: a separate set of files (e.g. another load per node)
export RMC_PITCH=${RMC_PITCH:-3.0} RMC_MESH_N=${RMC_MESH_N:-28} RMC_CUTOFF=${RMC_CUTOFF:-1e-5} OMP_NUM_THREADS=1 OPENMC_CROSS_SECTIONS=$XS HDF5_USE_FILE_LOCKING=FALSE
export PATH=$WT/build/bin:$PATH   # this build's openmc executable, not another install
OUTD=${AN_OUTD:-$RMCDIR/hpc_out3/analog}; mkdir -p $OUTD   # AN_OUTD: another lattice or library (round 23)
export n OUTD mflag tag AN_EXTRA AN_SEED0   # AN_EXTRA: more analog_supercell.py flags (e.g. --responses)
here=$(cd "$(dirname "$0")" && pwd); export here
seq $first $last | xargs -P $npar -I{} bash -c '
  o=$OUTD/an_n${n}${tag}_s{}.json
  [ -f $o ] && exit 0
  $PYTHON $here/analog_supercell.py $n $((${AN_SEED0:-700000} + 1000 * n + {})) $o $mflag ${AN_EXTRA:-} > $OUTD/an_n${n}${tag}_s{}.log 2>&1 \
    && echo "ok n$n s{}" || { echo "FAILED n$n s{}"; tail -n 3 $OUTD/an_n${n}_s{}.log; }'
echo "$(ls $OUTD/an_n${n}${tag}_s*.json 2>/dev/null | wc -l) replicas of n=$n $mflag"
