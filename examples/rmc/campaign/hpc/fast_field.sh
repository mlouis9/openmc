#!/bin/bash
# The preparation of the fast residual (fastres/) for the pin cell of problems.py, from nothing but the cross sections:
#   bash fast_field.sh DIR [SEED]   ->  DIR/{geo,march,tables,constants,proposal} and DIR/times.txt
# The problem comes from the environment: RMC_PITCH, RMC_MESH_N, RMC_MODERATOR, RMC_FUEL_COMP, RMC_XS. OMP_NUM_THREADS threads. march.npz
# (snapfield/march.py) is the one low-order solve. A SEED makes an independent set, whose difference measures the constants' error.
# Restart-safe. FC_REPS: randomizations of the constants (1). MARCH: options of the march.
set -e
source "$(cd "$(dirname "$0")/.." && pwd)/local_env.sh"
D=$1; s=$2; mkdir -p $D; D=$(cd $D && pwd)
export RMC_PITCH=${RMC_PITCH:-3.0} RMC_MESH_N=${RMC_MESH_N:-28} OPENMC_CROSS_SECTIONS=$XS HDF5_USE_FILE_LOCKING=FALSE
cd $WT/examples/rmc
A="--field $D/geo --xs $XS"; T=$D/times.txt
run() { local o=$1; shift; [ -f $D/$o.npz ] && return 0; local t0=$(date +%s.%N); "$@" --out $D/$o.tmp.npz; mv $D/$o.tmp.npz $D/$o.npz
  echo "$o $(date +%s.%N) $t0 ${OMP_NUM_THREADS:-1}" | awk '{printf "%s %.1f s on %d threads\n", $1, $2 - $3, $4}' | tee -a $T; }
[ -f $D/geo/rmc_volumes.h5 ] || $PYTHON fastres/geometry.py --out $D/geo --xs $XS
run march $PYTHON snapfield/march.py $A --seed ${s:-11} $MARCH
run tables $PYTHON fastres/fastres.py $A --march $D/march.npz
run constants $PYTHON fastres/constants.py $A --tables $D/tables.npz --seed ${s:-1} --reps ${FC_REPS:-1}
run proposal $PYTHON fastres/proposal.py $A --tables $D/tables.npz --constants $D/constants.npz --seed ${s:-1}
echo "$D"
