#!/bin/bash
# The preparation of the fast residual (fastres/prepare.py) for the pin cell or the lattice of problems.py, from nothing but the cross sections:
#   bash fast_field.sh DIR [SEED]   ->  DIR/{geo,march,tables,constants,proposal} and DIR/times.txt
# The problem comes from the environment: RMC_PITCH, RMC_MESH_N, RMC_MODERATOR, RMC_FUEL_COMP, RMC_LATTICE, RMC_XS. OMP_NUM_THREADS threads. A
# SEED makes an independent set, whose difference measures the constants' error. Restart-safe. FC_REPS: randomizations of the constants (1).
# MARCH, CONST, PROP: options of the three steps.
set -e
source "$(cd "$(dirname "$0")/.." && pwd)/local_env.sh"
D=$1; s=$2; mkdir -p $D; D=$(cd $D && pwd)
export RMC_PITCH=${RMC_PITCH:-3.0} RMC_MESH_N=${RMC_MESH_N:-28} OPENMC_CROSS_SECTIONS=$XS HDF5_USE_FILE_LOCKING=FALSE
cd $WT/examples/rmc
$PYTHON fastres/prepare.py --out $D --xs $XS --seed ${s:-11} --march="$MARCH" --constants="--reps ${FC_REPS:-1} $CONST" --proposal="$PROP"
echo "$D"
