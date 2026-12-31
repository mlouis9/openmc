#!/bin/bash
# The converged field of a pin and everything the fast residual needs from it (fastres/), in the environment of the work area
# (RMC_ROOT, RMC_LAT, RMC_FUEL_COMP), with OMP_NUM_THREADS threads:
#   bash fast_field.sh [SEED]     ->  $ROOT/$lat/fast[_SEED]/{march,tables,proposal,constants}.npz and times.txt
# march.npz (snapfield/march.py) is the one low-order solve; the fission source it starts from is that of $ROOT/$lat/cc. A SEED makes an
# independent second set, whose difference from the first measures the constants' error. Restart-safe. FC_REPS randomizations (4).
set -e
source "$(cd "$(dirname "$0")/.." && pwd)/local_env.sh"
lat=${RMC_LAT:-g30}; L=$ROOT/$lat; s=$1; D=$L/fast${s:+_$s}; mkdir -p $D
cd $WT/examples/rmc
A="--field $L/cc --xs $XS"; T=$D/times.txt
run() { local o=$1; shift; [ -f $D/$o.npz ] && return 0; local t0=$SECONDS; "$@" --out $D/$o.tmp.npz; mv $D/$o.tmp.npz $D/$o.npz; echo "$o $((SECONDS - t0)) s on ${OMP_NUM_THREADS:-1} threads" | tee -a $T; }
run march $PYTHON snapfield/march.py $A --seed ${s:-11}
run tables $PYTHON fastres/fastres.py $A --march $D/march.npz
run proposal $PYTHON fastres/proposal.py $A --tables $D/tables.npz --seed ${s:-1}
run constants $PYTHON fastres/constants.py $A --tables $D/tables.npz --seed ${s:-1} --reps ${FC_REPS:-4}
echo "$D"
