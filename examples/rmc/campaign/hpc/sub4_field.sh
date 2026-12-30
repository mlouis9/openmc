#!/bin/bash
# The field with four energy sub-bins per lift bin (round 27) next to a work area's production field:
#   bash sub4_field.sh        in the environment of the runs that will use it (ROOT, RMC_LAT, RMC_FUEL_COMP, RMC_XS)
# Writes $ROOT/$RMC_LAT/cc4 (field, control, current) from the work area's RESOLVE low order. Minutes. Restart-safe.
set -e
source "$(cd "$(dirname "$0")/.." && pwd)/local_env.sh"
lat=${RMC_LAT:-g30}; L=$ROOT/$lat; W=$ROOT/e2e/$lat
case $lat in g30) export RMC_PITCH=3.0 RMC_MESH_N=28 ;; water) export RMC_MODERATOR=water RMC_PITCH=1.26 RMC_MESH_N=12 ;; esac
export RMC_DT_NSUB=4 RMC_CUTOFF=1e-5 OPENMC_CROSS_SECTIONS=$XS HDF5_USE_FILE_LOCKING=FALSE PATH=$WT/build/bin:$PATH
cd $WT/examples/rmc
D=$(ls -d $W/*/band_field_128x16 | head -1)
[ -f $D/data_term_4_2_8.pkl ] || $PYTHON data_term.py $W 128 16 4 2 8 > $L/D4_data_term.log 2>&1
[ -f $L/cc4/q1_sub.npz ] || { rm -rf $L/cc4; $PYTHON resolve_cc.py --work $W --resolve $L/r2 --out $L/cc4 --data-term 4_2_8 --p1 > $L/E_cc4.log 2>&1; }
test -f $L/cc4/q1_sub.npz && echo "$L/cc4: $(tr -d '\n' < $L/cc4/cc.json)"
