#!/bin/bash
# A production field from a converged solution of the pin (round 28): bash march_field.sh, in the environment of the runs that
# will use it; fresh fuel in graphite only (snapfield/march.py holds that composition). Writes $ROOT/$RMC_LAT/march.npz and ccm4.
#   OMP_NUM_THREADS sets the sweep's threads. Restart-safe.
set -e
source "$(cd "$(dirname "$0")/.." && pwd)/local_env.sh"
lat=${RMC_LAT:-g30}; L=$ROOT/$lat; W=$ROOT/e2e/$lat
[ $lat = g30 ] && [ -z "$RMC_FUEL_COMP" ] || { echo "march_field.sh: fresh fuel in graphite only"; exit 1; }
export RMC_PITCH=3.0 RMC_MESH_N=28 RMC_DT_NSUB=4 RMC_CUTOFF=1e-5 OPENMC_CROSS_SECTIONS=$XS HDF5_USE_FILE_LOCKING=FALSE PATH=$WT/build/bin:$PATH
cd $WT/examples/rmc
XN=$(dirname $XS)/neutron
[ -f $L/march.npz ] || { $PYTHON snapfield/march.py --field $L/cc --xs $XN --out $L/march.tmp.npz --rays ${MARCH_RAYS:-2048} > $L/M_march.log 2>&1; mv $L/march.tmp.npz $L/march.npz; }
tail -1 $L/M_march.log
D=$(ls -d $W/*/band_field_128x16 | head -1)
export OMP_NUM_THREADS=1
[ -f $D/data_term_4_2_8.pkl ] || $PYTHON data_term.py $W 128 16 4 2 8 > $L/D4_data_term.log 2>&1
[ -f $L/ccm4/q1_sub.npz ] || { rm -rf $L/ccm4; $PYTHON resolve_cc.py --work $W --resolve $L/r2 --out $L/ccm4 --data-term 4_2_8 --p1 --flux $L/march.npz --flux-field $L/cc \
  --flux-xs $XN > $L/E_ccm4.log 2>&1; }
test -f $L/ccm4/q1_sub.npz && echo "$L/ccm4: $(tr -d '\n' < $L/ccm4/cc.json)"
