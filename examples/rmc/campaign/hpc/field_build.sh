#!/bin/bash
# The whole precompute of one lattice in its own work area (round 23; r17_field_build.sh for either lattice and any
# library): CE work directory, MG lifts, region relift, RESOLVE low order, consistent fields cc and cc_p1, add-back
# shadow, QOI lanes, then a 7-generation run that builds the run-built tables (constants, state importance) and checks
# the field.
#   RMC_LAT=g30|water [RMC_XS=library.xml] [RMC_PHYSICS=simple|real] bash field_build.sh ROOTDIR
# Writes ROOTDIR/<lat>/times.txt (stage, epoch seconds) and the stage logs next to it. Restart-safe per stage.
set -e
here=$(cd "$(dirname "$0")" && pwd)
unset WT RMCDIR CAMPAIGN THEORY ROOT RMC_FUEL_COMP
export RMC_ROOT=$1
source $here/../local_env.sh
lat=${RMC_LAT:-g30}; export RMC_LAT=$lat
case $lat in
  g30)   export RMC_PITCH=3.0 RMC_MESH_N=28 ;;
  water) export RMC_MODERATOR=water RMC_PITCH=1.26 RMC_MESH_N=12 ;;
  *) echo "unknown RMC_LAT $lat"; exit 1 ;;
esac
export RMC_DT_NSUB=1 RMC_CUTOFF=1e-5 OMP_NUM_THREADS=1 OPENMC_CROSS_SECTIONS=$XS HDF5_USE_FILE_LOCKING=FALSE PATH=$WT/build/bin:$PATH
W=$ROOT/e2e/$lat; L=$ROOT/$lat; mkdir -p $L $W; T=$L/times.txt
cd $WT/examples/rmc
st() { echo "$1 $(date +%s)" >> $T; }
echo "field build: lattice $lat in $ROOT, library $XS, physics ${RMC_PHYSICS:-simple}"
st start
[ -f $W/consts.json ] || $PYTHON e2e_precompute.py $W 128 16 > $L/A_e2e.log 2>&1
st A_e2e
[ -f $W/pincell_exact_volumes/mg_relift/rmc_lifts.h5 ] || $PYTHON -c "
import mg_consistent as mc
mc.relift('$W', [200, 200, 200, 200, 200, 4000, 800, 200], 128, 16, '$W/pincell_exact_volumes/mg_relift')
" > $L/B_relift.log 2>&1
st B_relift
[ -f $L/relift/lifts_sweep10.h5 ] || $PYTHON relift_region.py $W $W/pincell_exact_volumes/mg_relift/rmc_lifts.h5 $L/relift 10 > $L/C_relift_region.log 2>&1
st C_relift_region
[ -f $L/r2/lo.pkl ] || $PYTHON resolve_build.py --work $W --mg-lifts $L/relift/lifts_sweep10.h5 --out $L/r2 --b 12 --m 3 --bm 5:16:4 6:12:4 > $L/D_resolve.log 2>&1
st D_resolve
[ -f $L/cc/cc.json ] || $PYTHON resolve_cc.py --work $W --resolve $L/r2 --out $L/cc --data-term 1_2_8 > $L/E_cc.log 2>&1
st E_cc
[ -f $L/cc_p1/q1_sub.npz ] || $PYTHON resolve_cc.py --work $W --resolve $L/r2 --out $L/cc_p1 --data-term 1_2_8 --p1 --p2 > $L/E_ccp1.log 2>&1
st E_ccp1
# the directory of the fuel's nuclide files as the library lists them (a merged library has none of its own)
XSD=$($PYTHON -c "
import os, xml.etree.ElementTree as ET
r = ET.parse('$XS').getroot(); d = os.path.dirname(os.path.abspath('$XS'))
p = [l.get('path') for l in r.findall('library') if l.get('materials') == 'U238' and l.get('type') == 'neutron'][0]
print(os.path.dirname(p if os.path.isabs(p) else os.path.join(d, p)))")
[ -f $ROOT/res/shadow_fuel.npz ] || { mkdir -p $ROOT/res; $PYTHON gates/make_shadow.py $ROOT/res/shadow_fuel.npz $XSD > $L/S_shadow.log 2>&1; }
st S_shadow
[ -f $L/vr2/u_resolve_lanes.npz ] || { mkdir -p $L/vr2; $PYTHON vr_resolve.py --work $W --mg-lifts $L/relift/lifts_sweep10.h5 --resolve $L/r2 --out $L/vr2/u_resolve.npz > $L/V_lanes.log 2>&1; }
st V_lanes
rm -f $L/tq/fbsmoke.json
bash production/run_lat.sh fbsmoke --seed-base 995 --qoi-capture U238 --qoi-alloc 8 256 \
  --const-fixed $L/const_fixed_u238.json --qoi-lanes $L/r2 $L/vr2/u_resolve_lanes.npz --qoi-lanes-primary --run-name fbsmoke \
  --lr-lhs 12 --lr-rays 60 --lr-K 12 --lr-sites 24 --hybrid 16 1 12000 16 \
  --field-p1 $L/cc_p1/q1_sub.npz --lr-fcur $L/cc_p1/control_J.npy --gcl --inactive 3 --active 4 --balance-reset 2
test -f $L/tq/fbsmoke.json
st R_tables_smoke
echo "built and checked the field in $ROOT/$lat"
