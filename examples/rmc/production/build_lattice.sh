# usage: bash build_lattice.sh water|g30|fast|g126 [--p1]
# Precompute of one lattice: CE work directory, collision-matched MG lifts, region relift,
# RESOLVE low order and the consistent field cc (with --p1 also cc_p1: the control's current,
# its traceless second moment and the first/second-moment emission tables q1_sub.npz).
# About 30-60 min per lattice on two cores. Run one at a time (2.5-4 GB).
source $(dirname $0)/env.sh
lat=$1; p1=$2
case $lat in
  water) export RMC_MODERATOR=water; W=$ROOT/e2e/water; BM="5:16:4 6:12:4"; DT="--data-term 1_2_8"; FINE="200 200 200 200 200 4000 800 200";;
  g30)   export RMC_PITCH=3.0 RMC_MESH_N=28; W=$ROOT/e2e/g30; BM="5:16:4 6:12:4"; DT="--data-term 1_2_8"; FINE="200 200 200 200 200 4000 800 200";;
  g126)  W=$ROOT/e2e/noinel; BM="5:16:4 6:12:4"; DT=""; FINE="200 200 200 200 200 4000 800 200";;
  fast)  export RMC_MODERATOR=fast RMC_GROUPS=FAST-8; W=$ROOT/e2e/fast; BM="1:16:4 2:16:4 3:16:4 4:12:4"; DT="--data-term 1_2_8"; FINE="200 1600 1600 1600 400 400 400 200";;
  *) echo "unknown lattice $lat"; exit 1;;
esac
export RMC_DT_NSUB=1
L=$ROOT/$lat; mkdir -p $L
cd $REPO/examples/rmc
set -e
[ -f $W/consts.json ] || python e2e_precompute.py $W 128 16 > $L/A_e2e.log 2>&1
python -c "
import mg_consistent as mc
mc.relift('$W', [int(x) for x in '$FINE'.split()], 128, 16, '$W/pincell_exact_volumes/mg_relift')
" > $L/B_relift.log 2>&1
python relift_region.py $W $W/pincell_exact_volumes/mg_relift/rmc_lifts.h5 $L/relift 10 > $L/C_relift_region.log 2>&1
python resolve_build.py --work $W --mg-lifts $L/relift/lifts_sweep10.h5 --out $L/r2 --b 12 --m 3 --bm $BM > $L/D_resolve.log 2>&1
python resolve_cc.py --work $W --resolve $L/r2 --out $L/cc $DT > $L/E_cc.log 2>&1
if [ "$p1" = "--p1" ]; then
  python resolve_cc.py --work $W --resolve $L/r2 --out $L/cc_p1 $DT --p1 --p2 > $L/E_ccp1.log 2>&1
fi
[ -f $ROOT/res/shadow_fuel.npz ] || { mkdir -p $ROOT/res; python gates/make_shadow.py $ROOT/res/shadow_fuel.npz; }
echo "built $lat in $L"
