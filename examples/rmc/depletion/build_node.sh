# usage: bash build_node.sh water|g126|fast|gd   (precompute at the node composition, timed per stage)
source /home/claude/ommc/examples/rmc/production/env.sh
lat=$1
export RMC_FUEL_COMP=/home/claude/vwork/dep/$lat/node.json
DT=""; P1=0
case $lat in
  water) export RMC_MODERATOR=water; BM="5:16:4 6:12:4"; DT="--data-term 1_2_8"; FINE="200 200 200 200 200 4000 800 200"; P1=1;;
  gd)    export RMC_MODERATOR=water RMC_MESH_N=28; BM="5:16:4 6:12:4"; DT="--data-term 1_2_8"; FINE="200 200 200 200 200 4000 800 200"; P1=0;;
  g126)  BM="5:16:4 6:12:4"; DT="--data-term 1_2_8"; FINE="200 200 200 200 200 4000 800 200";;
  fast)  export RMC_MODERATOR=fast RMC_GROUPS=FAST-8; BM="1:16:4 2:16:4 3:16:4 4:12:4"; DT="--data-term 1_2_8"; FINE="200 1600 1600 1600 400 400 400 200";;
esac
export RMC_DT_NSUB=1
W=$ROOT/e2e/${lat}_node; L=$ROOT/dep/$lat/lat; mkdir -p $L
T=$L/times.txt
cd $REPO/examples/rmc
set -e
st() { echo "$1 $(date +%s)" >> $T; }
st start
[ -f $W/consts.json ] || python e2e_precompute.py $W 128 16 > $L/A_e2e.log 2>&1
st A
[ -f $W/pincell_exact_volumes/mg_relift/rmc_lifts.h5 ] || python -c "
import mg_consistent as mc
mc.relift('$W', [int(x) for x in '$FINE'.split()], 128, 16, '$W/pincell_exact_volumes/mg_relift')
" > $L/B_relift.log 2>&1
st B
[ -f $L/relift/lifts_sweep10.h5 ] || python relift_region.py $W $W/pincell_exact_volumes/mg_relift/rmc_lifts.h5 $L/relift 10 > $L/C_relift_region.log 2>&1
st C
[ -f $L/r2/lo.pkl ] || python resolve_build.py --work $W --mg-lifts $L/relift/lifts_sweep10.h5 --out $L/r2 --b 12 --m 3 --bm $BM > $L/D_resolve.log 2>&1
st D
[ -f $L/cc/cc.json ] || python resolve_cc.py --work $W --resolve $L/r2 --out $L/cc $DT > $L/E_cc.log 2>&1
st E
if [ $P1 = 1 ]; then
  [ -f $L/cc_p1/cc.json ] || python resolve_cc.py --work $W --resolve $L/r2 --out $L/cc_p1 $DT --p1 --p2 > $L/E_ccp1.log 2>&1
  st Ep
fi
# the step composition's kernel tables and data term on the node's band partition
TAG=1_2_8
[ -f $L/tw/twin_data_term_$TAG.pkl ] || RMC_BAND_PARTITION=$L/bp.npz python twin_tables.py $W $ROOT/dep/$lat/step.json $L/tw 128 16 $TAG > $L/T_twin.log 2>&1
st T
echo "built $lat in $L"
