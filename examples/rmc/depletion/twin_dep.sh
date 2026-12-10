# usage: bash twin_dep.sh LAT SEED ACTIVE [extra stage8 args]
# Twin run of the depletion step (node = node.json, twin = step.json) on the node-built field.
source /home/claude/ommc/examples/rmc/production/env.sh
lat=$1; seed=$2; act=$3; shift 3
D=$ROOT/dep/$lat; LAT=$D/lat; WORK=$ROOT/e2e/${lat}_node; OUT=$D/rmc; mkdir -p $OUT
name=t_$seed
case $lat in water|gd) MININ=16;; g126) MININ=20;; fast) MININ=30;; esac
[ -f $OUT/$name.json ] && exit 0
# a run cut by a restart is kept when it has at least 16 active generations
if [ -f $OUT/$name.rows.jsonl ]; then
  nl=$(wc -l < $OUT/$name.rows.jsonl); [ $nl -ge $(( ${MININ:-30} + 16 )) ] && exit 0
fi
rm -f $OUT/$name.rows.jsonl
export RMC_FUEL_COMP=$D/node.json RMC_TWIN_COMP=$D/step.json RMC_TWIN_CONST=$LAT/ct.json RMC_KEYED=1
export RMC_BAND_PARTITION=$LAT/bp.npz RMC_PROF=1 RMC_TWIN_TABLES=$LAT/tw
export RMC_ROWS_JSONL=$OUT/$name.rows.jsonl RMC_QOI_SNAP=$OUT/$name.qoi.json
R="U234:f,U234:a,U235:f,U235:a,U236:f,U236:a,U238:f,U238:a,Np239:f,Np239:a,Pu239:f,Pu239:a,Pu240:f,Pu240:a,Pu241:f,Pu241:a,U237:a,I135:a,Xe135:a,Pm149:a,Sm149:a,Xe131:a,Rh103:a,Tc99:a,Cs133:a,Nd143:a"
[ $lat = gd ] && R="$R,Gd154:a,Gd155:a,Gd156:a,Gd157:a,Gd158:a"
export RMC_RESPONSES="$R,flux"
source $REPO/examples/rmc/production/base_args.sh
EXACT="--variant band_lr --exact-scatter --exact-general --x2-per-decade 10 --x2 6 3 32 --x2-label --x2-order fsr --lr-control-amp b"
MN=12; [ $lat = gd ] && MN=28
FP="--fast-pin -0.63 0.63 -0.63 0.63 -1.0 1.0 0.0 0.0 0.4096 $MN"
COM="--replicas 1 --seed-base $seed $C $MGS $E1 $P $Q $CC $FP $AM --x2-alternate --const-fixed $LAT/cr.json --const-fixed-samples 200 --state-importance $LAT/shi.npz --active $act"
case $lat in
  water|gd) export RMC_MODERATOR=water; FC="--lr-fcur $LAT/cc_p1/control_J.npy"
    # the Gd pin (28 x 28 mesh) runs without the fission-tag current control (disk)
    [ $lat = gd ] && { export RMC_MESH_N=28; FC=""; }
    LOPT="$B0 --hybrid 16 1 16000 16 $BEST --N-B 300000 --N-delta 300000 --lr-rays 250 --inactive 16 --balance-reset 15 $FC --hybrid-lines 1 4 64 4";;
  g126)
    LOPT="$B0 --hybrid 16 1 16000 16 $BEST --N-B 300000 --N-delta 300000 --lr-rays 250 --inactive 20 --balance-reset 19 --hybrid-lines 1 4 64 4";;
  fast) export RMC_MODERATOR=fast RMC_GROUPS=FAST-8
    X=${X/--fine-lifts 200 200 200 200 200 4000 800 200/--fine-lifts 200 1600 1600 1600 400 400 400 200}
    SR="--hybrid-shadow 0.3 $ROOT/res/shadow_fuel.npz --hybrid-rim 0.15 0.03 0.4096 0.0 0.0 -1.0 1.0"
    BF="--const-balance --lr-refresh 5 --mg-stride 4 --hybrid-skip -1 0 0 --adapt-proposal"
    LOPT="$BF $SR --site-alloc 0.25 --lane-adapt 0.9 --site-res 0.05 $BEST --inactive 30 --balance-reset 29 --qoi-mix 0.5 --hybrid 16 1 6000 16 --N-B 100000 --N-delta 100000 --N 20000 --N-f 20000 --hyb-floor 0.1 --ray-floor 0.1 --lr-rays 250 --hybrid-lines 1 4 64 4";;
esac
cd $REPO/examples/rmc
python stage8.py $X $EXACT $COM $LOPT "$@" --out $OUT/$name.json > $OUT/$name.log 2>&1
