# usage: bash run_fast.sh NAME [extra stage8 args]
# Fast lattice production (patch 0084): defensive tally-energy, state and ray-energy proposals
# (--qoi-mix 0.5 --hyb-floor 0.1 --ray-floor 0.1), cheap generation, 30 inactive generations.
source $(dirname $0)/env.sh
export RMC_MODERATOR=fast RMC_GROUPS=FAST-8
LAT=$ROOT/fast; WORK=$ROOT/e2e/fast
source $(dirname $0)/base_args.sh
X=${X/--fine-lifts 200 200 200 200 200 4000 800 200/--fine-lifts 200 1600 1600 1600 400 400 400 200}
FP="--fast-pin -0.63 0.63 -0.63 0.63 -1.0 1.0 0.0 0.0 0.4096 12"
SR="--hybrid-shadow 0.3 $ROOT/res/shadow_fuel.npz --hybrid-rim 0.15 0.03 0.4096 0.0 0.0 -1.0 1.0"
BF="--const-balance --lr-refresh 5 --mg-stride 4 --hybrid-skip -1 0 0 --adapt-proposal"
EXF="--variant band_lr --x2-per-decade 10 --x2 6 3 32 --x2-label --x2-order fsr --lr-control-amp b --exact-fission --exact-scatter --exact-general"
OUT=$LAT/tq; mkdir -p $OUT
name=$1; shift
cd $REPO/examples/rmc
python stage8.py $X $EXF --replicas 1 --seed-base 96000 $C $MGS $BF $SR --site-alloc 0.25 --lane-adapt 0.9 --site-res 0.05 \
  --x2 6 9 32 --x2-per-decade 40 --hybrid-t34 0.5 $Q $CC $FP $AM \
  --lr-data-term 1_2_8 --d-beta 0.3 --lr-qoi-k 32 --cone 1.0 --lattice-cv 128 --lattice-cv-tau 2 \
  --inactive 30 --balance-reset 29 --active 150 --const-fixed $LAT/const_fixed.json --qoi-mix 0.5 \
  --hybrid 16 1 6000 16 --N-B 100000 --N-delta 100000 --N 20000 --N-f 20000 --hyb-floor 0.1 --ray-floor 0.1 --lr-rays 250 \
  --x2-alternate "$@" --out $OUT/$name.json > $OUT/$name.log 2>&1
