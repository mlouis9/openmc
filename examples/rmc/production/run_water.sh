# usage: bash run_water.sh NAME [extra stage8 args]
# Water pincell production (patch 0089): RESOLVE consistent field, traced hybrid add-back
# (depth 16 cm, 16000 states x 16 lines), importance-weighted state proposal, shadow and rim
# batches, lattice CV, cone, current-carrying field with fission births, fission-tag current
# control, 300k bank, exact alternate-generation reweighting, fixed constants; since patch
# 0093 line counts allocated per (material, energy cell) from lagged line variances.
source $(dirname $0)/env.sh
export RMC_MODERATOR=water
LAT=$ROOT/water; WORK=$ROOT/e2e/water
source $(dirname $0)/base_args.sh
FP="--fast-pin -0.63 0.63 -0.63 0.63 -1.0 1.0 0.0 0.0 0.4096 12"
OUT=$LAT/tq; mkdir -p $OUT
name=$1; shift
cd $REPO/examples/rmc
python stage8.py $X $EXACT --replicas 1 --seed-base 70000 $C $MGS $B0 --hybrid 16 1 16000 16 $E1 $P $Q $CC $FP $AM $BEST \
  --N-B 300000 --N-delta 300000 --lr-rays 250 --inactive 16 --balance-reset 15 --active 40 \
  --state-importance $LAT/shi_wc.npz --const-fixed $LAT/const_fixed.json \
  --lr-fcur $LAT/cc_p1/control_J.npy --field-p1 $LAT/cc_p1/q1_sub.npz \
  --hybrid-lines 1 4 64 4 --x2-alternate "$@" --out $OUT/$name.json > $OUT/$name.log 2>&1
