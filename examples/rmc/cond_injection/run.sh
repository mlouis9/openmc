# usage: bash run.sh LAT NAME [extra stage8 args]   (LAT = water | g30); restart-safe via RMC_ROWS_JSONL
source /home/claude/ommc/examples/rmc/production/env.sh
LATK=$1; name=$2; shift 2
OUT=$ROOT/ci/$LATK; mkdir -p $OUT
export RMC_ROWS_JSONL=$OUT/$name.rows.jsonl RMC_QOI_SNAP=$OUT/$name.qoi.json
[ -n "$BSPLIT" ] && export RMC_B_SPLIT=$OUT/${name}_bsplit.npz
cd $REPO/examples/rmc
if [ $LATK = water ]; then
  export RMC_MODERATOR=water
  LAT=$ROOT/water; WORK=$ROOT/e2e/water
  source production/base_args.sh
  FP="--fast-pin -0.63 0.63 -0.63 0.63 -1.0 1.0 0.0 0.0 0.4096 12"
  python stage8.py $X $EXACT --replicas 1 --seed-base 70000 $C $MGS $B0 --hybrid 16 1 16000 16 $E1 $P $Q $CC $FP $AM $BEST \
    --N-B 300000 --N-delta 300000 --lr-rays 250 --inactive 16 --balance-reset 15 --active 40 \
    --state-importance $LAT/shi_wc.npz --const-fixed $LAT/const_fixed.json \
    --lr-fcur $LAT/cc_p1/control_J.npy --field-p1 $LAT/cc_p1/q1_sub.npz \
    --hybrid-lines 1 4 64 4 --x2-alternate "$@" --out $OUT/$name.json > $OUT/$name.log 2>&1
else
  export RMC_PITCH=3.0 RMC_MESH_N=28 RMC_CUTOFF=1e-5
  export RMC_SHI_REDGES=0,0.2,0.3,0.37,0.4096,0.5,0.6,0.8,1.1,1.5,10
  LAT=$ROOT/g30; WORK=$ROOT/e2e/g30
  source production/base_args.sh
  FP="--fast-pin -1.5 1.5 -1.5 1.5 -1.0 1.0 0.0 0.0 0.4096 28"
  python stage8.py $X $EXACT --replicas 1 --seed-base 93000 $C $MGS $B0 --hybrid 16 1 6000 16 $E1 $P $Q $CC $FP $AM $BEST \
    --N-B 100000 --N-delta 100000 --lr-rays 250 --inactive 30 --balance-reset 29 --active 120 \
    --state-importance $LAT/shi_g30c.npz --lr-qoi-fissile --const-fixed $LAT/const_fixed.json \
    --x2-alternate "$@" --out $OUT/$name.json > $OUT/$name.log 2>&1
fi
