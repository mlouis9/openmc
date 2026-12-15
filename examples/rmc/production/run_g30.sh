# usage: bash run_g30.sh NAME [extra stage8 args]
# Graphite 3.0 cm pitch production (cheap generation: 6000 add-back states, 100k bank).
# 30 inactive generations are needed (start-up transient of 30-40 generations).
source $(dirname $0)/env.sh
export RMC_PITCH=3.0 RMC_MESH_N=28 RMC_CUTOFF=1e-5
export RMC_SHI_REDGES=0,0.2,0.3,0.37,0.4096,0.5,0.6,0.8,1.1,1.5,10
LAT=$ROOT/g30; WORK=$ROOT/e2e/g30
source $(dirname $0)/base_args.sh
FP="--fast-pin -1.5 1.5 -1.5 1.5 -1.0 1.0 0.0 0.0 0.4096 28"
OUT=$LAT/tq; mkdir -p $OUT
name=$1; shift
cd $REPO/examples/rmc
${PYTHON:-python} stage8.py $X $EXACT --replicas 1 --seed-base 93000 $C $MGS $B0 --hybrid 16 1 6000 16 $E1 $P $Q $CC $FP $AM $BEST \
  --N-B 100000 --N-delta 100000 --lr-rays 250 --inactive 30 --balance-reset 29 --active 120 \
  --state-importance $LAT/shi_g30c.npz --lr-qoi-fissile --const-fixed $LAT/const_fixed.json \
  --x2-alternate "$@" --out $OUT/$name.json > $OUT/$name.log 2>&1
