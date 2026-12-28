# usage: RMC_LAT=g30|water bash run_lat.sh NAME [extra stage8 args]
# run_g30.sh for either lattice of the round 23 physics ladder (same arguments; the lattice's pitch, mesh,
# fast-pin box, state-importance file and work directories from RMC_LAT). ROOT, XS (RMC_XS) and RMC_PHYSICS
# come from the environment, so one script serves the simplified and the realistic libraries.
source $(dirname $0)/env.sh
case ${RMC_LAT:-g30} in
  g30)   export RMC_PITCH=3.0 RMC_MESH_N=28 RMC_SHI_REDGES=0,0.2,0.3,0.37,0.4096,0.5,0.6,0.8,1.1,1.5,10
         FP="--fast-pin -1.5 1.5 -1.5 1.5 -1.0 1.0 0.0 0.0 0.4096 28"; SHI=shi_g30c.npz ;;
  water) export RMC_MODERATOR=water RMC_PITCH=1.26 RMC_MESH_N=12
         FP="--fast-pin -0.63 0.63 -0.63 0.63 -1.0 1.0 0.0 0.0 0.4096 12"; SHI=shi_wc.npz ;;
  *) echo "unknown RMC_LAT $RMC_LAT"; exit 1 ;;
esac
export RMC_CUTOFF=${RMC_CUTOFF:-1e-5}
LAT=$ROOT/${RMC_LAT:-g30}; WORK=$ROOT/e2e/${RMC_LAT:-g30}
source $(dirname $0)/base_args.sh
OUT=$LAT/tq; mkdir -p $OUT
name=$1; shift
cd $REPO/examples/rmc
${PYTHON:-python} stage8.py $X $EXACT --replicas 1 --seed-base 93000 $C $MGS $B0 --hybrid 16 1 6000 16 $E1 $P $Q $CC $FP $AM $BEST \
  --N-B 100000 --N-delta 100000 --lr-rays 250 --inactive 30 --balance-reset 29 --active 120 \
  --state-importance $LAT/$SHI --lr-qoi-fissile --const-fixed $LAT/const_fixed.json \
  --x2-alternate "$@" --out $OUT/$name.json > $OUT/$name.log 2>&1
