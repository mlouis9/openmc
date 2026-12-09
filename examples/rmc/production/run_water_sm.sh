# usage: bash run_water_sm.sh NAME [extra stage8 args]
# The water production run (run_water.sh) with the second-moment accounting of patches 0095-0096.
source $(dirname $0)/env.sh
LAT=$ROOT/water
exec bash $(dirname $0)/run_water.sh "$@" --sm-importance ${SMTAB:-$LAT/sm_water_ab.npz}
