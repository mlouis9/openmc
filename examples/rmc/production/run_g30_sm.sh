# usage: bash run_g30_sm.sh NAME [extra stage8 args]
# The g30 production run (run_g30.sh) with the second-moment accounting of patch 0095:
# the population's shape importance is booked at six points of every generation
# (diag['sm']); it changes no particle. Evaluate with gates/sm_budget.py.
source $(dirname $0)/env.sh
LAT=$ROOT/g30
exec bash $(dirname $0)/run_g30.sh "$@" --sm-importance ${SMTAB:-$LAT/sm_g30_ab.npz}
