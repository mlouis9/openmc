#!/bin/bash
# The injection's balancing law and the constants of a frozen field from sweeps of its own emission (snapfield/first_flight.py),
# in the environment of the work area (ROOT, RMC_LAT, RMC_FUEL_COMP, RMC_RESPONSES), without any replicas:
#   bash sweep_law.sh VARIANT [REPS] [CONST.json ...]
# VARIANT: p the production field (bal/law30_p.npz, const none), d the field with four sub-bins (bal/law30_d.npz), m the converged
# solution's field (bal/law30_m.npz). If the variant's constants file is missing it is written too. CONST.json: sampled constants to
# compare with. OMP_NUM_THREADS threads for the sweeps, FF_SIZE their numbers of rays,
# FF_ARGS more arguments, CONE_SAMPLES. Restart-safe.
set -e
source "$(cd "$(dirname "$0")/.." && pwd)/local_env.sh"
v=$1; reps=${2:-6}; shift; shift || true
lat=${RMC_LAT:-g30}; L=$ROOT/$lat; mkdir -p $L/bal
case $v in
  p) f=$L/cc;   q=$L/cc_p1/q1_sub.npz; C=""; O="" ;;
  d) f=$L/cc4;  q=$L/cc4/q1_sub.npz;   C=$L/const_cc4${RMC_RESPONSES:+_resp}.json; O="" ;;
  m) f=$L/ccm4; q=$L/ccm4/q1_sub.npz;  C=$L/const_ccm4${RMC_RESPONSES:+_resp}.json; O="--p2 --emax 2.1e7 --fuel" ;;
  *) echo "variant p, d or m"; exit 1 ;;
esac
T=$L/bal/law30_$v.npz; K=$L/bal/cone_$v${RMC_RESPONSES:+_resp}.npz; nt=${OMP_NUM_THREADS:-1}
cd $WT/examples/rmc; source campaign/bal_config.sh
[ $v = p ] && bal_parse n_s $L || bal_parse n_s_$v $L
# a file of constants is needed to start the run that evaluates the cone; without one it is sampled coarsely and not kept
tc=""; [ -n "$C" ] && [ -f $C ] && tc=$C
[ -z "$tc" ] && { tc=$L/bal/coarse_$v.json; sc="--const-fixed-samples 5"; }
if [ ! -f $K ]; then
  export OMP_NUM_THREADS=1
  RMC_LAB=cone_law CONE_LAW=$K.tmp.npz,${CONE_SAMPLES:-20000000} bash production/run_lat.sh cone_law_$v --seed-base 98877 --qoi-capture U238 --qoi-alloc 8 256 \
    --qoi-lanes $L/r2 $L/vr2/u_resolve_lanes.npz --qoi-lanes-primary --run-name cone_law_$v --lr-lhs 12 --lr-rays 60 --lr-K 12 --lr-sites 24 --hybrid 16 1 3000 16 \
    --field-p1 $L/cc_p1/q1_sub.npz --lr-fcur $L/cc_p1/control_J.npy --gcl $BALX --const-fixed $tc $sc --inactive 3 --active 4 --balance-reset 2 || true
  [ -f $K.tmp.npz ] || { tail -n 5 $L/tq/cone_law_$v.log; exit 1; }
  mv $K.tmp.npz $K
fi
grep "cone law" $L/tq/cone_law_$v.log || true
export OMP_NUM_THREADS=$nt
[ -n "$C" ] && [ ! -f $C ] && O="$O --const-out $C"
[ $# -gt 0 ] && O="$O --const $*"
[ -f $T ] || { $PYTHON snapfield/first_flight.py --field $f --xs $XS --p1 $q --cone $K --reps $reps --out $T.tmp.npz ${FF_SIZE:---many 1048576 --rays 128 --train 1024} $O $FF_ARGS && mv $T.tmp.npz $T; }
echo "$T"
