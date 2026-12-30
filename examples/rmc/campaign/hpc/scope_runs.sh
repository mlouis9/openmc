#!/bin/bash
# Round 23 (scoping campaign) replicas: production's allocation (c16c: R60 K12 s24 Z12k, current-carrying field,
# geometric control lanes) on either lattice, in any work area and with any library, plus the probe variants.
#   [RMC_ROOT=...] [RMC_XS=...] [RMC_PHYSICS=real] [RMC_LAT=g30|water] [ACT=240] bash scope_runs.sh CONFIG FIRST LAST NPAR
# CONFIG:
#   base          production's allocation
#   nl<P>         + the null injection with ETA = P/100 (variance law: W_I -> (1 + 2 ETA) W_I, exact)
#   xg<G>         two-collision groups of G records (production 32)
#   xd<D>         two-collision reach d_max = D cm (production 9)
#   xe            two-collision reweighting every generation (production: alternate)
#   fg<G>         fission-birth groups of G (production 8)
#   bal_<...>     exact balancing (round 25; ../bal_config.sh)
# CELL_LOG=1 logs the coarse cells of every generation (RMC_CELLS picks them) beside the run's output.
# SCOPE_EXTRA appends stage8 arguments to every run (e.g. '--inactive 3 --balance-reset 2' for a smoke run).
# Run NAME = <lat><physics tag>_<CONFIG>c<i> in $ROOT/<lat>/tq; restart-safe (job.sh). The frozen-field constants of
# the work area are built first by a short run if missing (with RMC_RESPONSES: their own _resp file).
source "$(cd "$(dirname "$0")/.." && pwd)/local_env.sh"
cfg=$1; first=$2; last=$3; npar=${4:-12}
lat=${RMC_LAT:-g30}; export RMC_LAT=$lat
L=$ROOT/$lat; mkdir -p $L/tq
ALLOC="--lr-lhs 12 --lr-rays 60 --lr-K 12 --lr-sites 24 --hybrid 16 1 12000 16 --active ${ACT:-240} --field-p1 $L/cc_p1/q1_sub.npz --lr-fcur $L/cc_p1/control_J.npy --gcl"
case $cfg in
  base) v="" ;;
  nl[0-9]*) v="--null-inject $(python3 -c "print(${cfg#nl} / 100)")" ;;
  xg[0-9]*) v="--x2 6 9 ${cfg#xg}" ;;
  xd[0-9]*) v="--x2 6 ${cfg#xd} 32" ;;
  xe) v="--x2-every" ;;
  fg[0-9]*) v="--fission-group ${cfg#fg} 3.0" ;;
  bal_*) source $WT/examples/rmc/campaign/bal_config.sh; bal_parse ${cfg#bal_} $L || exit 1
    ALLOC="--lr-lhs $BQ --lr-rays $BR --lr-K 12 --lr-sites 24 --hybrid 16 1 ${BZ}000 ${BM:-16} --N-B ${BB}000 --N-delta ${BB}000 --active ${ACT:-240} --field-p1 $L/cc_p1/q1_sub.npz --lr-fcur $L/cc_p1/control_J.npy --gcl"
    v="$BALX" ;;
  *) echo "unknown CONFIG $cfg"; exit 1 ;;
esac
tag=$lat; [ "${RMC_PHYSICS:-simple}" = real ] && tag=${lat}R
[ -n "$RMC_RESPONSES" ] && tag=${tag}x
base=$(( 2400000000 + 1000000 * ( $(echo "$tag $cfg" | cksum | cut -d" " -f1) % 2000 ) ))
v="$v ${SCOPE_EXTRA:-}"     # SCOPE_EXTRA: more stage8 arguments (smoke runs: a short start)
export lat L cfg v base tag ALLOC
cd $WT/examples/rmc
LNF=$L/vr2/u_resolve_lanes.npz
QA="--qoi-capture U238 --qoi-alloc 8 256 --qoi-lanes $L/r2 $LNF --qoi-lanes-primary"
# the constants hold the cone's response rates, so a response list has its own file
rh=""; [ -n "$RMC_RESPONSES" ] && rh=_resp$(echo "$RMC_RESPONSES" | cksum | cut -d" " -f1)
CF=$L/const_fixed_u238$rh.json; export CF QA
if [ ! -f $CF ]; then
  echo "$(date +%F\ %T) building $CF"
  rm -f $L/tq/${tag}_${cfg}cf.json
  bash production/run_lat.sh ${tag}_${cfg}cf --seed-base 996 $QA --const-fixed $CF --run-name ${tag}_${cfg}cf $ALLOC \
    --inactive 3 --active 4 --balance-reset 2 $v || true
  [ -f $CF ] || { echo "FAILED to build $CF (see $L/tq/${tag}_${cfg}cf.log)"; exit 1; }
fi
seq $first $last | xargs -P $npar -I{} bash -c '
  n=${tag}_${cfg}c{}; s=$((base + 1000 * {}))
  [ -n "$CELL_LOG" ] && export RMC_CELL_LOG=$L/tq/$n.cells.npz
  bash production/job.sh $n $L/tq 1000000 \
    bash production/run_lat.sh $n --seed-base $s $QA --const-fixed $CF --run-name $n $ALLOC $v
  [ -f $L/tq/$n.json ] && echo "ok $n" || { echo "FAILED $n"; tail -n 4 $L/tq/$n.log; }'
