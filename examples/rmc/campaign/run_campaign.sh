#!/bin/bash
# usage: bash run_campaign.sh CONFIG FIRST LAST NPAR
#   CONFIG iid  : production rays (calibration set)
#   CONFIG d12  : designed rays, --lr-lhs 12 (intervention set)
#   CONFIG m4, m8, m16, m32 : history macrosteps --macrostep m (normalization, k and amplitudes every m generations)
#   CONFIG m16d12 : macrostep 16 with designed rays 12
#   CONFIG nz3k, n10k : cheaper residual (add-back states 3000, or residual samples 10 000 per tag)
#   CONFIG c16a-d (round 16, --gcl, openmc-gcl worktree): a R120 K16 s8 Z24k; b = a + line allocation; c R60 K12 s24 Z12k
#          (round 14's model optimum); d R120 K4 s8 Z24k
#   CONFIG row<N>[r] (round 22): a row of N pins (lattice scaling), BPP thousand bank particles per pin (default 25),
#          ACT active generations (default 240); r: with the coarse rebalance (row.py)
#   CONFIG c25_<parts>[_r<rho>][_Z<k>][_M<n>][_B<k>][_R<rays>][_q][_s][_d|_m] (rounds 25-28): exact balancing (bal_config.sh, balance.py)
#   CONFIG c24cr, c24crE (round 24): c16c with the coarse rebalance to a table (RMC_CELL_REBAL, cellrebal.py)
#   CONFIG c21p (round 21): c16c with gate P1's per-region importance log (--p1-table $ROOT/g30/p1/p1_tables.npz)
#   CONFIG c21r (round 21): c16c seeds for the depletion responses on the QOI lanes (RMC_RESPONSES, at the node)
#   CONFIG c18<imp>[Z<k>][B<k>] (round 18): c16c with the add-back importance table cap (regional capture per neutron
#          produced), mix (50/50 with the fission shape) or none, at Z thousand add-back states and B thousand bank
#          particles (defaults 12 and 100: c16c's)
#   CONFIG d12P1GL, d12P1r120GL: d12P1L (250 / 120 rays) with the geometric control lanes logged (--gcl; needs the
#          round-15 build, run from the openmc-gcl worktree); d12P1t10L, d12P1t20L: d12P1L with a dead zone of 10 / 20
#          optical depths (production 30)
#   CONFIG facR<R>s<s>K<K>Z<Z>: round 14 factorial on d12P1L with file A's frozen lane flux: R long rays, s collision
#          sites per energy (--lr-sites), K incident energies per ray (--lr-K), Z thousand add-back states
#   CONFIG d12P1FAL, d12P1FBL, d12P1r90FAL, d12P1r90FBL: d12P1L at 250 / 90 long rays with the frozen lane flux
#          of file A or B ($ROOT/g30/cc_p1/ql_{A,B}.npz, two independent builds; round 13, Volume III test L1)
#   CONFIG d12P1r120L, d12P1r60L, d12r120L: fewer long rays (120, 60; production 250), production length
#          (round 12: the rays are half of each generation's cost but ~5% of the whole-fuel variance)
#   CONFIG d12r1kL, d12P1r1kL, d12P1S24kr1kL: production length with 1000 long rays, with the current-carrying
#          field, and with 24 000 add-back states (round 12: whole-fuel and per-region capture together)
#   CONFIG d12r500, d12r1k, d12r2k: d12 with 500 / 1000 / 2000 long rays per generation (production 250), 120 active
#          generations (round 11: the lane term's share of per-region variance)
#   CONFIG d12P1mgL: d12 with the current-carrying field and 2048 control directions; iidP1mgL, iidP1L: iid
#          tables for the exact control of the P1 configurations (a table must come from the same field);
#          d12mg2048L2: a replicate of d12mg2048L with fresh seeds (round 8)
#   CONFIG d12mg512L, d12mg2048L : production length with 512 / 2048 directions for the lattice control's mean
#          (production: 128); d12P1L: with the current-carrying field (needs $ROOT/g30/cc_p1, round 7)
#   CONFIG d12S12kL, d12S24kL : production length with 12 000 / 24 000 add-back states; iidL2: 72 more iidL
#          replicas (fresh seeds) as a large independent table for the exact injection control
#   CONFIG iidL, d12L : production length, 480 active generations (iid / designed rays 12)
#   CONFIG iidN4, d12N4, m16N4 : four times the population (bank and add-back draws 400 000); about 4x time, more memory
# Replica i runs with seed base SEEDBASE+1000*i; FIRST..LAST is inclusive. NPAR replicas run at once.
# Restart-safe: finished replicas (NAME.json present) are skipped, interrupted ones start again.
source "$(cd "$(dirname "$0")" && pwd)/local_env.sh"
[ -f "$CAMPAIGN/.paths_prefix" ] || { echo "run setup_local.sh first"; exit 1; }
mkdir -p $ROOT/g30/tq
cfg=$1; first=$2; last=$3; npar=${4:-2}
case $cfg in
  iid) extra=""; base=200000 ;;
  d12) extra="--lr-lhs 12"; base=400000 ;;
  m4)  extra="--macrostep 4"; base=600000 ;;
  m16) extra="--macrostep 16"; base=800000 ;;
  m8)  extra="--macrostep 8"; base=2000000 ;;
  m32) extra="--macrostep 32"; base=3000000 ;;
  m16d12) extra="--macrostep 16 --lr-lhs 12"; base=4000000 ;;
  nz3k) extra="--hybrid 16 1 3000 16"; base=7000000 ;;
  n10k) extra="--N 10000 --N-f 10000"; base=8000000 ;;
  iidL) extra="--active 480"; base=9000000 ;;
  d12L) extra="--lr-lhs 12 --active 480"; base=10000000 ;;
  iidN4) extra="--N-B 400000 --N-delta 400000"; base=5000000 ;;
  d12N4) extra="--lr-lhs 12 --N-B 400000 --N-delta 400000"; base=11000000 ;;
  c19r) extra="--lr-lhs 12 --lr-rays 60 --lr-K 12 --lr-sites 24 --hybrid 16 1 12000 16 --active 480 --field-p1 $ROOT/g30/cc_p1/q1_sub.npz --lr-fcur $ROOT/g30/cc_p1/control_J.npy --gcl"; base=1950000000 ;;   # c16c, other seeds (round 19: depletion responses at the node, RMC_RESPONSES)
  c21p) extra="--lr-lhs 12 --lr-rays 60 --lr-K 12 --lr-sites 24 --hybrid 16 1 12000 16 --active 480 --field-p1 $ROOT/g30/cc_p1/q1_sub.npz --lr-fcur $ROOT/g30/cc_p1/control_J.npy --gcl --p1-table $ROOT/g30/p1/p1_tables.npz"; base=2100000000 ;;   # c16c with gate P1's per-region importance log (round 21)
  c21r) extra="--lr-lhs 12 --lr-rays 60 --lr-K 12 --lr-sites 24 --hybrid 16 1 12000 16 --active 480 --field-p1 $ROOT/g30/cc_p1/q1_sub.npz --lr-fcur $ROOT/g30/cc_p1/control_J.npy --gcl"; base=2150000000 ;;   # c16c, the responses on the QOI lanes at the node (round 21, RMC_RESPONSES)
  c22r) extra="--lr-lhs 12 --lr-rays 60 --lr-K 12 --lr-sites 24 --hybrid 16 1 12000 16 --active 480 --field-p1 $ROOT/g30/cc_p1/q1_sub.npz --lr-fcur $ROOT/g30/cc_p1/control_J.npy --gcl"; base=2200000000 ;;   # c21r with the responses' share of the tally-only energies (RMC_RESP_MIX, default 0.25; round 22)
  row[0-9]*) # round 22: the lattice scaling study, a row of N pins (stage8 --row, row.py), c16c's allocation with
      # BPP thousand bank particles per pin (default 25) and ACT active generations (default 240); suffix r: with
      # the coarse rebalance of the bank's pin-wise weight
      # suffix z (round 23): the add-back states scaled with N (12 000 per pin), so that every pin's injection has
      # the single pin's sample count, as distinct pins in a core would
      # suffix x (round 25): run with the flights' pin crossing fixed (row_cross; every row run before round 25 kept
      # most flights in their own pin), a name of its own so that the old runs are not taken for new ones
      # suffix B<parts> (round 25): exact balancing per pin (bal_config.sh's letters)
      [[ $cfg =~ ^row([0-9]+)(r?)(z?)(x?)(B([bhij]+))?$ ]] || { echo "bad CONFIG $cfg"; exit 1; }
      rowB=${BASH_REMATCH[6]}
      rn=${BASH_REMATCH[1]}; rr=${BASH_REMATCH[2]}; rz=${BASH_REMATCH[3]}; bpp=${BPP:-25}; nb=$(( rn * bpp * 1000 ))
      nz=12000; [ -n "$rz" ] && nz=$(( 12000 * rn ))
      extra="--lr-lhs 12 --lr-rays 60 --lr-K 12 --lr-sites 24 --hybrid 16 1 $nz 16 --active ${ACT:-240} --field-p1 $ROOT/g30/cc_p1/q1_sub.npz --lr-fcur $ROOT/g30/cc_p1/control_J.npy --gcl --row $rn --N-B $nb --N-delta $nb"
      [ -n "$rr" ] && extra="$extra --row-rebalance mean"
      base=$(( 2300000000 + 1000000 * rn + ( ${#rr} * 500000 ) + ( ${#rz} * 250000 ) ))
      if [ -n "$rowB" ]; then
        source $WT/examples/rmc/campaign/bal_config.sh
        bal_parse $rowB $ROOT/g30 || exit 1
        extra="$extra $BALX"; base=$(( base + 300000000 + 10000 * ( $(echo "$rowB" | cksum | cut -d" " -f1) % 20 ) ))
      fi ;;
  c16a) extra="--lr-lhs 12 --lr-rays 120 --lr-K 16 --hybrid 16 1 24000 16 --active 480 --field-p1 $ROOT/g30/cc_p1/q1_sub.npz --lr-fcur $ROOT/g30/cc_p1/control_J.npy --gcl"; base=964000000 ;;
  c16b) extra="--lr-lhs 12 --lr-rays 120 --lr-K 16 --hybrid 16 1 24000 16 --hybrid-lines 1 4 64 4 --active 480 --field-p1 $ROOT/g30/cc_p1/q1_sub.npz --lr-fcur $ROOT/g30/cc_p1/control_J.npy --gcl"; base=965000000 ;;
  c16c) extra="--lr-lhs 12 --lr-rays 60 --lr-K 12 --lr-sites 24 --hybrid 16 1 12000 16 --active 480 --field-p1 $ROOT/g30/cc_p1/q1_sub.npz --lr-fcur $ROOT/g30/cc_p1/control_J.npy --gcl"; base=966000000 ;;
  c16d) extra="--lr-lhs 12 --lr-rays 120 --hybrid 16 1 24000 16 --active 480 --field-p1 $ROOT/g30/cc_p1/q1_sub.npz --lr-fcur $ROOT/g30/cc_p1/control_J.npy --gcl"; base=967000000 ;;
  d12P1GL) extra="--lr-lhs 12 --active 480 --field-p1 $ROOT/g30/cc_p1/q1_sub.npz --lr-fcur $ROOT/g30/cc_p1/control_J.npy --gcl"; base=960000000 ;;
  d12P1r120GL) extra="--lr-lhs 12 --lr-rays 120 --active 480 --field-p1 $ROOT/g30/cc_p1/q1_sub.npz --lr-fcur $ROOT/g30/cc_p1/control_J.npy --gcl"; base=961000000 ;;
  d12P1t10L) extra="--lr-lhs 12 --lr-tau 10 --active 480 --field-p1 $ROOT/g30/cc_p1/q1_sub.npz --lr-fcur $ROOT/g30/cc_p1/control_J.npy"; base=962000000 ;;
  d12P1t20L) extra="--lr-lhs 12 --lr-tau 20 --active 480 --field-p1 $ROOT/g30/cc_p1/q1_sub.npz --lr-fcur $ROOT/g30/cc_p1/control_J.npy"; base=963000000 ;;
  d12P1FAL) extra="--lr-lhs 12 --active 480 --field-p1 $ROOT/g30/cc_p1/q1_sub.npz --lr-fcur $ROOT/g30/cc_p1/control_J.npy --ql-frozen $ROOT/g30/cc_p1/ql_A.npz"; base=32000000 ;;
  d12P1FBL) extra="--lr-lhs 12 --active 480 --field-p1 $ROOT/g30/cc_p1/q1_sub.npz --lr-fcur $ROOT/g30/cc_p1/control_J.npy --ql-frozen $ROOT/g30/cc_p1/ql_B.npz"; base=33000000 ;;
  d12P1r90FAL) extra="--lr-lhs 12 --lr-rays 90 --active 480 --field-p1 $ROOT/g30/cc_p1/q1_sub.npz --lr-fcur $ROOT/g30/cc_p1/control_J.npy --ql-frozen $ROOT/g30/cc_p1/ql_A.npz"; base=34000000 ;;
  d12P1r90FBL) extra="--lr-lhs 12 --lr-rays 90 --active 480 --field-p1 $ROOT/g30/cc_p1/q1_sub.npz --lr-fcur $ROOT/g30/cc_p1/control_J.npy --ql-frozen $ROOT/g30/cc_p1/ql_B.npz"; base=35000000 ;;
  d12P1r120L) extra="--lr-lhs 12 --lr-rays 120 --active 480 --field-p1 $ROOT/g30/cc_p1/q1_sub.npz --lr-fcur $ROOT/g30/cc_p1/control_J.npy"; base=29000000 ;;
  d12P1r60L) extra="--lr-lhs 12 --lr-rays 60 --active 480 --field-p1 $ROOT/g30/cc_p1/q1_sub.npz --lr-fcur $ROOT/g30/cc_p1/control_J.npy"; base=30000000 ;;
  d12r120L) extra="--lr-lhs 12 --lr-rays 120 --active 480"; base=31000000 ;;
  d12r1kL) extra="--lr-lhs 12 --lr-rays 1000 --active 480"; base=26000000 ;;
  d12P1r1kL) extra="--lr-lhs 12 --lr-rays 1000 --active 480 --field-p1 $ROOT/g30/cc_p1/q1_sub.npz --lr-fcur $ROOT/g30/cc_p1/control_J.npy"; base=27000000 ;;
  d12P1S24kr1kL) extra="--lr-lhs 12 --lr-rays 1000 --hybrid 16 1 24000 16 --active 480 --field-p1 $ROOT/g30/cc_p1/q1_sub.npz --lr-fcur $ROOT/g30/cc_p1/control_J.npy"; base=28000000 ;;
  d12r500) extra="--lr-lhs 12 --lr-rays 500"; base=23000000 ;;
  d12r1k) extra="--lr-lhs 12 --lr-rays 1000"; base=24000000 ;;
  d12r2k) extra="--lr-lhs 12 --lr-rays 2000"; base=25000000 ;;
  d12P1mgL) extra="--lr-lhs 12 --lattice-cv 2048 --active 480 --field-p1 $ROOT/g30/cc_p1/q1_sub.npz --lr-fcur $ROOT/g30/cc_p1/control_J.npy"; base=20000000 ;;
  iidP1mgL) extra="--lattice-cv 2048 --active 480 --field-p1 $ROOT/g30/cc_p1/q1_sub.npz --lr-fcur $ROOT/g30/cc_p1/control_J.npy"; base=19000000 ;;
  iidP1L) extra="--active 480 --field-p1 $ROOT/g30/cc_p1/q1_sub.npz --lr-fcur $ROOT/g30/cc_p1/control_J.npy"; base=22000000 ;;
  d12mg2048L2) extra="--lr-lhs 12 --lattice-cv 2048 --active 480"; base=21000000 ;;
  d12mg512L) extra="--lr-lhs 12 --lattice-cv 512 --active 480"; base=16000000 ;;
  d12mg2048L) extra="--lr-lhs 12 --lattice-cv 2048 --active 480"; base=17000000 ;;
  d12P1L) extra="--lr-lhs 12 --active 480 --field-p1 $ROOT/g30/cc_p1/q1_sub.npz --lr-fcur $ROOT/g30/cc_p1/control_J.npy"; base=18000000 ;;
  d12S12kL) extra="--lr-lhs 12 --hybrid 16 1 12000 16 --active 480"; base=13000000 ;;
  d12S24kL) extra="--lr-lhs 12 --hybrid 16 1 24000 16 --active 480"; base=14000000 ;;
  iidL2) extra="--active 480"; base=15000000 ;;
  d12N4L) extra="--lr-lhs 12 --N-B 400000 --N-delta 400000 --active 480"; base=12000000 ;;
  m16N4) extra="--macrostep 16 --N-B 400000 --N-delta 400000"; base=6000000 ;;
  c18*) # round 18: c16c with the add-back's importance table matched to the response (and allocation variants):
         #   c18<imp>[Z<thousand add-back states>][B<thousand bank particles>], imp = cap (regional capture per neutron
         #   produced, shi_g30_capr.npz), mix (50/50 with the fission shape, shi_g30_mix.npz), none (no importance)
    [[ $cfg =~ ^c18(cap|mix|none|shape)(Z([0-9]+))?(B([0-9]+))?$ ]] || { echo "bad CONFIG $cfg"; exit 1; }
    ci=${BASH_REMATCH[1]}; cZ=${BASH_REMATCH[3]:-12}; cB=${BASH_REMATCH[5]:-100}
    case $ci in
      cap)  imp="--state-importance $ROOT/g30/shi_g30_capr.npz" ;;
      mix)  imp="--state-importance $ROOT/g30/shi_g30_mix.npz" ;;
      none) imp="--state-imp-gamma 0" ;;
      shape) imp="" ;;   # production's fission-shape table (= c16c at the default bank; round 19's bank scan)
    esac
    extra="--lr-lhs 12 --lr-rays 60 --lr-K 12 --lr-sites 24 --hybrid 16 1 ${cZ}000 16 --N-B ${cB}000 --N-delta ${cB}000 --active 480 --field-p1 $ROOT/g30/cc_p1/q1_sub.npz --lr-fcur $ROOT/g30/cc_p1/control_J.npy --gcl $imp"
    base=$(( 980000000 + 1000000 * ( $(echo "c18 $ci $cZ $cB" | cksum | cut -d" " -f1) % 900 ) )) ;;
  c25_*) # round 25: exact balancing and the smaller-residual oracle (bal_config.sh, balance.py)
    source $WT/examples/rmc/campaign/bal_config.sh
    bal_parse ${cfg#c25_} $ROOT/g30 || exit 1
    extra="--lr-lhs $BQ --lr-rays $BR --lr-K 12 --lr-sites 24 --hybrid 16 1 ${BZ}000 $BM --N-B ${BB}000 --N-delta ${BB}000 --active 480 --field-p1 $ROOT/g30/cc_p1/q1_sub.npz --lr-fcur $ROOT/g30/cc_p1/control_J.npy --gcl $BALX"
    base=$(( 2700000000 + 1000000 * ( $(echo "c25 $cfg" | cksum | cut -d" " -f1) % 900 ) )) ;;
  c24cr|c24crE) # round 24: c16c with the single pin's coarse rebalance of the bank to a fixed table (cellrebal.py;
    # cr: the 84 cells of cells.py, crE: tag x energy band), the table from round 17's 108 c16c replicas
    extra="--lr-lhs 12 --lr-rays 60 --lr-K 12 --lr-sites 24 --hybrid 16 1 12000 16 --active 480 --field-p1 $ROOT/g30/cc_p1/q1_sub.npz --lr-fcur $ROOT/g30/cc_p1/control_J.npy --gcl"
    export RMC_CELL_REBAL=${RMC_CELL_REBAL:-$ROOT/g30/cellreb/table.npz}
    [ -f $RMC_CELL_REBAL ] || { echo "missing $RMC_CELL_REBAL (gates/cell_table.py)"; exit 1; }
    if [ $cfg = c24cr ]; then export RMC_CELL_REBAL_MODE=cells; base=2600000500; else export RMC_CELL_REBAL_MODE=tagE; base=2610000500; fi ;;
  gR*) # round 17: d12P1L with the geometric control lanes at allocation gR<rays>K<energies>s<sites>Z<add-back states, thousands>
    [[ $cfg =~ ^gR([0-9]+)K([0-9]+)s([0-9]+)Z([0-9]+)$ ]] || { echo "bad CONFIG $cfg"; exit 1; }
    gRr=${BASH_REMATCH[1]}; gK=${BASH_REMATCH[2]}; gs=${BASH_REMATCH[3]}; gZ=${BASH_REMATCH[4]}
    extra="--lr-lhs 12 --lr-rays $gRr --lr-K $gK --lr-sites $gs --hybrid 16 1 ${gZ}000 16 --active 480 --field-p1 $ROOT/g30/cc_p1/q1_sub.npz --lr-fcur $ROOT/g30/cc_p1/control_J.npy --gcl"
    base=$(( 970000000 + 1000000 * ( $(echo "g $gRr $gK $gs $gZ" | cksum | cut -d" " -f1) % 900 ) )) ;;
  facR*) # round 14 factorial (Volume III A1 with the lane frozen): facR<rays>s<sites>K<energies>Z<add-back states, thousands>
    [[ $cfg =~ ^facR([0-9]+)s([0-9]+)K([0-9]+)Z([0-9]+)$ ]] || { echo "bad factorial CONFIG $cfg"; exit 1; }
    fR=${BASH_REMATCH[1]}; fs=${BASH_REMATCH[2]}; fK=${BASH_REMATCH[3]}; fZ=${BASH_REMATCH[4]}
    extra="--lr-lhs 12 --lr-rays $fR --lr-sites $fs --lr-K $fK --hybrid 16 1 ${fZ}000 16 --active 480 --field-p1 $ROOT/g30/cc_p1/q1_sub.npz --lr-fcur $ROOT/g30/cc_p1/control_J.npy --ql-frozen $ROOT/g30/cc_p1/ql_A.npz"
    base=$(( 40000000 + 1000000 * ( $(echo "$fR $fs $fK $fZ" | cksum | cut -d" " -f1) % 900 ) )) ;;
  *) echo "unknown CONFIG $cfg"; exit 1 ;;
esac
export cfg extra base
cd $WT/examples/rmc
# The frozen-field constants. With RMC_RESPONSES they must also hold the cone correction's response rates, so
# those runs use their own file (_resp). A missing file is built once here by a short run, before the replicas,
# which would otherwise all build it at once; CONST_ONLY=1 builds it and stops (a job the replicas depend on).
CF=$ROOT/g30/const_fixed_u238${RMC_RESPONSES:+_resp}.json; export CF
if [ ! -f $CF ]; then
  echo "$(date +%F\ %T) building $CF"
  rm -f $ROOT/g30/tq/${cfg}cf.json
  bash production/run_g30.sh ${cfg}cf --seed-base 997 --qoi-capture U238 --qoi-alloc 8 256 \
    --const-fixed $CF --qoi-lanes $ROOT/g30/r2 $LN --qoi-lanes-primary --run-name ${cfg}cf $extra \
    --inactive 3 --active 4 --balance-reset 2 || true
  [ -f $CF ] || { echo "FAILED to build $CF (see $ROOT/g30/tq/${cfg}cf.log)"; exit 1; }
  echo "$(date +%F\ %T) built $CF"
fi
[ -n "$CONST_ONLY" ] && exit 0
seq $first $last | xargs -P $npar -I{} bash -c '
  n=${cfg}c{}; s=$((base + 1000 * {}))
  export RMC_CELL_LOG=$ROOT/g30/tq/$n.cells.npz   # bank signed/absolute weight per tag x energy x radial cell, every generation
  bash production/job.sh $n $ROOT/g30/tq 1000000 \
    bash production/run_g30.sh $n --seed-base $s --qoi-capture U238 --qoi-alloc 8 256 \
      --const-fixed $CF --qoi-lanes $ROOT/g30/r2 $LN --qoi-lanes-primary --run-name $n $extra
  if [ -f $ROOT/g30/tq/$n.json ]; then echo "$(date +%F\ %T) done $n"; else echo "$(date +%F\ %T) FAILED $n (see $ROOT/g30/tq/$n.log)"; fi'
