#!/bin/bash
# Round 18 (Slurm): the add-back's importance matched to the response, and the allocation it moves.
# Results in $RMCDIR/hpc_out16. Theory and lab: reports/RMC_Twenty_Report (theory_lab/lab20).
#   Production draws add-back states from |r| times the pin FISSION-shape importance (shi_g30c.npz), which is
#   30-100x larger at thermal states near the fuel than in the moderator's resonance range, where U-238
#   capture's injection lives. The lab (production-like proposal) puts the cost of that mismatch at 4-7x in
#   regional capture's add-back injection variance. This round builds the capture table and tests it.
#   (a) build the regional-capture importance table shi_g30_capr.npz (stage8 --state-imp-response capture
#       --state-imp-build-only, one process), then the 50/50 table shi_g30_mix.npz (gates/imp_mix.py)
#   (b) c16c (R60 K12 s24 Z12k, control lanes, geometry file) with: c18cap (capture table), c18mix (50/50),
#       c18none (no importance: tests the mismatch itself), c18capZ6, c18capZ24 (the add-back states after the
#       lever), c18capB50 (half the bank: the fixed cost); 36 replicas each
#   (c) summary: file control, whole-fuel exact control, per-region parts, FOM against analog, the generation's
#       time split (gates/time_breakdown.py) and where the two tables differ (gates/imp_compare.py)
#   (d) scalability inputs (reports/RMC_Twenty_Report.tex): L, the collisions per neutron produced, from
#       three analog pincell runs with a collision tally (campaign/hpc/analog_supercell.py --collisions), and,
#       in the summary, the per-generation net emission per tag of every pack (gates/fission_net.py)
#   bash overnight16_slurm.sh            (CONFIGS="c18cap c18none" to run a subset)
set -e
: "${HPC_PROJECT:?}"; : "${HPC_ENV:?}"; : "${RMCDIR:?}"
here=$(cd "$(dirname "$0")" && pwd)
part=""; [ -n "$HPC_PARTITION" ] && part="--partition $HPC_PARTITION"
O=$RMCDIR/hpc_out16; mkdir -p $here/logs $O
CF=$RMCDIR/openmc-cf; GW=$RMCDIR/openmc-gcl
sha=$(git -C $CF rev-parse HEAD)
# python-only changes since round 16's build: move the worktree, keep its library
[ -f $GW/openmc/lib/libopenmc.so ] || { echo "no openmc-gcl build: run overnight14_slurm.sh first"; exit 1; }
git -C $GW checkout -q -f --detach $sha; echo "openmc-gcl at $(git -C $GW log --oneline -1)"
H=$GW/examples/rmc/campaign/hpc
CLEAN="unset WT RMCDIR CAMPAIGN THEORY ROOT RMC_ROOT RMC_FUEL_COMP"
common="--nodes 1 --exclusive --mem 0 --wckey $HPC_PROJECT $part"
CONFIGS=${CONFIGS:-"c18cap c18mix c18none c18capZ6 c18capZ24 c18capB50"}
sub() {  # sub NAME TIME DEP WRAP -> job id
  local d=""; [ -n "$3" ] && d="--dependency $3"
  sbatch --parsable $d $common --time $2 --job-name $1 --output $here/logs/$1.out --wrap "$4"
}
GARGS='--qoi-capture U238 --qoi-alloc 8 256 --const-fixed $ROOT/g30/const_fixed_u238.json --qoi-lanes $ROOT/g30/r2 $LN --qoi-lanes-primary --lr-lhs 12 --lr-rays 60 --lr-K 12 --lr-sites 24 --hybrid 16 1 12000 16 --field-p1 $ROOT/g30/cc_p1/q1_sub.npz --lr-fcur $ROOT/g30/cc_p1/control_J.npy --gcl'
jt=$(sub rmc_r18imp 08:00:00 "" "set -e; source $HPC_ENV; $CLEAN; export OMP_NUM_THREADS=1
  source $GW/examples/rmc/campaign/local_env.sh; cd \$WT/examples/rmc
  if [ ! -f \$ROOT/g30/shi_g30_capr.npz ]; then
    bash production/run_g30.sh capimp --seed-base 99100 $GARGS --run-name capimp \
      --state-importance \$ROOT/g30/shi_g30_capr.npz --state-imp-response capture --state-imp-build-only || true
    grep -i 'importance' \$ROOT/g30/tq/capimp.log | tail -3
  fi
  test -f \$ROOT/g30/shi_g30_capr.npz
  \$PYTHON gates/imp_mix.py \$ROOT/g30/shi_g30_mix.npz \$ROOT/g30/shi_g30c.npz \$ROOT/g30/shi_g30_capr.npz --w 0.5
  \$PYTHON gates/imp_compare.py \$ROOT/g30/shi_g30c.npz \$ROOT/g30/shi_g30_capr.npz")
echo "importance tables: job $jt"
ids=":$jt"
# (d) L from analog pincell runs with the collision tally (one node, three replicas in parallel)
jl=$(sub rmc_r18L 06:00:00 "" "source $HPC_ENV; $CLEAN; export OMP_NUM_THREADS=1
  source $GW/examples/rmc/campaign/local_env.sh
  export RMC_PITCH=3.0 RMC_MESH_N=28 RMC_CUTOFF=1e-5 OPENMC_CROSS_SECTIONS=\$XS HDF5_USE_FILE_LOCKING=FALSE PATH=\$WT/build/bin:\$PATH
  mkdir -p $O/analogL
  for s in 1 2 3; do \$PYTHON $H/analog_supercell.py 1 \$((880000 + s)) $O/analogL/anL_s\$s.json --collisions > $O/analogL/anL_s\$s.log 2>&1 & done; wait
  grep -h '\"L\"' $O/analogL/*.json | head -3")
echo "analog L: job $jl"; ids="$ids:$jl"
for c in $CONFIGS; do
  for r in "101 112" "113 124" "125 136"; do set -- $r
    j=$(sub rmc_${c}_$1 24:00:00 "afterok:$jt" "source $HPC_ENV; $CLEAN; export OMP_NUM_THREADS=1; bash $GW/examples/rmc/campaign/run_campaign.sh $c $1 $2 12")
    echo "$c $1-$2: job $j"; ids="$ids:$j"
  done
done
j=$(sbatch --parsable --dependency afterany$ids --nodes 1 --ntasks 1 --cpus-per-task 4 --mem 160G \
    --wckey $HPC_PROJECT $part --time 04:00:00 --job-name rmc_r18sum --output $here/logs/r18sum_%j.out \
    --wrap "source $HPC_ENV; $CLEAN; CONFIGS='$CONFIGS' bash $H/round18_summary.sh")
echo "summary: job $j (runs after the others)"
