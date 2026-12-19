#!/bin/bash
# Round 12 (Slurm): whole-fuel and per-region capture together, production length. Results in $RMCDIR/hpc_out10.
#   (a) d12r1kL: designed rays with 1000 long rays per generation (production 250)
#   (b) d12P1r1kL: + the current-carrying field (best whole-fuel setting, round 8)
#   (c) d12P1S24kr1kL: + 24 000 add-back states (the bank part of per-region variance follows the injected
#       weight; four times the states lowered per-region variance 19%)
#   36 replicas x 480 generations each, 12 per node (9 nodes); controls with round 8's tables (iidL2 for (a),
#   iidP1L for (b) and (c): long rays and the add-back state count leave the injection's mean unchanged)
#   (d) summary: report_round12.txt
#   bash overnight10_slurm.sh
set -e
: "${HPC_PROJECT:?}"; : "${HPC_ENV:?}"; : "${RMCDIR:?}"
here=$(cd "$(dirname "$0")" && pwd)
part=""; [ -n "$HPC_PARTITION" ] && part="--partition $HPC_PARTITION"
mkdir -p $here/logs $RMCDIR/hpc_out10
[ -f $RMCDIR/rmc_local_campaign/vwork/g30/cc_p1/q1_sub.npz ] || { echo "no cc_p1: run round 7's field build first"; exit 1; }
common="--nodes 1 --exclusive --mem 0 --wckey $HPC_PROJECT $part"
ids=""
for c in d12r1kL d12P1r1kL d12P1S24kr1kL; do
  for a in 101 113 125; do
    b=$((a + 11))
    j=$(sbatch --parsable $common --time 16:00:00 --job-name rmc_${c}_$a --output $here/logs/rmc_${c}_$a.out \
        --wrap "source $HPC_ENV; export OMP_NUM_THREADS=1; bash $here/../run_campaign.sh $c $a $b 12")
    echo "$c $a-$b: job $j"; ids="$ids:$j"
  done
done
j=$(sbatch --parsable --dependency afterany$ids --nodes 1 --ntasks 1 --cpus-per-task 4 --mem 64G \
    --wckey $HPC_PROJECT $part --time 03:00:00 --job-name rmc_r12sum --output $here/logs/r12sum_%j.out \
    --wrap "source $HPC_ENV; bash $here/round12_summary.sh")
echo "summary: job $j (runs after the others)"
