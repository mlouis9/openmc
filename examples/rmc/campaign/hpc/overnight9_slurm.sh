#!/bin/bash
# Round 11 (Slurm): long rays and the lane term of per-region capture. Results in $RMCDIR/hpc_out9.
#   (a) d12 with 500, 1000 and 2000 long rays per generation (production 250), 36 replicas x 120 active
#       generations each, 12 per node (9 nodes): the lane term carries ~45% of every region's variance
#   (b) summary: report_round11.txt (per-region variance by part, cost, regional FOM against analog)
#   bash overnight9_slurm.sh
set -e
: "${HPC_PROJECT:?}"; : "${HPC_ENV:?}"; : "${RMCDIR:?}"
here=$(cd "$(dirname "$0")" && pwd)
part=""; [ -n "$HPC_PARTITION" ] && part="--partition $HPC_PARTITION"
mkdir -p $here/logs $RMCDIR/hpc_out9
common="--nodes 1 --exclusive --mem 0 --wckey $HPC_PROJECT $part"
ids=""
for c in d12r500 d12r1k d12r2k; do
  for a in 101 113 125; do
    b=$((a + 11))
    j=$(sbatch --parsable $common --time 10:00:00 --job-name rmc_${c}_$a --output $here/logs/rmc_${c}_$a.out \
        --wrap "source $HPC_ENV; export OMP_NUM_THREADS=1; bash $here/../run_campaign.sh $c $a $b 12")
    echo "$c $a-$b: job $j"; ids="$ids:$j"
  done
done
j=$(sbatch --parsable --dependency afterany$ids --nodes 1 --ntasks 1 --cpus-per-task 4 --mem 64G \
    --wckey $HPC_PROJECT $part --time 02:00:00 --job-name rmc_r11sum --output $here/logs/r11sum_%j.out \
    --wrap "source $HPC_ENV; bash $here/round11_summary.sh")
echo "summary: job $j (runs after the others)"
