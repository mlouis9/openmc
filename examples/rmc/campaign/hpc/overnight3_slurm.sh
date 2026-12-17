#!/bin/bash
# Round 5 (Slurm):
#   (a) noise_variants.sh: which sampled part of the residual evaluation carries its noise (1 node)
#   (b) d12N4L: designed rays, 4x population, 480 active generations, 36 replicas, 8 per node (5 jobs),
#       for the exact injection control with the round-4 iidN4 replicas as its independent table
#   (c) 48 more snapshot runs (64 lines, common design) for region-level basis coefficients (2 nodes)
#   (d) summary into $RMCDIR/hpc_out3 (report_noise.txt, report_d12N4L.txt, hpc_d12N4L.npz)
#   bash overnight3_slurm.sh
set -e
: "${HPC_PROJECT:?}"; : "${HPC_ENV:?}"; : "${RMCDIR:?}"
here=$(cd "$(dirname "$0")" && pwd)
part=""; [ -n "$HPC_PARTITION" ] && part="--partition $HPC_PARTITION"
mkdir -p $here/logs $RMCDIR/hpc_out3
common="--nodes 1 --exclusive --mem 0 --wckey $HPC_PROJECT $part"
ids=""
j=$(sbatch --parsable $common --time 04:00:00 --job-name rmc_noise --output $here/logs/noisevar_%j.out \
    --wrap "source $HPC_ENV; export OMP_NUM_THREADS=1; bash $here/noise_variants.sh 4 150")
echo "noise variants: job $j"; ids="$ids:$j"
for a in 101 109 117 125 133; do
  b=$((a + 7)); [ $b -gt 136 ] && b=136
  j=$(sbatch --parsable $common --time 10:00:00 --job-name rmc_d12N4L_$a --output $here/logs/rmc_d12N4L_$a.out \
      --wrap "source $HPC_ENV; export OMP_NUM_THREADS=1; bash $here/../run_campaign.sh d12N4L $a $b 8")
  echo "d12N4L $a-$b: job $j"; ids="$ids:$j"
done
for half in 1 2; do
  j=$(sbatch --parsable $common --time 04:00:00 --job-name rmc_podB_$half --output $here/logs/podB_${half}_%j.out \
      --wrap "source $HPC_ENV; export OMP_NUM_THREADS=1; cd $here; POD_FIRST=$(( 100 + (half - 1) * 24 + 1 )) bash pod_snapshots.sh 24 200 64 podB")
  echo "podB part $half: job $j"; ids="$ids:$j"
done
j=$(sbatch --parsable --dependency afterany$ids --nodes 1 --ntasks 1 --cpus-per-task 4 --mem 48G \
    --wckey $HPC_PROJECT $part --time 02:00:00 --job-name rmc_r5sum --output $here/logs/r5sum_%j.out \
    --wrap "source $HPC_ENV; bash $here/round5_summary.sh")
echo "summary: job $j (runs after the others)"
