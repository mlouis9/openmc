#!/bin/bash
# Overnight round 4 (Slurm), alongside round 3:
#   (a) reduced-basis snapshots with 256 lines per point (4x less line noise than round 3), so the
#       number of useful modes is not limited by the noise of the per-snapshot coefficient fit;
#   (b) population scaling: iidN4 and d12N4 (4x bank and add-back draws), 32 replicas each,
#       8 replicas per node (memory per replica is about 4x production's), against round 1's iid/d12;
#   (c) a summary after both, into $RMCDIR/hpc_out3 (report_pod256.txt, report_N4.txt, hpc_*N4.npz).
#   bash overnight2_slurm.sh
set -e
: "${HPC_PROJECT:?}"; : "${HPC_ENV:?}"; : "${RMCDIR:?}"
here=$(cd "$(dirname "$0")" && pwd)
part=""; [ -n "$HPC_PARTITION" ] && part="--partition $HPC_PARTITION"
mkdir -p $here/logs $RMCDIR/hpc_out3
common="--nodes 1 --exclusive --mem 0 --wckey $HPC_PROJECT $part"
ids=""
for half in 1 2; do       # two nodes of 24 runs: 9600 snapshots
  j=$(sbatch --parsable $common --time 08:00:00 --job-name rmc_pod256_$half --output $here/logs/pod256_${half}_%j.out \
      --wrap "source $HPC_ENV; export OMP_NUM_THREADS=1; cd $here; POD_FIRST=$(( (half - 1) * 24 + 1 )) bash pod_snapshots.sh 24 200 256 pod256")
  echo "pod256 part $half: job $j"; ids="$ids:$j"
done
for c in iidN4 d12N4; do
  for a in 101 109 117 125; do
    j=$(sbatch --parsable $common --time 12:00:00 --job-name rmc_${c}_$a --output $here/logs/rmc_${c}_$a.out \
        --wrap "source $HPC_ENV; export OMP_NUM_THREADS=1; bash $here/../run_campaign.sh $c $a $((a + 7)) 8")
    echo "$c $a-$((a + 7)): job $j"; ids="$ids:$j"
  done
done
j=$(sbatch --parsable --dependency afterany$ids --nodes 1 --ntasks 1 --cpus-per-task 4 --mem 48G \
    --wckey $HPC_PROJECT $part --time 02:00:00 --job-name rmc_r4sum --output $here/logs/r4sum_%j.out \
    --wrap "source $HPC_ENV; bash $here/round4_summary.sh")
echo "summary: job $j (runs after the others)"
