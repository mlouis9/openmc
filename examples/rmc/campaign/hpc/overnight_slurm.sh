#!/bin/bash
# Overnight round 3 (Slurm): reduced-basis snapshots + analog supercells, then the analyses.
#   bash overnight_slurm.sh [NPROC_POD=24] [REPS=48] [NS="1 2 3 5"]
# Results and reports go to $RMCDIR/hpc_out3 (copy that folder back).
set -e
: "${HPC_PROJECT:?}"; : "${HPC_ENV:?}"; : "${RMCDIR:?}"
here=$(cd "$(dirname "$0")" && pwd)
np=${1:-24}; reps=${2:-48}; NS=${3:-"1 2 3 5"}
part=""; [ -n "$HPC_PARTITION" ] && part="--partition $HPC_PARTITION"
mkdir -p $here/logs $RMCDIR/hpc_out3
common="--nodes 1 --exclusive --mem 0 --wckey $HPC_PROJECT $part"
ids=$(sbatch --parsable $common --time 03:00:00 --job-name rmc_pod --output $here/logs/pod_%j.out \
      --wrap "source $HPC_ENV; export OMP_NUM_THREADS=1; bash $here/pod_snapshots.sh $np")
echo "pod snapshots: job $ids"
for n in $NS; do
  w=$(( n <= 2 ? 2 : (n <= 3 ? 4 : 8) ))
  j=$(sbatch --parsable $common --time 0$w:00:00 --job-name rmc_an$n --output $here/logs/analog_n${n}_%j.out \
      --wrap "source $HPC_ENV; export OMP_NUM_THREADS=1; bash $here/analog_supercells.sh $n 1 $reps $reps")
  echo "analog n=$n: job $j"; ids="$ids:$j"
done
j=$(sbatch --parsable --dependency afterany:$ids --nodes 1 --ntasks 1 --cpus-per-task 4 --mem 32G \
    --wckey $HPC_PROJECT $part --time 01:00:00 --job-name rmc_r3sum --output $here/logs/r3sum_%j.out \
    --wrap "source $HPC_ENV; bash $here/round3_summary.sh")
echo "summary: job $j (runs after the others)"
