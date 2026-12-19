#!/bin/bash
# Round 14 (Slurm): the injection sampler's 2^4 factorial with the lane frozen (Volume III A1). Results in
# $RMCDIR/hpc_out12.
#   Round 13 removed the lane term with file A/B; the bank term B is now all of the regional variance, has no
#   run-level part (batch means see all of it) and does not fall with the bank's size. The rays, their energies and
#   collision sites, and the add-back states are the injection's sampling stages. Factors: long rays R 120/250,
#   sites per energy s 8/32, energies per ray K 4/16, add-back states Z 6000/24000; d12P1L with file A,
#   12 replicas x 480 generations per cell, one node per cell (16 nodes).
#   bash overnight12_slurm.sh
set -e
: "${HPC_PROJECT:?}"; : "${HPC_ENV:?}"; : "${RMCDIR:?}"
here=$(cd "$(dirname "$0")" && pwd)
part=""; [ -n "$HPC_PARTITION" ] && part="--partition $HPC_PARTITION"
mkdir -p $here/logs $RMCDIR/hpc_out12
CC=$RMCDIR/rmc_local_campaign/vwork/g30/cc_p1
[ -f $CC/ql_A.npz ] || { echo "no file A: run round 13 (overnight11_slurm.sh) first"; exit 1; }
common="--nodes 1 --exclusive --mem 0 --wckey $HPC_PROJECT $part"
ids=""
for R in 120 250; do for s in 8 32; do for K in 4 16; do for Z in 6 24; do
  c=facR${R}s${s}K${K}Z${Z}
  j=$(sbatch --parsable $common --time 24:00:00 --job-name rmc_$c --output $here/logs/rmc_$c.out \
      --wrap "source $HPC_ENV; export OMP_NUM_THREADS=1; bash $here/../run_campaign.sh $c 101 112 12")
  echo "$c: job $j"; ids="$ids:$j"
done; done; done; done
j=$(sbatch --parsable --dependency afterany$ids --nodes 1 --ntasks 1 --cpus-per-task 4 --mem 64G \
    --wckey $HPC_PROJECT $part --time 03:00:00 --job-name rmc_r14sum --output $here/logs/r14sum_%j.out \
    --wrap "source $HPC_ENV; bash $here/round14_summary.sh")
echo "summary: job $j (runs after the others)"
