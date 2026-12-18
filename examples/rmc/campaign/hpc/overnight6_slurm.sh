#!/bin/bash
# Round 8 (Slurm). Results in $RMCDIR/hpc_out6. Needs round 7's $ROOT/g30/cc_p1.
#   (a) d12P1mgL: designed rays + current-carrying field + 2048 control directions, 36 x 480
#   (b) iidP1mgL (72 x 480) and iidP1L (72 x 480): exact-control tables from the same field as (a) and
#       round 7's d12P1L (a table from another field biases the control: round 7, d12P1L with iidL2)
#   (c) d12mg2048L2: 36 fresh replicas of d12mg2048L, to confirm its controlled ratio 0.377
#   (d) summary: report_round8.txt
#   bash overnight6_slurm.sh
set -e
: "${HPC_PROJECT:?}"; : "${HPC_ENV:?}"; : "${RMCDIR:?}"
here=$(cd "$(dirname "$0")" && pwd)
part=""; [ -n "$HPC_PARTITION" ] && part="--partition $HPC_PARTITION"
mkdir -p $here/logs $RMCDIR/hpc_out6
[ -f $RMCDIR/rmc_local_campaign/vwork/g30/cc_p1/q1_sub.npz ] || { echo "no cc_p1: run round 7's field build first"; exit 1; }
common="--nodes 1 --exclusive --mem 0 --wckey $HPC_PROJECT $part"
ids=""
sub() {  # config first last per_node
  for ((a = $2; a <= $3; a += $4)); do
    b=$((a + $4 - 1)); [ $b -gt $3 ] && b=$3
    j=$(sbatch --parsable $common --time 14:00:00 --job-name rmc_$1_$a --output $here/logs/rmc_$1_$a.out \
        --wrap "source $HPC_ENV; export OMP_NUM_THREADS=1; bash $here/../run_campaign.sh $1 $a $b $4")
    echo "$1 $a-$b: job $j"; ids="$ids:$j"
  done
}
sub d12P1mgL 101 136 12
sub iidP1mgL 101 172 12
sub iidP1L 101 172 12
sub d12mg2048L2 101 136 12
j=$(sbatch --parsable --dependency afterany$ids --nodes 1 --ntasks 1 --cpus-per-task 4 --mem 64G \
    --wckey $HPC_PROJECT $part --time 03:00:00 --job-name rmc_r8sum --output $here/logs/r8sum_%j.out \
    --wrap "source $HPC_ENV; bash $here/round8_summary.sh")
echo "summary: job $j (runs after the others)"
