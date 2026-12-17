#!/bin/bash
# Round 6 (Slurm). Results in $RMCDIR/hpc_out4.
#   (a) line scan: the same add-back states evaluated with 16, 64, 256 and 1024 backward lines
#       (12 runs x 100 states each, one node per line count): is the evaluator noise line noise?
#   (b) add-back state scaling at production length: d12 with 12 000 and 24 000 states
#       (36 replicas x 480 active generations each, 12 per node)
#   (c) iidL2: 72 fresh iid production-length replicas, a large independent table for the exact
#       injection control (24 per node)
#   (d) the laboratory campaigns' missing tasks (A2 at 24 workers, A1 at 48)
#   (e) summary: report_round6.txt
#   bash overnight4_slurm.sh
set -e
: "${HPC_PROJECT:?}"; : "${HPC_ENV:?}"; : "${RMCDIR:?}"
here=$(cd "$(dirname "$0")" && pwd)
part=""; [ -n "$HPC_PARTITION" ] && part="--partition $HPC_PARTITION"
mkdir -p $here/logs $RMCDIR/hpc_out4
common="--nodes 1 --exclusive --mem 0 --wckey $HPC_PROJECT $part"
ids=""
for M in 16 64 256 1024; do
  j=$(sbatch --parsable $common --time 12:00:00 --job-name rmc_lines$M --output $here/logs/lines${M}_%j.out \
      --wrap "source $HPC_ENV; export OMP_NUM_THREADS=1; cd $here; POD_OUTROOT=hpc_out4 POD_FIXSTATES=1 bash pod_snapshots.sh 12 100 $M lines_$M")
  echo "line scan M=$M: job $j"; ids="$ids:$j"
done
sub() {  # config first last per_node
  for ((a = $2; a <= $3; a += $4)); do
    b=$((a + $4 - 1)); [ $b -gt $3 ] && b=$3
    j=$(sbatch --parsable $common --time 12:00:00 --job-name rmc_$1_$a --output $here/logs/rmc_$1_$a.out \
        --wrap "source $HPC_ENV; export OMP_NUM_THREADS=1; bash $here/../run_campaign.sh $1 $a $b $4")
    echo "$1 $a-$b: job $j"; ids="$ids:$j"
  done
}
sub d12S12kL 101 136 12
sub d12S24kL 101 136 12
sub iidL2 101 172 24
lab=$here/../../theory_lab
j=$(cd $lab && sbatch --parsable $common --time 08:00:00 --job-name rmc_labmc --output $here/logs/labmc_%j.out \
    --export=ALL,KIND=mc,OUT=$RMCDIR/theory_lab/mc,NPAR=24 bitterroot_lab.slurm)
echo "lab A2 rerun: job $j"; ids="$ids:$j"
j=$(cd $lab && sbatch --parsable $common --time 04:00:00 --job-name rmc_labsw --output $here/logs/labsw_%j.out \
    --export=ALL,KIND=sweep,OUT=$RMCDIR/theory_lab/sweep,NPAR=48 bitterroot_lab.slurm)
echo "lab A1 rerun: job $j"; ids="$ids:$j"
j=$(sbatch --parsable --dependency afterany$ids --nodes 1 --ntasks 1 --cpus-per-task 4 --mem 64G \
    --wckey $HPC_PROJECT $part --time 03:00:00 --job-name rmc_r6sum --output $here/logs/r6sum_%j.out \
    --wrap "source $HPC_ENV; bash $here/round6_summary.sh")
echo "summary: job $j (runs after the others)"
