#!/bin/bash
# Round 9 (Slurm). Results in $RMCDIR/hpc_out7 (analog replicas in $RMCDIR/hpc_out3/analog, an_n1m_*).
#   (a) analog pincell with U-238 capture by fuel region (the 60 regions of production's per-region capture),
#       96 replicas, 1 node: is analog's regional noise independent (per-region variance ~56x the whole)?
#   (b) clean residual snapshots: current-carrying field + 2048 lattice-control directions + 256 lines,
#       48 runs x 100 states on 2 nodes: the basis test without the evaluator noise floor
#   (c) summary: report_round9.txt (regional FOM of every production-length configuration against analog,
#       basis tests, production-measure injected weight)
#   bash overnight7_slurm.sh
set -e
: "${HPC_PROJECT:?}"; : "${HPC_ENV:?}"; : "${RMCDIR:?}"
here=$(cd "$(dirname "$0")" && pwd)
part=""; [ -n "$HPC_PARTITION" ] && part="--partition $HPC_PARTITION"
mkdir -p $here/logs $RMCDIR/hpc_out7
G30=$RMCDIR/rmc_local_campaign/vwork/g30
[ -f $G30/cc_p1/q1_sub.npz ] || { echo "no cc_p1: run round 7's field build first"; exit 1; }
common="--nodes 1 --exclusive --mem 0 --wckey $HPC_PROJECT $part"
ids=""
j=$(sbatch --parsable $common --time 06:00:00 --job-name rmc_anreg --output $here/logs/anreg_%j.out \
    --wrap "source $HPC_ENV; bash $here/analog_supercells.sh 1 1 96 96 --mesh")
echo "analog regional: job $j"; ids="$ids:$j"
for first in 1 25; do
  j=$(sbatch --parsable $common --time 12:00:00 --job-name rmc_clean$first --output $here/logs/clean${first}_%j.out \
      --wrap "source $HPC_ENV; export OMP_NUM_THREADS=1 POD_OUTROOT=hpc_out7 POD_FIXSTATES=1 POD_FIRST=$first POD_EXTRA='--field-p1 $G30/cc_p1/q1_sub.npz --lattice-cv 2048'; cd $here; bash pod_snapshots.sh 24 100 256 clean")
  echo "clean snapshots from run $first: job $j"; ids="$ids:$j"
done
j=$(sbatch --parsable --dependency afterany$ids --nodes 1 --ntasks 1 --cpus-per-task 4 --mem 64G \
    --wckey $HPC_PROJECT $part --time 03:00:00 --job-name rmc_r9sum --output $here/logs/r9sum_%j.out \
    --wrap "source $HPC_ENV; bash $here/round9_summary.sh")
echo "summary: job $j (runs after the others)"
