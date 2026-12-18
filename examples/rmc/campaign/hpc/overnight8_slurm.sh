#!/bin/bash
# Round 10 (Slurm): a like-for-like analog reference. Results in $RMCDIR/hpc_out8.
#   (a) the analog pincell with capture by fuel region at RMC's load (12 runs per node, as every RMC
#       production-length job), 48 replicas with round 9's seeds (identical histories, so only the time per
#       generation differs from round 9's 96-per-node runs), 1 node
#   (b) summary: report_round10.txt, the whole-fuel and per-region U-238 (n,gamma) FOM of every
#       production-length configuration against both analog sets, with each family's own control table
#   bash overnight8_slurm.sh
set -e
: "${HPC_PROJECT:?}"; : "${HPC_ENV:?}"; : "${RMCDIR:?}"
here=$(cd "$(dirname "$0")" && pwd)
part=""; [ -n "$HPC_PARTITION" ] && part="--partition $HPC_PARTITION"
mkdir -p $here/logs $RMCDIR/hpc_out8
j=$(sbatch --parsable --nodes 1 --exclusive --mem 0 --wckey $HPC_PROJECT $part --time 03:00:00 --job-name rmc_an12 \
    --output $here/logs/an12_%j.out --wrap "source $HPC_ENV; AN_TAG=l12 bash $here/analog_supercells.sh 1 1 48 12 --mesh")
echo "analog at 12 per node: job $j"
j=$(sbatch --parsable --dependency afterany:$j --nodes 1 --ntasks 1 --cpus-per-task 4 --mem 64G \
    --wckey $HPC_PROJECT $part --time 03:00:00 --job-name rmc_r10sum --output $here/logs/r10sum_%j.out \
    --wrap "source $HPC_ENV; bash $here/round10_summary.sh")
echo "summary: job $j (runs after the analog job)"
