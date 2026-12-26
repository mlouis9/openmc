#!/bin/bash
# Round 20 (Slurm): CC1, the production ceiling of the collision-consistent shell field
# (gates/cc_shell_gate.py, RMC_Collision_Consistent_Field_Report.pdf, Section 8), on one node:
# 12 production g30 runs stopped after their first add-back call, 100 states each, then
# gates/cc_shell_analyze.py into $RMCDIR/hpc_out_cc1/cc/report_cc1.txt. A few minutes per run.
#   bash overnight18_slurm.sh
# Prediction (stated before the run): sum f|r_cc,shell| / sum f|r_prod| = 0.2-0.45 overall.
set -e
: "${HPC_PROJECT:?}"; : "${HPC_ENV:?}"; : "${RMCDIR:?}"
here=$(cd "$(dirname "$0")" && pwd)
part=""; [ -n "$HPC_PARTITION" ] && part="--partition $HPC_PARTITION"
CF=$RMCDIR/openmc-cf; GW=$RMCDIR/openmc-gcl
sha=$(git -C $CF rev-parse HEAD)
[ -f $GW/openmc/lib/libopenmc.so ] || { echo "no openmc-gcl build: run overnight14_slurm.sh first"; exit 1; }
git -C $GW checkout -q -f --detach $sha; echo "openmc-gcl at $(git -C $GW log --oneline -1)"
mkdir -p $here/logs
CLEAN="unset WT RMCDIR CAMPAIGN THEORY ROOT RMC_ROOT RMC_FUEL_COMP RMC_RESPONSES"
j=$(sbatch --parsable --nodes 1 --exclusive --mem 0 --wckey $HPC_PROJECT $part --time 06:00:00 \
    --job-name rmc_cc1 --output $here/logs/rmc_cc1.out \
    --wrap "source $HPC_ENV; $CLEAN; export OMP_NUM_THREADS=1; bash $GW/examples/rmc/campaign/hpc/cc_shell.sh 12 100 cc")
echo "CC1: job $j (report in $RMCDIR/hpc_out_cc1/cc/report_cc1.txt)"
