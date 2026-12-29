#!/bin/bash
# Round 23: resubmit S4 (water under the evaluable laws) after the field build's fix, then the summary.
# The build is restart-safe, so it resumes at the add-back shadow. Uses the openmc-scope worktree (no rebuild needed).
#   bash round23_resubmit_ws.sh
set -e
: "${HPC_PROJECT:?}"; : "${HPC_ENV:?}"; : "${RMCDIR:?}"
part=""; [ -n "$HPC_PARTITION" ] && part="--partition $HPC_PARTITION"
LOGS=$RMCDIR/openmc-cf/examples/rmc/campaign/hpc/logs; mkdir -p $LOGS
GW=$RMCDIR/openmc-scope; H=$GW/examples/rmc/campaign/hpc; O=$RMCDIR/hpc_out23
git -C $GW checkout -q --detach $(git -C $RMCDIR/openmc-cf rev-parse HEAD)
echo "openmc-scope at $(git -C $GW log --oneline -1)"
CLEAN="unset WT CAMPAIGN THEORY ROOT RMC_ROOT RMC_FUEL_COMP RMC_RESPONSES RMC_RESP_MIX RMC_XS RMC_PHYSICS RMC_LAT RMC_MODERATOR RMC_PITCH RMC_MESH_N"
R=$RMCDIR/scope_ws/vwork; WXS=$O/xs_water_simple.xml
ENVP="export RMC_ROOT=$R RMC_LAT=water RMC_PHYSICS=simple RMC_XS=$WXS OMP_NUM_THREADS=1"
common="--nodes 1 --exclusive --mem 0 --wckey $HPC_PROJECT $part"
jf=$(sbatch --parsable $common --time 08:00:00 --job-name rmc_r23fb_ws --output $LOGS/rmc_r23fb_ws2.out \
    --wrap "source $HPC_ENV; $CLEAN; $ENVP; bash $H/field_build.sh $R")
js=$(sbatch --parsable --dependency afterok:$jf $common --time 16:00:00 --job-name rmc_r23s4_ws --output $LOGS/rmc_r23s4_ws.out \
    --wrap "source $HPC_ENV; $CLEAN; $ENVP; bash $H/scope_runs.sh base 1 24 12")
jm=$(sbatch --parsable --dependency afterany:$js --nodes 1 --ntasks 1 --cpus-per-task 4 --mem 64G --wckey $HPC_PROJECT $part \
    --time 03:00:00 --job-name rmc_r23sum --output $LOGS/r23sum_%j.out --wrap "source $HPC_ENV; $CLEAN; bash $H/round23_summary.sh")
echo "water field build $jf, water runs $js, summary $jm"
