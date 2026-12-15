# Local paths for the calibration campaign. Edit the first three lines if your layout differs,
# then `source local_env.sh` in every shell (the other campaign scripts source it themselves).
export RMCDIR=${RMCDIR:-$HOME/projects/openmc/rmc}            # the folder that holds rmc_local_campaign/
export WT=${WT:-$RMCDIR/openmc-cf}                              # worktree of branch rmc-continuous-forward
export THEORY=${THEORY:-$RMCDIR/output/research/rmc_predictive} # predictive-theory package (calibrate_logs.py etc.)
export ROOT=$RMCDIR/rmc_local_campaign/vwork
export XS=$RMCDIR/rmc_local_campaign/xs_noinel/cross_sections.xml
export REPO=$WT
export INSTALL=$WT/build                                        # only PATH/LD_LIBRARY_PATH use it
export PYTHONPATH=$WT:$WT/examples/rmc                          # the worktree's openmc package first
export LN=$ROOT/g30/vr2/u_resolve_lanes.npz
