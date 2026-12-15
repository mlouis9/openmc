# Paths of the calibration campaign, derived from where this file sits, so the same scripts work on
# the host, in a devcontainer or in a docker container that mounts the rmc folder anywhere
# (e.g. /workspaces/rmc). Layout assumed:
#   <RMCDIR>/openmc-cf/examples/rmc/campaign/local_env.sh   (this file, worktree of rmc-continuous-forward)
#   <RMCDIR>/rmc_local_campaign/{vwork,xs_noinel}            (the transferred inputs)
#   <RMCDIR>/output/research/rmc_predictive                  (predictive-theory package)
# Any of WT, RMCDIR, THEORY, CAMPAIGN can be exported beforehand to override.
_here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export WT=${WT:-$(cd "$_here/../../.." && pwd)}
export RMCDIR=${RMCDIR:-$(dirname "$WT")}
export CAMPAIGN=${CAMPAIGN:-$RMCDIR/rmc_local_campaign}
export THEORY=${THEORY:-$RMCDIR/output/research/rmc_predictive}
export ROOT=$CAMPAIGN/vwork
export XS=$CAMPAIGN/xs_noinel/cross_sections.xml
export REPO=$WT
export INSTALL=$WT/build                     # only PATH/LD_LIBRARY_PATH use it
export PYTHONPATH=$WT:$WT/examples/rmc       # the worktree's openmc package first
export LN=$ROOT/g30/vr2/u_resolve_lanes.npz
export PYTHON=${PYTHON:-$(command -v python || command -v python3)}
