# Paths of the calibration campaign, derived from where this file sits, so the same scripts work on
# the host, in a devcontainer or in a docker container that mounts the rmc folder anywhere
# (e.g. /workspaces/rmc). Layout assumed:
#   <RMCDIR>/openmc-cf/examples/rmc/campaign/local_env.sh   (this file, worktree of rmc-continuous-forward)
#   <RMCDIR>/rmc_local_campaign/{vwork,xs_noinel}            (the transferred inputs)
#   <RMCDIR>/output/research/rmc_predictive                  (predictive-theory package)
# Any of WT, RMCDIR, THEORY, CAMPAIGN can be exported beforehand to override.
_here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# an override is used only if it exists (a stale export from another environment is ignored)
_pick() { if [ -n "$1" ] && [ -e "$1" ]; then echo "$1"; else echo "$2"; fi; }
export WT=$(_pick "$WT" "$(cd "$_here/../../.." && pwd)")
export RMCDIR=$(_pick "$RMCDIR" "$(dirname "$WT")")
export CAMPAIGN=$(_pick "$CAMPAIGN" "$RMCDIR/rmc_local_campaign")
export THEORY=$(_pick "$THEORY" "$RMCDIR/output/research/rmc_predictive")
export ROOT=${RMC_ROOT:-$CAMPAIGN/vwork}   # RMC_ROOT: another work area (a rebuilt field, a depletion node)
export XS=${RMC_XS:-$CAMPAIGN/xs_noinel/cross_sections.xml}   # RMC_XS: another library (round 23 physics ladder)
export REPO=$WT
export INSTALL=$WT/build                     # only PATH/LD_LIBRARY_PATH use it
export PYTHONPATH=$WT:$WT/examples/rmc       # the worktree's openmc package first
export LN=$ROOT/g30/vr2/u_resolve_lanes.npz
export PYTHON=$(_pick "$(command -v "${PYTHON:-python}" 2>/dev/null)" "$(command -v python3 || command -v python)")
