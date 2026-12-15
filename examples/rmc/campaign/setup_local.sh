#!/bin/bash
# One-time setup: check the transferred inputs and rewrite the cloud workspace's absolute paths to this
# environment's. Re-run it if you move between host and container: it rewrites whatever prefix the
# files currently carry (recorded in .paths_prefix) to the current one.
set -e
source "$(cd "$(dirname "$0")" && pwd)/local_env.sh"
cd "$CAMPAIGN"
if [ -f MD5SUMS.txt ] && [ ! -f .paths_prefix ]; then
  md5sum --quiet -c MD5SUMS.txt || { echo "checksum mismatch"; exit 1; }; echo "checksums OK"
fi
old_root=/home/claude/vwork; old_xs=/home/claude/xs_noinel
if [ -f .paths_prefix ]; then read old_root old_xs < .paths_prefix; fi
if [ "$old_root" != "$ROOT" ] || [ "$old_xs" != "$CAMPAIGN/xs_noinel" ]; then
  for f in $(grep -rlI --include='*.xml' --include='*.json' -e "$old_root" -e "$old_xs" -e /home/claude/xs . || true); do
    sed -i "s#$old_root#$ROOT#g; s#$old_xs#$CAMPAIGN/xs_noinel#g; s#/home/claude/xs/neutron#$CAMPAIGN/xs_noinel/neutron#g" "$f"
    echo "rewrote $f"
  done
  echo "$ROOT $CAMPAIGN/xs_noinel" > .paths_prefix
fi
if grep -rlI --include='*.xml' --include='*.json' /home/claude . ; then echo "cloud paths left above"; exit 1; fi
mkdir -p $ROOT/g30/tq $ROOT/g30/oplog
$PYTHON -c "import openmc, openmc.lib; print('openmc package:', openmc.__file__); print('libopenmc:', openmc.lib._dll._name)"
echo "setup done (paths now under $CAMPAIGN)"
