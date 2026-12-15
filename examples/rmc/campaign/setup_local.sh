#!/bin/bash
# One-time setup: rewrite the cloud workspace's absolute paths in the transferred inputs and check them.
set -e
source $(dirname $(readlink -f $0))/local_env.sh
cd $RMCDIR/rmc_local_campaign
if [ -f MD5SUMS.txt ] && [ ! -f .paths_rewritten ]; then md5sum --quiet -c MD5SUMS.txt || { echo "checksum mismatch"; exit 1; }; echo "checksums OK"; fi
for f in $(grep -rl --include='*.xml' --include='*.json' -e /home/claude . ); do
  sed -i "s#/home/claude/vwork#$ROOT#g; s#/home/claude/xs_noinel#$RMCDIR/rmc_local_campaign/xs_noinel#g; s#/home/claude/xs/neutron#$RMCDIR/rmc_local_campaign/xs_noinel/neutron#g" "$f"
  echo "rewrote $f"
done
if grep -rl --include='*.xml' --include='*.json' /home/claude . ; then echo "paths left above"; exit 1; fi
touch .paths_rewritten
mkdir -p $ROOT/g30/tq $ROOT/g30/oplog
python -c "import openmc, openmc.lib; print('openmc package:', openmc.__file__); print('libopenmc:', openmc.lib._dll._name)"
echo "setup done"
