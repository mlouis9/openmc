source /home/claude/ommc/examples/rmc/production/env.sh
cd /home/claude/vwork/dep
for lat in water fast gd g126; do
  case $lat in water|g126) B="50 20";; *) B="40 10";; esac
  s=$(python -c "import hashlib;print(int(hashlib.sha256(b'$lat-node-0').hexdigest()[:8],16)%2147483647+1)")
  [ -f $lat/ana/notally_0.json ] || python ana_dep.py $lat $lat/node.json $s $lat/ana/notally_0.json 100000 $B --no-tally >> $lat/ana/log.txt 2>&1
done
