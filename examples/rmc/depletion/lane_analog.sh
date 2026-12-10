# analog replicas, node and step interleaved, restart-safe: bash lane_analog.sh LAT [LAT...]
source /home/claude/ommc/examples/rmc/production/env.sh
cd /home/claude/vwork/dep
for lat in "$@"; do
  mkdir -p $lat/ana
  case $lat in water) NR=16; B="50 20";; g126) NR=8; B="50 20";; *) NR=8; B="40 10";; esac
  for i in $(seq 0 $((NR-1))); do
    for st in node step; do
      s=$(python -c "import hashlib;print(int(hashlib.sha256(b'$lat-$st-$i').hexdigest()[:8],16)%2147483647+1)")
      o=$lat/ana/${st}_$i.json
      [ -f $o ] && continue
      python ana_dep.py $lat $lat/$st.json $s $o 100000 $B >> $lat/ana/log.txt 2>&1
    done
  done
done
echo "lane analog done $*" >> lane_analog.done
