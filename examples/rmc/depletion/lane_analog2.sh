# more analog replicas (also keeps the second core loaded as in the main campaign)
source /home/claude/ommc/examples/rmc/production/env.sh
cd /home/claude/vwork/dep
for spec in water:16:32 fast:8:16 g126:8:16 gd:8:16; do
  lat=${spec%%:*}; r=${spec#*:}; i0=${r%%:*}; i1=${r##*:}
  case $lat in water|g126) B="50 20";; *) B="40 10";; esac
  for i in $(seq $i0 $((i1-1))); do
    for st in node step; do
      s=$(python -c "import hashlib;print(int(hashlib.sha256(b'$lat-$st-$i').hexdigest()[:8],16)%2147483647+1)")
      o=$lat/ana/${st}_$i.json
      [ -f $o ] && continue
      python ana_dep.py $lat $lat/$st.json $s $o 100000 $B >> $lat/ana/log.txt 2>&1
    done
  done
done
