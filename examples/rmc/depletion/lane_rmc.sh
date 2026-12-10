# build + twin seeds per lattice, restart-safe: bash lane_rmc.sh "LAT:ACTIVE" ...
cd /home/claude/vwork/dep
[ -f g126/rmc/t_84000.json ] || bash dt_test.sh
for la in "$@"; do
  lat=${la%%:*}; act=${la##*:}
  if ! { [ -f $lat/lat/cc/cc.json ] && { [ -f $lat/lat/cc_p1/cc.json ] || [ $lat = g126 ] || [ $lat = fast ] || [ $lat = gd ]; } && [ -f $lat/lat/tw/twin_tables.pkl ]; }; then
    # a build needs room on the disk (the Gd pin's 28 x 28 mesh about 2.5 GB)
    free=$(df --output=avail -k / | tail -1)
    if [ $free -lt 3000000 ]; then echo "skip $lat build: $free kB free" >> lane_rmc.out; continue; fi
    bash build_node.sh $lat > build_$lat.out 2>&1
  fi
  for s in 81000 82000 83000; do bash twin_dep.sh $lat $s $act; done
  if [ $lat = water ] || [ $lat = fast ]; then
    [ $lat = water ] && for s in 87000 88000; do
      RMC_MG_PRIOR=/home/claude/vwork/dep/$lat/lat/mgprior_$s.npz RMC_MG_PRIOR_SEED=$s bash twin_dep.sh $lat $s $act --mg-prior-rays 100000
    done
    for s in 89000 90000; do
      p=$(( s - 2000 ))
      RMC_RESP_PROP_NORM=$([ $s = 90000 ] && [ $lat = fast ] && echo 1 || echo 0) RMC_RESP_PROP=1 RMC_MG_PRIOR=/home/claude/vwork/dep/$lat/lat/mgprior_$p.npz RMC_MG_PRIOR_SEED=$p bash twin_dep.sh $lat $s $act --mg-prior-rays 100000
    done
  fi
done
echo "lane rmc done $*" >> lane_rmc.done
