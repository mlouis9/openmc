# data-term resolution test on graphite: data term with 4 Gauss points and 32 chi nodes, step data term, one twin seed
source /home/claude/ommc/examples/rmc/production/env.sh
export RMC_FUEL_COMP=/home/claude/vwork/dep/g126/node.json RMC_DT_NSUB=1
W=/home/claude/vwork/e2e/g126_node; L=/home/claude/vwork/dep/g126/lat
cd $REPO/examples/rmc
T=$L/dt_test_times.txt
BW=$W/pincell_exact_volumes/band_field_128x16
if [ ! -f $BW/data_term_1_4_32.pkl ]; then
  t0=$(date +%s); python data_term.py $W 128 16 1 4 32 > $L/dt_1_4_32.log 2>&1; echo "node_dt $(( $(date +%s) - t0 ))" >> $T
fi
if [ ! -f $L/tw/twin_data_term_1_4_32.pkl ]; then
  t0=$(date +%s); RMC_BAND_PARTITION=$L/bp.npz python twin_tables.py $W /home/claude/vwork/dep/g126/step.json $L/tw2 128 16 1_4_32 > $L/T2_twin.log 2>&1 && cp $L/tw2/twin_data_term_1_4_32.pkl $L/tw/ && echo "twin_dt $(( $(date +%s) - t0 ))" >> $T
  rm -f $L/tw2/twin_tables.pkl
fi
cd /home/claude/vwork/dep
RMC_DATA_TERM_TAG=1_4_32 bash twin_dep.sh g126 84000 40 --lr-data-term 1_4_32
