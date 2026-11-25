source /home/claude/vwork/r8/common.sh
R=/home/claude/vwork/scan
for cfg in "500 40000" "125 10000" "32 2500"; do
  set -- $cfg; LRR=$1; NB=$2
  XX=$(echo "$X" | sed "s/--lr-rays 500/--lr-rays $LRR/; s/--N-delta 40000/--N-delta $NB/; s/--N-B 40000/--N-B $NB/")
  mkdir -p $R/nb$NB
  python stage8.py $XX $EXACT --replicas 1 --seed-base 61000 $C --fdiag $R/nb$NB --out $R/nb$NB.json > $R/nb$NB.log 2>&1
done
