source /home/claude/vwork/r7/common.sh
while pgrep -f "r7/bw_i.json|r7/bwc_sys.json|qb.sh" > /dev/null; do sleep 30; done
run fwd_long --inactive 40 --active 260 --tally-points 20000
EXACT=${EXACT/--exact-general /}
run fwd_nox2
