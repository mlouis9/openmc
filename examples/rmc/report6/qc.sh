source /home/claude/vwork/r7/common.sh
while pgrep -f "r7/fwd_80k.json" > /dev/null; do sleep 30; done
run fwd_split --split-f 4
run fwd_combo --split-f 4 --site-res 0.05 --lane-adapt 0.9
run bwc_i --backward-s 1000 64 128 2 500 --hybrid-skip 0 1 1e4
