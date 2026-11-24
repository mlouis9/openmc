source /home/claude/vwork/r7/common.sh
run fwd_i
run hyb_i --hybrid 8 1 1000 64 --hybrid-skip 0 1 1e4
run fwd_80k ${X:+} --N-delta 80000 --N-B 80000
