source /home/claude/vwork/r7/common.sh
run fwd_sys --flight-systematic
run bwc_i --backward-s 1000 64 128 2 500 --hybrid-skip 0 1 1e4
run bw_i --backward-s 1000 64 128 2 500
run bwc_sys --backward-s 1000 64 128 2 500 --hybrid-skip 0 1 1e4 --flight-systematic
