source /home/claude/vwork/r8/common.sh
X=${X/--inactive 40/--inactive 6}; X=${X/--active 60/--active 6}; X=${X/--balance-reset 39/--balance-reset 5}
R=/home/claude/vwork/r8/tq
IMP=/home/claude/vwork/e2e/noinel/pincell_exact_volumes/mg_adjoint/importance.npz
Q="--tally-points 20000 --const-balance --qoi-active"
run fwd
run hyb8 --hybrid 8 1 1000 64 --hybrid-skip 0 1 1e4
run hyb_tab4 --hybrid 4 1 1000 64 --hybrid-skip 0 1 1e4 --hybrid-table 32 32 64
run bwc --backward-s 1000 64 128 2 500 --hybrid-skip 0 1 1e4
run bwc_z4k --backward-s 4000 16 128 2 500 --hybrid-skip 0 1 1e4
run imp --importance $IMP --imp-expect
run mg_fwd_cb $MG $Q
run mg_bwc_cb $MG $Q --backward-s 1000 64 128 2 500 --hybrid-skip 0 1 1e4
run mg_hyb_tab $MG $Q --hybrid 4 1 1000 64 --hybrid-skip 0 1 1e4 --hybrid-table 32 32 64
run mg_combo $MG $Q --hybrid 4 1 1000 64 --hybrid-skip 0 1 1e4 --hybrid-table 32 32 64 --lr-refresh 5 --mg-stride 4
