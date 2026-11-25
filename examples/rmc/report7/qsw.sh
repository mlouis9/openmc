source /home/claude/vwork/r8/common.sh
MGS="--mg-field --mg-match --mg-lifts /home/claude/vwork/lab/relift/lifts_sweep10.h5 --mg-split /home/claude/vwork/lab/relift/splits.npz sweep10"
Q="--tally-points 20000 --const-balance --qoi-active"
run mgsw_combo $MGS $Q --hybrid 4 1 1000 64 --hybrid-skip 0 1 1e4 --hybrid-table 32 32 64 --lr-refresh 5 --mg-stride 4
run mgsw_fwd $MGS $Q --lr-refresh 5 --mg-stride 4
