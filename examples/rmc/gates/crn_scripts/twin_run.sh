# usage: bash crn/twin_run.sh NAME SEED ACTIVE CONST_R CONST_T NSAMP [extra]
n=$1; s=$2; act=$3; cr=$4; ct=$5; ns=$6; shift 6
source /home/claude/env.sh
export MALLOC_ARENA_MAX=1 MALLOC_MMAP_THRESHOLD_=131072 MALLOC_TRIM_THRESHOLD_=131072
export RMC_BAND_PARTITION=/home/claude/vwork/crn/bp_node.npz RMC_KEYED=1 RMC_TWIN=U235:1.02 RMC_TWIN_CONST=$ct
export EXACT_OVR="--variant band_lr --exact-scatter --exact-general --x2-per-decade 10 --x2 6 3 32 --x2-label --x2-order fsr --lr-control-amp b"
cd /home/claude/vwork/water
bash qbest70000.sh $n --inactive 16 --balance-reset 15 --active $act --state-importance /home/claude/vwork/water/shi_wc.npz --lr-fcur /home/claude/vwork/water/cc_p1/control_J.npy --const-fixed $cr --const-fixed-samples $ns --seed-base $s "$@"
