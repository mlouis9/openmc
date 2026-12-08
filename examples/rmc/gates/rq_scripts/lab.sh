# usage: bash rq/lab.sh NAME "lab opts" [extra stage8 args]
n=$1; lo=$2; shift 2
source /home/claude/env.sh
export MALLOC_ARENA_MAX=1 MALLOC_MMAP_THRESHOLD_=131072 MALLOC_TRIM_THRESHOLD_=131072 OMP_NUM_THREADS=1
export LABPY="gates/rqmc_lab.py /home/claude/vwork/rq/$n.npz $lo --"
cd /home/claude/vwork/water
bash qlab70000.sh $n --inactive 16 --balance-reset 15 --active 40 --state-importance /home/claude/vwork/water/shi_wc.npz --lr-fcur /home/claude/vwork/water/cc_p1/control_J.npy --field-p1 /home/claude/vwork/water/cc_p2/q1_sub.npz --field-p1-scale 1.0 "$@"
