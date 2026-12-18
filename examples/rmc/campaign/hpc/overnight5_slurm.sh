#!/bin/bash
# Round 7 (Slurm). Results in $RMCDIR/hpc_out5.
#   (a) build the current-carrying field of g30 ($ROOT/g30/cc_p1: resolve_cc.py --p1 --p2), 1 node
#   (b) book test T1 at snapshot level, after (a): the same states evaluated with the production field,
#       with its first moment (--field-p1) and with first and second moments (--field-p2), 1 node
#   (c) the lattice control's mean with 512 and 2048 directions (production: 128), at 16 and 64 lines,
#       on round 6's states (round 6's lines_16 and lines_64 are the 128-direction reference), 1 node
#   (d) production length (36 replicas x 480 generations, 12 per node): d12 with 512 and 2048 control
#       directions, and d12 with the current-carrying field (after (a))
#   (e) summary: report_round7.txt
#   bash overnight5_slurm.sh
set -e
# ONLY_P1=1: submit only the field build and the parts that depend on it (after a failed build)
: "${HPC_PROJECT:?}"; : "${HPC_ENV:?}"; : "${RMCDIR:?}"
here=$(cd "$(dirname "$0")" && pwd)
part=""; [ -n "$HPC_PARTITION" ] && part="--partition $HPC_PARTITION"
mkdir -p $here/logs $RMCDIR/hpc_out5
common="--nodes 1 --exclusive --mem 0 --wckey $HPC_PROJECT $part"
G30=$RMCDIR/rmc_local_campaign/vwork/g30
ids=""
cc=$(sbatch --parsable $common --time 03:00:00 --job-name rmc_ccp1 --output $here/logs/ccp1_%j.out \
     --wrap "source $HPC_ENV; source $here/../local_env.sh; export OMP_NUM_THREADS=8 RMC_PITCH=3.0 RMC_MESH_N=28 RMC_DT_NSUB=1 OPENMC_CROSS_SECTIONS=\$XS HDF5_USE_FILE_LOCKING=FALSE PATH=\$WT/build/bin:\$PATH; cd \$WT/examples/rmc; [ -f \$ROOT/g30/cc_p1/q1_sub.npz ] || \$PYTHON resolve_cc.py --work \$ROOT/e2e/g30 --resolve \$ROOT/g30/r2 --out \$ROOT/g30/cc_p1 --data-term 1_2_8 --p1 --p2 > \$ROOT/g30/E_ccp1.log 2>&1; tail -2 \$ROOT/g30/E_ccp1.log; ls -la \$ROOT/g30/cc_p1; test -f \$ROOT/g30/cc_p1/q1_sub.npz")
echo "cc_p1 build: job $cc"; ids="$ids:$cc"
snap="source $HPC_ENV; export OMP_NUM_THREADS=1; cd $here; export POD_OUTROOT=hpc_out5 POD_FIXSTATES=1"
j=$(sbatch --parsable $common --dependency afterok:$cc --time 08:00:00 --job-name rmc_t1 --output $here/logs/t1_%j.out \
    --wrap "$snap; bash pod_snapshots.sh 12 100 64 t1_base & POD_EXTRA='--field-p1 $G30/cc_p1/q1_sub.npz' bash pod_snapshots.sh 12 100 64 t1_p1 & POD_EXTRA='--field-p1 $G30/cc_p1/q1_sub.npz --field-p2' bash pod_snapshots.sh 12 100 64 t1_p1p2 & wait")
echo "T1 snapshots: job $j"; ids="$ids:$j"
[ -n "$ONLY_P1" ] || j=$(sbatch --parsable $common --time 10:00:00 --job-name rmc_mg --output $here/logs/mg_%j.out \
    --wrap "$snap; for g in 512 2048; do for M in 16 64; do POD_EXTRA=\"--lattice-cv \$g\" bash pod_snapshots.sh 12 100 \$M mg\${g}_M\$M & done; done; wait")
[ -n "$ONLY_P1" ] || { echo "lattice-control directions: job $j"; ids="$ids:$j"; }
sub() {  # config first last per_node [dependency]
  for ((a = $2; a <= $3; a += $4)); do
    b=$((a + $4 - 1)); [ $b -gt $3 ] && b=$3
    j=$(sbatch --parsable $common $5 --time 14:00:00 --job-name rmc_$1_$a --output $here/logs/rmc_$1_$a.out \
        --wrap "source $HPC_ENV; export OMP_NUM_THREADS=1; bash $here/../run_campaign.sh $1 $a $b $4")
    echo "$1 $a-$b: job $j"; ids="$ids:$j"
  done
}
[ -n "$ONLY_P1" ] || { sub d12mg512L 101 136 12; sub d12mg2048L 101 136 12; }
sub d12P1L 101 136 12 "--dependency afterok:$cc"
j=$(sbatch --parsable --dependency afterany$ids --nodes 1 --ntasks 1 --cpus-per-task 4 --mem 64G \
    --wckey $HPC_PROJECT $part --time 03:00:00 --job-name rmc_r7sum --output $here/logs/r7sum_%j.out \
    --wrap "source $HPC_ENV; bash $here/round7_summary.sh")
echo "summary: job $j (runs after the others)"
