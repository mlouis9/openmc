#!/bin/bash
# Round 13 (Slurm): Volume III test L1, the regional ceiling with a frozen lane flux file. Results in $RMCDIR/hpc_out11.
#   Round 12 showed the long rays cannot be cut (model B), and the regional lane term is a run-level shared error
#   (V2). L1 measures what the regions gain when that error is removed from the replica variance:
#   (a) 12 independent parts of 500 lane-only blocks x 250 rays on the current-carrying field (one node, 12 at once),
#       merged into two independent files A (parts 0-5) and B (6-11), each about 6 runs' worth of lane rays
#   (b) d12P1L with file A / B at 250 rays (d12P1FAL, d12P1FBL) and at 90 rays (d12P1r90FAL, d12P1r90FBL),
#       18 replicas each; every run also logs its own accumulated lane flux (paired comparison)
#   (c) summary: report_round13.txt
#   bash overnight11_slurm.sh
set -e
: "${HPC_PROJECT:?}"; : "${HPC_ENV:?}"; : "${RMCDIR:?}"
here=$(cd "$(dirname "$0")" && pwd)
part=""; [ -n "$HPC_PARTITION" ] && part="--partition $HPC_PARTITION"
mkdir -p $here/logs $RMCDIR/hpc_out11
CC=$RMCDIR/rmc_local_campaign/vwork/g30/cc_p1
[ -f $CC/q1_sub.npz ] || { echo "no cc_p1: run round 7's field build first"; exit 1; }
[ -f $CC/ql_A.npz ] && [ -f $CC/ql_B.npz ] && echo "files A and B exist: skipping the build"
common="--nodes 1 --exclusive --mem 0 --wckey $HPC_PROJECT $part"
dep=""
if [ ! -f $CC/ql_A.npz ] || [ ! -f $CC/ql_B.npz ]; then
  jb=$(sbatch --parsable $common --time 12:00:00 --job-name rmc_qlbuild --output $here/logs/rmc_qlbuild.out \
      --wrap "source $HPC_ENV; export OMP_NUM_THREADS=1; seq 0 11 | xargs -P 12 -I{} bash $here/ql_frozen_build.sh {}")
  jm=$(sbatch --parsable --dependency afterok:$jb --nodes 1 --ntasks 1 --cpus-per-task 2 --mem 16G --wckey $HPC_PROJECT $part \
      --time 00:30:00 --job-name rmc_qlmerge --output $here/logs/rmc_qlmerge.out \
      --wrap "source $HPC_ENV; source $here/../local_env.sh; cd \$WT/examples/rmc; P=$CC/ql_parts; \
              \$PYTHON gates/ql_merge.py $CC/ql_A.npz \$P/part_{0..5}.npz && \$PYTHON gates/ql_merge.py $CC/ql_B.npz \$P/part_{6..11}.npz")
  echo "build: job $jb, merge: job $jm"; dep="--dependency afterok:$jm"
fi
ids=""
for c in d12P1FAL d12P1FBL d12P1r90FAL d12P1r90FBL; do
  for r in "101 112" "113 118"; do
    set -- $r
    j=$(sbatch --parsable $dep $common --time 16:00:00 --job-name rmc_${c}_$1 --output $here/logs/rmc_${c}_$1.out \
        --wrap "source $HPC_ENV; export OMP_NUM_THREADS=1; test -f $CC/ql_A.npz && test -f $CC/ql_B.npz && bash $here/../run_campaign.sh $c $1 $2 12")
    echo "$c $1-$2: job $j"; ids="$ids:$j"
  done
done
j=$(sbatch --parsable --dependency afterany$ids --nodes 1 --ntasks 1 --cpus-per-task 4 --mem 64G \
    --wckey $HPC_PROJECT $part --time 03:00:00 --job-name rmc_r13sum --output $here/logs/r13sum_%j.out \
    --wrap "source $HPC_ENV; bash $here/round13_summary.sh")
echo "summary: job $j (runs after the others)"
