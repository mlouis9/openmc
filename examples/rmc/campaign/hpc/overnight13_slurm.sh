#!/bin/bash
# Round 15 (Slurm): geometric control lanes (C++ change: a second worktree, built here) and the dead zone. Results in
# $RMCDIR/hpc_out13. Theory: RMC_Amortization_Theory.md section 4.
#   (a) build: a detached worktree $RMCDIR/openmc-gcl at this commit, built on a compute node (-j24), then a
#       4-generation smoke run that must log gcl_I_gen; the round-15 runs depend on it (afterok), so a failed build
#       cancels them and nothing touches openmc-cf's library while round 14 runs from it
#   (b) d12P1GL (72 replicas) and d12P1r120GL (36): d12P1L at 250 / 120 rays with 20 proxy channels logged per
#       generation; gates/gcl_control.py applies the control offline (proxy means from the other replicas)
#   (c) d12P1t10L, d12P1t20L (36 each, from openmc-cf, no rebuild): dead zone of 10 / 20 optical depths (production
#       30); the cloud lab predicts x1.2 on the lane at an e^-10 start-up bias
#   bash overnight13_slurm.sh            (ONLY_GCL=1 resubmits the build and the GCL runs only)
set -e
: "${HPC_PROJECT:?}"; : "${HPC_ENV:?}"; : "${RMCDIR:?}"
here=$(cd "$(dirname "$0")" && pwd)
part=""; [ -n "$HPC_PARTITION" ] && part="--partition $HPC_PARTITION"
mkdir -p $here/logs $RMCDIR/hpc_out13
CF=$RMCDIR/openmc-cf; GW=$RMCDIR/openmc-gcl
sha=$(git -C $CF rev-parse HEAD)
if [ -d $GW ]; then git -C $GW checkout -q --detach $sha; else git -C $CF worktree add --detach $GW $sha; fi
echo "openmc-gcl at $(git -C $GW log --oneline -1)"
# compute nodes have no git: CMake then versions from .git_archival.txt, which must hold the commit (round 15 fix)
ver=$(git -C $CF describe --tags --abbrev=0 2>/dev/null || python -c "import importlib.metadata as m, re; print('v' + re.match(r'[0-9]+\.[0-9]+\.[0-9]+', m.version('openmc')).group(0))" 2>/dev/null || echo v0.15.0)
printf 'commit: %s\nnode: %s\ndescribe-name: %s\n' $sha $sha $ver > $GW/.git_archival.txt
gitexe=$(command -v git)
common="--nodes 1 --exclusive --mem 0 --wckey $HPC_PROJECT $part"
# compute nodes have no internet: configure here (FetchContent downloads pugixml etc.), compile on the node
( source $HPC_ENV; cd $GW && cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo -DOPENMC_USE_OPENMP=off -DOPENMC_USE_MPI=off \
    -DHDF5_ROOT=$CONDA_PREFIX -DCMAKE_PREFIX_PATH=$CONDA_PREFIX -DCMAKE_CXX_COMPILER=${CXX:-g++} -DCMAKE_C_COMPILER=${CC:-gcc} \
    -DGIT_EXECUTABLE=$gitexe > $here/logs/rmc_gclconfigure.out 2>&1 ) \
  || { echo "configure failed: see $here/logs/rmc_gclconfigure.out"; exit 1; }
echo "configured openmc-gcl/build (log: logs/rmc_gclconfigure.out)"
jb=$(sbatch --parsable $common --time 02:00:00 --job-name rmc_gclbuild --output $here/logs/rmc_gclbuild.out --wrap "
  set -e; source $HPC_ENV; export OMP_NUM_THREADS=1; cd $GW
  cmake --build build -j24
  test -f openmc/lib/libopenmc.so
  source examples/rmc/campaign/local_env.sh; cd examples/rmc
  rm -f \$ROOT/g30/tq/gclsmoke.json
  bash production/run_g30.sh gclsmoke --seed-base 999 --qoi-capture U238 --qoi-alloc 8 256 \
    --const-fixed \$ROOT/g30/const_fixed_u238.json --qoi-lanes \$ROOT/g30/r2 \$LN --qoi-lanes-primary --run-name gclsmoke \
    --lr-lhs 12 --field-p1 \$ROOT/g30/cc_p1/q1_sub.npz --lr-fcur \$ROOT/g30/cc_p1/control_J.npy --gcl \
    --inactive 3 --active 4 --balance-reset 2
  \$PYTHON -c \"
import json, numpy as np
d = json.load(open('\$ROOT/g30/tq/gclsmoke.json'))
def find(o):
    if isinstance(o, dict):
        if 'gcl_I_gen' in o: return o['gcl_I_gen']
        for v in o.values():
            r = find(v)
            if r is not None: return r
    if isinstance(o, list):
        for v in o:
            r = find(v)
            if r is not None: return r
g = np.array(find(d)); print('smoke: gcl_I_gen', g.shape, 'min', g.min(), 'max', g.max()); assert g.size and np.all(np.isfinite(g)) and g.max() > 0
\"")
echo "build + smoke: job $jb"
ids=""
for spec in "d12P1GL 101 112" "d12P1GL 113 124" "d12P1GL 125 136" "d12P1GL 137 148" "d12P1GL 149 160" "d12P1GL 161 172" \
            "d12P1r120GL 101 112" "d12P1r120GL 113 124" "d12P1r120GL 125 136"; do
  set -- $spec
  j=$(sbatch --parsable --dependency afterok:$jb $common --time 16:00:00 --job-name rmc_$1_$2 --output $here/logs/rmc_$1_$2.out \
      --wrap "source $HPC_ENV; export OMP_NUM_THREADS=1; bash $GW/examples/rmc/campaign/run_campaign.sh $1 $2 $3 12")
  echo "$1 $2-$3: job $j"; ids="$ids:$j"
done
if [ "$ONLY_GCL" = 1 ]; then echo "ONLY_GCL=1: dead-zone runs not resubmitted (restart-safe anyway)"; fi
[ "$ONLY_GCL" = 1 ] || for spec in "d12P1t10L 101 112" "d12P1t10L 113 124" "d12P1t10L 125 136" "d12P1t20L 101 112" "d12P1t20L 113 124" "d12P1t20L 125 136"; do
  set -- $spec
  j=$(sbatch --parsable $common --time 16:00:00 --job-name rmc_$1_$2 --output $here/logs/rmc_$1_$2.out \
      --wrap "source $HPC_ENV; export OMP_NUM_THREADS=1; bash $CF/examples/rmc/campaign/run_campaign.sh $1 $2 $3 12")
  echo "$1 $2-$3: job $j"; ids="$ids:$j"
done
j=$(sbatch --parsable --dependency afterany$ids --nodes 1 --ntasks 1 --cpus-per-task 4 --mem 128G \
    --wckey $HPC_PROJECT $part --time 04:00:00 --job-name rmc_r15sum --output $here/logs/r15sum_%j.out \
    --wrap "source $HPC_ENV; bash $GW/examples/rmc/campaign/hpc/round15_summary.sh")
echo "summary: job $j (runs after the others)"
