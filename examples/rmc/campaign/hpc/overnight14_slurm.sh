#!/bin/bash
# Round 16 (Slurm): the geometry file of the geometric control lanes, and combined candidates. Results in
# $RMCDIR/hpc_out14. Theory: RMC_Amortization_Theory.md section 4; round 15 in the synthesis.
#   (a) openmc-gcl worktree moved to this commit (proxy-only sweep mode in forward.cpp), configured here (no internet
#       on compute nodes), compiled on a node, then two smoke runs: 7 generations with --gcl, and a 2-block
#       geometry file. Everything else depends on it (afterok).
#   (b) geometry file: 12 independent parts x 2000 blocks x 250 proxy-only rays on one node (6e6 rays, about 47 runs'
#       worth), merged into $ROOT/g30/cc_p1/gcl_geom.npz. It serves every field and composition on this mesh.
#   (c) candidates with --gcl, 36 replicas each: c16a R120 K16 s8 Z24k; c16b = c16a + line allocation;
#       c16c R60 K12 s24 Z12k (round 14's model optimum); c16d R120 K4 s8 Z24k
#   (d) summary: the control with the file's means (gates/gcl_control.py --kbar) on round 15's d12P1GL / r120GL and on
#       the candidates, the file's own error term, FOM against analog
#   bash overnight14_slurm.sh
set -e
: "${HPC_PROJECT:?}"; : "${HPC_ENV:?}"; : "${RMCDIR:?}"
here=$(cd "$(dirname "$0")" && pwd)
part=""; [ -n "$HPC_PARTITION" ] && part="--partition $HPC_PARTITION"
mkdir -p $here/logs $RMCDIR/hpc_out14
CF=$RMCDIR/openmc-cf; GW=$RMCDIR/openmc-gcl
sha=$(git -C $CF rev-parse HEAD)
if [ -d $GW ]; then git -C $GW checkout -q -f --detach $sha; else git -C $CF worktree add --detach $GW $sha; fi
echo "openmc-gcl at $(git -C $GW log --oneline -1)"
ver=$(git -C $CF describe --tags --abbrev=0 2>/dev/null || python -c "import importlib.metadata as m, re; print('v' + re.match(r'[0-9]+\.[0-9]+\.[0-9]+', m.version('openmc')).group(0))" 2>/dev/null || echo v0.15.0)
printf 'commit: %s\nnode: %s\ndescribe-name: %s\n' $sha $sha $ver > $GW/.git_archival.txt
gitexe=$(command -v git)
( source $HPC_ENV; cd $GW && cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo -DOPENMC_USE_OPENMP=off -DOPENMC_USE_MPI=off \
    -DHDF5_ROOT=$CONDA_PREFIX -DCMAKE_PREFIX_PATH=$CONDA_PREFIX -DCMAKE_CXX_COMPILER=${CXX:-g++} -DCMAKE_C_COMPILER=${CC:-gcc} \
    -DGIT_EXECUTABLE=$gitexe > $here/logs/rmc_r16configure.out 2>&1 ) \
  || { echo "configure failed: see $here/logs/rmc_r16configure.out"; exit 1; }
echo "configured openmc-gcl/build"
common="--nodes 1 --exclusive --mem 0 --wckey $HPC_PROJECT $part"
GARGS='--qoi-capture U238 --qoi-alloc 8 256 --const-fixed $ROOT/g30/const_fixed_u238.json --qoi-lanes $ROOT/g30/r2 $LN --qoi-lanes-primary --lr-lhs 12 --field-p1 $ROOT/g30/cc_p1/q1_sub.npz --lr-fcur $ROOT/g30/cc_p1/control_J.npy --gcl'
cat > $here/logs/r16_gfile_part.sh <<EOS
#!/bin/bash
# one part of the geometry file: bash r16_gfile_part.sh J
source $GW/examples/rmc/campaign/local_env.sh; cd \$WT/examples/rmc
j=\$1; P=\$ROOT/g30/cc_p1/gcl_parts; mkdir -p \$P
bash production/run_g30.sh gfile_\$j --seed-base \$((97000000 + 1000 * j)) $GARGS --run-name gfile_\$j \
  --gcl-file-build \$P/part_\$j.npz --gcl-file-blocks \${GBLOCKS:-2000} --gcl-file-rays 250 --gcl-file-block0 \$((2000 * j))
test -f \$P/part_\$j.npz && echo "built part \$j" || echo "FAILED part \$j (see \$ROOT/g30/tq/gfile_\$j.log)"
EOS
chmod +x $here/logs/r16_gfile_part.sh
jb=$(sbatch --parsable $common --time 02:00:00 --job-name rmc_r16build --output $here/logs/rmc_r16build.out --wrap "
  set -e; source $HPC_ENV; export OMP_NUM_THREADS=1; cd $GW
  cmake --build build -j24
  test -f openmc/lib/libopenmc.so
  source examples/rmc/campaign/local_env.sh; cd examples/rmc
  rm -f \$ROOT/g30/tq/gclsmoke.json \$ROOT/g30/cc_p1/gcl_smoke_file.npz
  bash production/run_g30.sh gclsmoke --seed-base 999 $GARGS --run-name gclsmoke --inactive 3 --active 4 --balance-reset 2
  test -f \$ROOT/g30/tq/gclsmoke.json
  bash production/run_g30.sh gfsmoke --seed-base 998 $GARGS --run-name gfsmoke \
    --gcl-file-build \$ROOT/g30/cc_p1/gcl_smoke_file.npz --gcl-file-blocks 2 --gcl-file-rays 20
  \$PYTHON gates/gcl_file.py info \$ROOT/g30/cc_p1/gcl_smoke_file.npz")
echo "build + smoke: job $jb"
jf=$(sbatch --parsable --dependency afterok:$jb $common --time 12:00:00 --job-name rmc_r16gfile --output $here/logs/rmc_r16gfile.out \
    --wrap "source $HPC_ENV; export OMP_NUM_THREADS=1; seq 0 11 | xargs -P 12 -I{} bash $here/logs/r16_gfile_part.sh {}")
jm=$(sbatch --parsable --dependency afterok:$jf --nodes 1 --ntasks 1 --cpus-per-task 2 --mem 16G --wckey $HPC_PROJECT $part \
    --time 00:30:00 --job-name rmc_r16gmerge --output $here/logs/rmc_r16gmerge.out \
    --wrap "source $HPC_ENV; source $GW/examples/rmc/campaign/local_env.sh; cd \$WT/examples/rmc; \
            \$PYTHON gates/gcl_file.py merge \$ROOT/g30/cc_p1/gcl_geom.npz \$ROOT/g30/cc_p1/gcl_parts/part_{0..11}.npz")
echo "geometry file: job $jf, merge: job $jm"
ids=":$jm"
for c in c16a c16b c16c c16d; do
  for r in "101 112" "113 124" "125 136"; do
    set -- $r
    j=$(sbatch --parsable --dependency afterok:$jb $common --time 24:00:00 --job-name rmc_${c}_$1 --output $here/logs/rmc_${c}_$1.out \
        --wrap "source $HPC_ENV; export OMP_NUM_THREADS=1; bash $GW/examples/rmc/campaign/run_campaign.sh $c $1 $2 12")
    echo "$c $1-$2: job $j"; ids="$ids:$j"
  done
done
j=$(sbatch --parsable --dependency afterany$ids --nodes 1 --ntasks 1 --cpus-per-task 4 --mem 160G \
    --wckey $HPC_PROJECT $part --time 04:00:00 --job-name rmc_r16sum --output $here/logs/r16sum_%j.out \
    --wrap "source $HPC_ENV; bash $GW/examples/rmc/campaign/hpc/round16_summary.sh")
echo "summary: job $j (runs after the others)"
