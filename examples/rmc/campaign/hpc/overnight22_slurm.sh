#!/bin/bash
# Round 23 (Slurm): the scoping campaign. Every part answers one question that decides whether a robust 20x is
# within reach, with its threshold stated in RMC_Scoping_Campaign.tex. Results in $RMCDIR/hpc_out23/report_round23.txt.
#   S1 correctness: the U-238 fission offset at the node, localized by incident-energy band on both sides (responses
#      with windows, 'U238:f@lo/hi'); 24 RMC replicas (480 active) against 24 analog replicas
#   S2 variance law: production on g30 with a zero-mean null injection of the injection's own shape, ETA 0, 0.25,
#      0.5, 1 (injected weight x1, 1.5, 2, 3), 24 replicas each: the exponent p of V ~ W^p
#   S3 cancellation per cost: two-collision groups 64 and 128, reach 15 cm, every generation, fission groups 32
#      (12 replicas each; production's base is S2's ETA 0)
#   S4 transfer to water under the same evaluable reaction laws as graphite (no inelastic or (n,xn), stationary
#      targets, no thermal law): whole precompute, 24 RMC + 24 analog replicas. H1 comes from FULLXS (a standard
#      library, e.g. OpenMC's ENDF/B-VII.1) when the no-inelastic library has none. The realistic physics
#      (RMC_PHYSICS=real) is left for its own phase.
#   S5 representation floor: the collision-consistent ceiling at three shell resolutions (fuel,moderator shells
#      4,8 / 16,32 / 32,64; production's ceiling run used 8,16)
#   S6 analog rows with the pin-wise rebalance (CMFD feedback with the flat mode), n = 16 and 64, against the RMC rows
#      of round 22b with and without their rebalance; RMC rows of 16 with the add-back states scaled with the pins
#      (row16z, row16rz: 12 replicas each), so that each pin's injection has the single pin's sample count
#   build: worktree openmc-scope at this commit, smoke runs of every new device (afterok for everything)
#   FULLXS=/path/cross_sections.xml PARTS=12345 bash overnight22_slurm.sh     (PARTS: which of S1-S6, default all)
set -e
: "${HPC_PROJECT:?}"; : "${HPC_ENV:?}"; : "${RMCDIR:?}"
here=$(cd "$(dirname "$0")" && pwd)
part=""; [ -n "$HPC_PARTITION" ] && part="--partition $HPC_PARTITION"
PARTS=${PARTS:-123456}
O=$RMCDIR/hpc_out23; mkdir -p $here/logs $O
CF=$RMCDIR/openmc-cf; GW=$RMCDIR/openmc-scope
sha=$(git -C $CF rev-parse HEAD)
if [ -d $GW ]; then git -C $GW checkout -q -f --detach $sha; else git -C $CF worktree add --detach $GW $sha; fi
echo "openmc-scope at $(git -C $GW log --oneline -1)"
ver=$(git -C $CF describe --tags --abbrev=0 2>/dev/null || echo v0.15.0)
printf 'commit: %s\nnode: %s\ndescribe-name: %s\n' $sha $sha $ver > $GW/.git_archival.txt
gitexe=$(command -v git)
( source $HPC_ENV; cd $GW && cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo -DOPENMC_USE_OPENMP=off -DOPENMC_USE_MPI=off \
    -DHDF5_ROOT=$CONDA_PREFIX -DCMAKE_PREFIX_PATH=$CONDA_PREFIX -DCMAKE_CXX_COMPILER=${CXX:-g++} -DCMAKE_C_COMPILER=${CC:-gcc} \
    -DGIT_EXECUTABLE=$gitexe > $here/logs/rmc_r23configure.out 2>&1 ) \
  || { echo "configure failed: see $here/logs/rmc_r23configure.out"; exit 1; }
H=$GW/examples/rmc/campaign/hpc
CLEAN="unset WT RMCDIR CAMPAIGN THEORY ROOT RMC_ROOT RMC_FUEL_COMP RMC_RESPONSES RMC_RESP_MIX RMC_ROW_CHECK BPP ACT RMC_XS RMC_PHYSICS RMC_LAT RMC_MODERATOR RMC_PITCH RMC_MESH_N AN_TAG AN_EXTRA AN_OUTD LAT_EXTRA CC_NSHELLS CC_OUTROOT"
common="--nodes 1 --exclusive --mem 0 --wckey $HPC_PROJECT $part"
sub() { local d=""; [ -n "$3" ] && d="--dependency $3"
  sbatch --parsable $d $common --time $2 --job-name $1 --output $here/logs/$1.out --wrap "$4"; }
FN=$RMCDIR/fieldnode_g30; DEP=$RMCDIR/dep_g30
# S1's responses: U-238 fission and the flux in four incident-energy bands each, with their totals and two controls
RESP1="U238:f,U238:f@1e5/1e6,U238:f@1e6/2e6,U238:f@2e6/4e6,U238:f@4e6/3e7,flux,flux@1e-5/0.625,flux@0.625/1e5,flux@1e5/1e6,flux@1e6/3e7,U238:a,U235:f"
NODE="export RMC_ROOT=$FN/vwork RMC_FUEL_COMP=$DEP/node_lib.json RMC_RESPONSES=$RESP1 OMP_NUM_THREADS=1"
SM='--inactive 3 --active 4 --balance-reset 2'
jb=$(sub rmc_r23build 03:00:00 "" "
  set -e; source $HPC_ENV; $CLEAN; export OMP_NUM_THREADS=1; cd $GW
  cmake --build build -j24
  test -f openmc/lib/libopenmc.so
  source examples/rmc/campaign/local_env.sh; export PATH=\$WT/build/bin:\$PATH; cd examples/rmc
  S=$O/smoke; mkdir -p \$S
  # null injection and every-generation reweighting on g30
  rm -f \$ROOT/g30/tq/g30_nl50c900.json \$ROOT/g30/tq/g30_xec900.json
  ACT=4 SCOPE_EXTRA='--inactive 3 --balance-reset 2' bash campaign/hpc/scope_runs.sh nl50 900 900 1
  ACT=4 SCOPE_EXTRA='--inactive 3 --balance-reset 2' bash campaign/hpc/scope_runs.sh xe 900 900 1
  grep -q '\"null\"' \$ROOT/g30/tq/g30_nl50c900.json
  test -f \$ROOT/g30/tq/g30_xec900.json
  # energy-windowed responses at the node, both sides
  ( $NODE; source campaign/local_env.sh; rm -f \$ROOT/g30/tq/g30x_basec900.json
    ACT=4 SCOPE_EXTRA='--inactive 3 --balance-reset 2' bash campaign/hpc/scope_runs.sh base 900 900 1
    grep -q 'U238:f@1e6/2e6' \$ROOT/g30/tq/g30x_basec900.json
    RMC_PITCH=3.0 RMC_MESH_N=28 OPENMC_CROSS_SECTIONS=\$XS \$PYTHON campaign/hpc/analog_supercell.py 1 999 \$S/an_resp_smoke.json \
      --mesh --responses --batches 8 --inactive 3 --per-pin 2000
    grep -q 'U238:f@1e6/2e6' \$S/an_resp_smoke.json )
  # analog row with the rebalance
  RMC_PITCH=3.0 RMC_MESH_N=28 OPENMC_CROSS_SECTIONS=\$XS \$PYTHON campaign/hpc/analog_lattice.py 4 999 \$S/lat_rb_smoke.json \
    --batches 8 --inactive 3 --per-pin 1000 --rebalance
  test -f \$S/lat_rb_smoke.json
  echo 'build and round 23 smoke ok'")
echo "build + smoke: job $jb"
ids=""
add() { ids="$ids:$1"; }
if [[ $PARTS == *1* ]]; then
  for r in "1 12" "13 24"; do set -- $r
    j=$(sub rmc_r23s1_$1 24:00:00 "afterok:$jb" "source $HPC_ENV; $CLEAN; $NODE; ACT=480 bash $H/scope_runs.sh base $1 $2 12"); add $j
  done
  j=$(sub rmc_r23s1an 12:00:00 "afterok:$jb" "source $HPC_ENV; $CLEAN; export RMC_FUEL_COMP=$DEP/node_lib.json RMC_RESPONSES=$RESP1 \
      AN_TAG=x23 AN_EXTRA=--responses AN_OUTD=$O/analog_s1 AN_SEED0=730000; bash $H/analog_supercells.sh 1 1 24 24 --mesh"); add $j
  echo "S1 offset by band: submitted"
fi
if [[ $PARTS == *2* ]]; then
  for c in base nl25 nl50 nl100; do for r in "1 12" "13 24"; do set -- $r
    j=$(sub rmc_r23s2_${c}_$1 16:00:00 "afterok:$jb" "source $HPC_ENV; $CLEAN; export OMP_NUM_THREADS=1; bash $H/scope_runs.sh $c $1 $2 12"); add $j
  done; done
  echo "S2 variance law: submitted"
fi
if [[ $PARTS == *3* ]]; then
  for c in xg64 xg128 xd15 xe fg32; do
    j=$(sub rmc_r23s3_$c 16:00:00 "afterok:$jb" "source $HPC_ENV; $CLEAN; export OMP_NUM_THREADS=1; bash $H/scope_runs.sh $c 1 12 12"); add $j
  done
  echo "S3 cancellation sweep: submitted"
fi
if [[ $PARTS == *4* ]]; then
  # water under the same evaluable reaction laws as graphite (no inelastic or (n,xn), stationary targets, no thermal
  # law): the no-inelastic library plus H1 (which has no inelastic channels). FULLXS, a standard library, supplies H1
  # when the no-inelastic library has no usable copy of it.
  NOINEL=$RMCDIR/rmc_local_campaign/xs_noinel/cross_sections.xml; WXS=$O/xs_water_simple.xml
  if [ -n "$FULLXS" ] && [ -f "$FULLXS" ]; then
    ( source $HPC_ENV; python3 $GW/examples/rmc/runs/merge_libs.py $NOINEL $FULLXS $WXS )
  else
    ( source $HPC_ENV; python3 $GW/examples/rmc/runs/merge_libs.py $NOINEL $NOINEL $WXS )
  fi
  if ! ( source $HPC_ENV; python3 -c "
import sys, xml.etree.ElementTree as ET
ok = any(l.get('materials') == 'H1' for l in ET.parse('$WXS').getroot().findall('library'))
sys.exit(0 if ok else 1)" ); then
    echo "S4 water: SKIPPED (no H1 in the no-inelastic library; set FULLXS to a standard library's cross_sections.xml)"
  else
    R=$RMCDIR/scope_ws/vwork; mkdir -p $R
    ENVP="export RMC_ROOT=$R RMC_LAT=water RMC_PHYSICS=simple RMC_XS=$WXS OMP_NUM_THREADS=1"
    jf=$(sub rmc_r23fb_ws 08:00:00 "afterok:$jb" "source $HPC_ENV; $CLEAN; $ENVP; bash $H/field_build.sh $R")
    j=$(sub rmc_r23s4_ws 16:00:00 "afterok:$jf" "source $HPC_ENV; $CLEAN; $ENVP; bash $H/scope_runs.sh base 1 24 12"); add $j
    j=$(sub rmc_r23s4an_ws 12:00:00 "afterok:$jb" "source $HPC_ENV; $CLEAN; export RMC_PHYSICS=simple RMC_XS=$WXS \
        RMC_MODERATOR=water RMC_PITCH=1.26 RMC_MESH_N=12 AN_OUTD=$O/analog_ws AN_TAG=s4; bash $H/analog_supercells.sh 1 1 24 24 --mesh"); add $j
    echo "S4 water (simplified physics): field build $jf, runs submitted"
  fi
fi
if [[ $PARTS == *5* ]]; then
  for spec in "ccA 4,8" "ccC 16,32" "ccD 32,64"; do set -- $spec
    j=$(sub rmc_r23s5_$1 08:00:00 "afterok:$jb" "source $HPC_ENV; $CLEAN; export OMP_NUM_THREADS=1 CC_NSHELLS=$2 CC_OUTROOT=hpc_out23; \
        bash $H/cc_shell.sh 12 100 $1"); add $j
  done
  echo "S5 representation floor: submitted"
fi
if [[ $PARTS == *6* ]]; then
  for spec in "16 200 50" "64 300 100"; do set -- $spec
    j=$(sub rmc_r23s6_$1 24:00:00 "afterok:$jb" "source $HPC_ENV; $CLEAN; export AN_OUTD=$O/lattice_rb LAT_EXTRA=--rebalance; \
        bash $H/analog_lattices.sh $1 1 12 12 $2 $3"); add $j
  done
  # the RMC row of 16 with the add-back states scaled with the pins (every pin's injection has the single pin's
  # sample count), without and with the rebalance
  for c in row16z row16rz; do
    j=$(sub rmc_r23s6_$c 36:00:00 "afterok:$jb" "source $HPC_ENV; $CLEAN; export OMP_NUM_THREADS=1; \
        bash $GW/examples/rmc/campaign/run_campaign.sh $c 1 12 12"); add $j
  done
  echo "S6 analog rows with the rebalance, RMC rows with scaled injection: submitted"
fi
j=$(sbatch --parsable --dependency afterany$ids --nodes 1 --ntasks 1 --cpus-per-task 4 --mem 64G \
    --wckey $HPC_PROJECT $part --time 03:00:00 --job-name rmc_r23sum --output $here/logs/r23sum_%j.out \
    --wrap "source $HPC_ENV; $CLEAN; FULLXS=$FULLXS bash $H/round23_summary.sh")
echo "summary: job $j (after all of the above)"
