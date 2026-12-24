#!/bin/bash
# Round 17 (Slurm), three parts; results in $RMCDIR/hpc_out15. PARTS=123 (default) or any subset, e.g. PARTS=1.
#   1. the best candidate c16c (R60 K12 s24 Z12k, geometric control lanes) to 108 replicas, and an allocation search
#      around it: gR40K12s24Z12, gR90K12s24Z12, gR60K12s24Z8, gR60K12s24Z16, gR60K16s24Z12, gR60K12s48Z12 (36 each)
#   2. the field's cost: the whole precompute rebuilt and timed from nothing in $RMCDIR/fieldcost_boc
#      (r17_field_build.sh), then 12 replicas of c16c on that field (same proxies' geometry file: it does not depend
#      on the field)
#   3. a burned state: analog depletion of the g30 pin to 10 MWd/kgHM (depletion/burn.py, 23-nuclide chain), the field
#      rebuilt and timed at that composition ($RMCDIR/fieldnode_g30), 36 replicas of c16c there, and 48 analog
#      replicas at that composition (same tally) for the FOM and the mean
#   bash overnight15_slurm.sh
set -e
: "${HPC_PROJECT:?}"; : "${HPC_ENV:?}"; : "${RMCDIR:?}"
here=$(cd "$(dirname "$0")" && pwd)
part=""; [ -n "$HPC_PARTITION" ] && part="--partition $HPC_PARTITION"
PARTS=${PARTS:-123}
O=$RMCDIR/hpc_out15; mkdir -p $here/logs $O/fresh $O/node
CF=$RMCDIR/openmc-cf; GW=$RMCDIR/openmc-gcl
sha=$(git -C $CF rev-parse HEAD)
# python-only changes since round 16's build: move the worktree, keep its library
[ -f $GW/openmc/lib/libopenmc.so ] || { echo "no openmc-gcl build: run overnight14_slurm.sh first"; exit 1; }
git -C $GW checkout -q -f --detach $sha; echo "openmc-gcl at $(git -C $GW log --oneline -1)"
H=$GW/examples/rmc/campaign/hpc
CLEAN="unset WT RMCDIR CAMPAIGN THEORY ROOT RMC_ROOT RMC_FUEL_COMP"
common="--nodes 1 --exclusive --mem 0 --wckey $HPC_PROJECT $part"
FCB=$RMCDIR/fieldcost_boc; FN=$RMCDIR/fieldnode_g30; DEP=$RMCDIR/dep_g30
ids=""
sub() {  # sub NAME TIME DEP WRAP -> job id
  local d=""; [ -n "$3" ] && d="--dependency $3"
  sbatch --parsable $d $common --time $2 --job-name $1 --output $here/logs/$1.out --wrap "$4"
}
if [[ $PARTS == *1* ]]; then
  for r in "137 148" "149 160" "161 172" "173 184" "185 196" "197 208"; do set -- $r
    j=$(sub rmc_c16c_$1 24:00:00 "" "source $HPC_ENV; $CLEAN; export OMP_NUM_THREADS=1; bash $GW/examples/rmc/campaign/run_campaign.sh c16c $1 $2 12")
    echo "c16c $1-$2: job $j"; ids="$ids:$j"
  done
  for c in gR40K12s24Z12 gR90K12s24Z12 gR60K12s24Z8 gR60K12s24Z16 gR60K16s24Z12 gR60K12s48Z12; do
    for r in "101 112" "113 124" "125 136"; do set -- $r
      j=$(sub rmc_${c}_$1 24:00:00 "" "source $HPC_ENV; $CLEAN; export OMP_NUM_THREADS=1; bash $GW/examples/rmc/campaign/run_campaign.sh $c $1 $2 12")
      echo "$c $1-$2: job $j"; ids="$ids:$j"
    done
  done
fi
if [[ $PARTS == *2* ]]; then
  jfb=$(sub rmc_r17fieldboc 12:00:00 "" "source $HPC_ENV; bash $H/r17_field_build.sh $FCB/vwork")
  jfr=$(sub rmc_r17freshruns 24:00:00 "afterok:$jfb" "source $HPC_ENV; $CLEAN; export RMC_ROOT=$FCB/vwork OMP_NUM_THREADS=1; bash $GW/examples/rmc/campaign/run_campaign.sh c16c 101 112 12")
  echo "field build (fresh): job $jfb, its runs: job $jfr"; ids="$ids:$jfb:$jfr"
fi
if [[ $PARTS == *3* ]]; then
  jb=$(sub rmc_r17burn 24:00:00 "" "set -e; source $HPC_ENV; $CLEAN; source $GW/examples/rmc/campaign/local_env.sh
    export OPENMC_CROSS_SECTIONS=\$XS HDF5_USE_FILE_LOCKING=FALSE PATH=\$WT/build/bin:\$PATH OMP_NUM_THREADS=1
    cd \$WT/examples/rmc/depletion; [ -f chain_small.xml ] || \$PYTHON chain.py chain_small.xml
    \$PYTHON - <<PY
import xml.etree.ElementTree as ET, os
lib = {e.get('materials') for e in ET.parse(os.environ['XS']).getroot() if e.tag == 'library'}
need = ['U234','U235','U236','U237','U238','Np239','Pu239','Pu240','Pu241','I135','Xe135','Pm149','Sm149','Xe131','Rh103','Tc99','Cs133','Nd143','O16','O17']
miss = [n for n in need if n not in lib]
print('chain nuclides missing from the library:', miss or 'none')
PY
    [ -f $DEP/node.json ] || \$PYTHON burn.py g30 $DEP 2.5,5,7.5,10 2 10000 60 > $DEP.burn.log 2>&1 || { tail -30 $DEP.burn.log; exit 1; }
    \$PYTHON - <<PY
import json, os, xml.etree.ElementTree as ET
lib = {e.get('materials') for e in ET.parse(os.environ['XS']).getroot() if e.tag == 'library'}
c = json.load(open('$DEP/node.json'))
keep = {k: v for k, v in c.items() if k in lib}
json.dump(keep, open('$DEP/node_lib.json', 'w'), indent=1)
print('node: kept', len(keep), 'dropped (no data):', sorted(set(c) - set(keep)))
PY")
  jn=$(sub rmc_r17fieldnode 12:00:00 "afterok:$jb" "source $HPC_ENV; bash $H/r17_field_build.sh $FN/vwork $DEP/node_lib.json")
  echo "burn: job $jb, field at the node: job $jn"; ids="$ids:$jb:$jn"
  for r in "101 112" "113 124" "125 136"; do set -- $r
    j=$(sub rmc_r17node_$1 24:00:00 "afterok:$jn" "source $HPC_ENV; $CLEAN; export RMC_ROOT=$FN/vwork RMC_FUEL_COMP=$DEP/node_lib.json OMP_NUM_THREADS=1; bash $GW/examples/rmc/campaign/run_campaign.sh c16c $1 $2 12")
    echo "node c16c $1-$2: job $j"; ids="$ids:$j"
  done
  for r in "1 12" "13 24" "25 36" "37 48"; do set -- $r
    j=$(sub rmc_r17an_$1 12:00:00 "afterok:$jb" "source $HPC_ENV; $CLEAN; export RMC_FUEL_COMP=$DEP/node_lib.json AN_TAG=d10l12; bash $H/analog_supercells.sh 1 $1 $2 12 --mesh")
    echo "analog at the node $1-$2: job $j"; ids="$ids:$j"
  done
fi
j=$(sbatch --parsable --dependency afterany$ids --nodes 1 --ntasks 1 --cpus-per-task 4 --mem 160G \
    --wckey $HPC_PROJECT $part --time 04:00:00 --job-name rmc_r17sum --output $here/logs/r17sum_%j.out \
    --wrap "source $HPC_ENV; $CLEAN; bash $H/round17_summary.sh")
echo "summary: job $j (runs after the others)"
