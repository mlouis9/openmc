#!/bin/bash
# Round 19 (Slurm): the bank as the floor, and the depletion responses. Results in $RMCDIR/hpc_out17.
#   (a) bank scan on c16c (round 18 found half the bank doubles B): c18shapeB200, c18shapeB400 (production's table,
#       2x and 4x the bank and the difference-term samples), c18mixB200, c18mixB400 (the 50/50 table, which tied c16c),
#       36 replicas each (12 nodes)
#   (b) the depletion responses at 10 MWd/kgHM (round 17's node field): c19r = c16c with RMC_RESPONSES (micro fission and
#       absorption of U-235, U-238, Pu-239, Pu-240, Pu-241, Xe-135 and Sm-149, and the flux, per fuel region), the
#       multigroup lane integrals logged per generation for the control lanes (36 replicas, 3 nodes), and 48 analog
#       replicas at the same composition with the same responses (4 nodes)
#   bash overnight17_slurm.sh            (PARTS=a or PARTS=b for one part; AFTER="jobids" adds jobs the summary waits for)
set -e
: "${HPC_PROJECT:?}"; : "${HPC_ENV:?}"; : "${RMCDIR:?}"
here=$(cd "$(dirname "$0")" && pwd)
part=""; [ -n "$HPC_PARTITION" ] && part="--partition $HPC_PARTITION"
PARTS=${PARTS:-ab}
O=$RMCDIR/hpc_out17; mkdir -p $here/logs $O
CF=$RMCDIR/openmc-cf; GW=$RMCDIR/openmc-gcl
sha=$(git -C $CF rev-parse HEAD)
[ -f $GW/openmc/lib/libopenmc.so ] || { echo "no openmc-gcl build: run overnight14_slurm.sh first"; exit 1; }
git -C $GW checkout -q -f --detach $sha; echo "openmc-gcl at $(git -C $GW log --oneline -1)"
H=$GW/examples/rmc/campaign/hpc
CLEAN="unset WT RMCDIR CAMPAIGN THEORY ROOT RMC_ROOT RMC_FUEL_COMP RMC_RESPONSES"
common="--nodes 1 --exclusive --mem 0 --wckey $HPC_PROJECT $part"
FN=$RMCDIR/fieldnode_g30; DEP=$RMCDIR/dep_g30
RESP="U235:f,U235:a,U238:f,U238:a,Pu239:f,Pu239:a,Pu240:a,Pu241:f,Pu241:a,Xe135:a,Sm149:a,flux"
[ -f $FN/vwork/g30/cc_p1/q1_sub.npz ] || { [[ $PARTS == *b* ]] && { echo "no node field: run round 17 part 3 first"; exit 1; }; }
sub() { local d=""; [ -n "$3" ] && d="--dependency $3"
  sbatch --parsable $d $common --time $2 --job-name $1 --output $here/logs/$1.out --wrap "$4"; }
ids=""; for w in ${AFTER:-}; do ids="$ids:$w"; done   # AFTER="id id ...": other jobs the summary waits for
if [[ $PARTS == *a* ]]; then
  for c in c18shapeB200 c18shapeB400 c18mixB200 c18mixB400; do
    for r in "101 112" "113 124" "125 136"; do set -- $r
      j=$(sub rmc_${c}_$1 36:00:00 "" "source $HPC_ENV; $CLEAN; export OMP_NUM_THREADS=1; bash $GW/examples/rmc/campaign/run_campaign.sh $c $1 $2 12")
      echo "$c $1-$2: job $j"; ids="$ids:$j"
    done
  done
fi
if [[ $PARTS == *b* ]]; then
  # the node's frozen-field constants with the cone response rates (const_fixed_u238_resp.json), built once
  NODE="export RMC_ROOT=$FN/vwork RMC_FUEL_COMP=$DEP/node_lib.json RMC_RESPONSES=$RESP OMP_NUM_THREADS=1"
  jc=$(sub rmc_c19cf 06:00:00 "" "source $HPC_ENV; $CLEAN; $NODE CONST_ONLY=1; bash $GW/examples/rmc/campaign/run_campaign.sh c19r 0 0 1")
  echo "c19r constants: job $jc"
  for r in "101 112" "113 124" "125 136"; do set -- $r
    j=$(sub rmc_c19r_$1 36:00:00 "afterok:$jc" "source $HPC_ENV; $CLEAN; $NODE; bash $GW/examples/rmc/campaign/run_campaign.sh c19r $1 $2 12")
    echo "c19r $1-$2: job $j"; ids="$ids:$j"
  done
  for r in "1 12" "13 24" "25 36" "37 48"; do set -- $r
    j=$(sub rmc_r19an_$1 16:00:00 "" "source $HPC_ENV; $CLEAN; export RMC_FUEL_COMP=$DEP/node_lib.json RMC_RESPONSES=$RESP AN_TAG=d10r12 AN_EXTRA=--responses; bash $H/analog_supercells.sh 1 $1 $2 12 --mesh")
    echo "analog responses $1-$2: job $j"; ids="$ids:$j"
  done
fi
j=$(sbatch --parsable --dependency afterany$ids --nodes 1 --ntasks 1 --cpus-per-task 4 --mem 160G \
    --wckey $HPC_PROJECT $part --time 04:00:00 --job-name rmc_r19sum --output $here/logs/r19sum_%j.out \
    --wrap "source $HPC_ENV; $CLEAN; bash $H/round19_summary.sh")
echo "summary: job $j (runs after the others)"
