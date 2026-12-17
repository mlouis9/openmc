#!/bin/bash
# Which sampled part of the add-back evaluation carries the evaluation-to-evaluation noise of the
# residual (round 4: 0.35 of the floor in the moderator 4 eV - 5.5 keV band, independent of lines)?
# Same states and design for every variant (same seeds), NRUN runs of N0 states each, 64 lines.
#   bash noise_variants.sh [NRUN=4] [N0=150]
here=$(cd "$(dirname "$0")" && pwd)
nrun=${1:-4}; n0=${2:-150}
run() { v=$1; shift; env "$@" bash $here/pod_snapshots.sh $nrun $n0 64 noise_$v > $here/logs/noise_$v.out 2>&1; }
run base &
run J256  POD_J=256 &
run norr  POD_RRTAU=1e9 &
run not1  POD_EXTRA="--hybrid 16 0 6000 16" &
run nolcv POD_EXTRA="--lattice-cv 0" &
run nocone POD_EXTRA="--cone 0" &
wait
for v in base J256 norr not1 nolcv nocone; do echo "$v: $(ls $RMCDIR/hpc_out3/noise_$v/pod_*.npz 2>/dev/null | wc -l) files"; done
