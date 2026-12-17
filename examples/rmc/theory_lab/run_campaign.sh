#!/bin/bash
# Run a laboratory campaign (book Ch. 16, Track A) on one node with NPAR workers.
#   bash run_campaign.sh sweep OUTDIR [NPAR] [FIRST] [LAST]
#   bash run_campaign.sh mc    OUTDIR [NPAR] [FIRST] [LAST]
# Works inside any batch allocation (PBS or Slurm) or interactively. Restart-safe.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
kind=$1; out=$2; npar=${3:-$(nproc)}
n=$(python3 "$HERE/run_lab_case.py" list "$kind")
first=${4:-0}; last=${5:-$((n - 1))}
mkdir -p "$out"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
# build the lattice caches serially first so workers do not race on them
python3 "$HERE/run_lab_case.py" "$kind" "$first" "$out" > "$out/log_first.txt" 2>&1 || true
seq "$first" "$last" | xargs -P "$npar" -I{} bash -c \
  "python3 '$HERE/run_lab_case.py' $kind {} '$out' >> '$out/log_{}.txt' 2>&1 || echo 'FAILED {}'"
python3 "$HERE/analyze_campaign.py" "$out" || true
