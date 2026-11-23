#!/bin/sh
cd /home/claude/vwork
export HDF5_USE_FILE_LOCKING=FALSE OPENMC_CROSS_SECTIONS=/home/claude/xs_noinel/cross_sections.xml PYTHONPATH=/home/claude/ommc/examples/rmc RMC_BAND_VARIANT= OMP_NUM_THREADS=1
X="--work /home/claude/vwork/e2e/noinel --fine-lifts 200 200 200 200 200 4000 800 200 --inactive 40 --active 60 --N 20000 --N-f 20000 --N-delta 40000 --N-B 40000 --tally-points 0 --k-update balance --balance-reset 39 --loss-estimator forward --field-loss 100000 --f-energy-importance 0.9 --band-field 128x16 --field-constants /home/claude/vwork/e2e/noinel/consts.json --lr-rays 500 --lr-K 4 --lr-sites 8 --amplitudes kratio --lr-band-rays 0"
G=$1; S=$2; N=$3; shift 3
OUT=/home/claude/vwork/bandruns/r1/lr_${N}_g${G}_$S.json
python /home/claude/ommc/examples/rmc/stage8.py $X --variant band_lr --exact-fission --exact-scatter --exact-general --x2-per-decade 10 --x2 6 3 $G --x2-label --x2-order fsr --replicas 1 --seed-base $((61000+S)) --run-name lr_${N}_${G}_$S "$@" --out $OUT.tmp > bandruns/r1/lr_${N}_g${G}_$S.log 2>&1 && mv $OUT.tmp $OUT
