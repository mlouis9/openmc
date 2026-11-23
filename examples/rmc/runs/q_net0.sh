#!/bin/sh
cd /home/claude/vwork/bandruns
export XS=/home/claude/xs_noinel/cross_sections.xml OMP_NUM_THREADS=1
X="--work /home/claude/vwork/e2e/noinel --fine-lifts 200 200 200 200 200 4000 800 200 --inactive 40 --active 60 --N 20000 --N-f 20000 --N-delta 40000 --N-B 40000 --tally-points 0 --k-update balance --balance-reset 39 --loss-estimator forward --field-loss 100000 --f-energy-importance 0.9 --band-field 128x16 --field-constants /home/claude/vwork/e2e/noinel/consts.json --lr-rays 500 --lr-K 4 --lr-sites 8 --lr-band-rays 2"
./runq.sh lr_net0 61100 3 "" -- $X --variant band_lr_net --lr-band-rays 0
./runq.sh lr_net2k 61200 3 "" -- $X --variant band_lr_net --lr-band-rays 0 --lr-rays 2000
