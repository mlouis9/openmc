# Arguments shared by every production run (sourced by run_*.sh). WORK is the lattice's
# precompute directory (build_lattice.sh), set by the caller.
X="--work $WORK --fine-lifts 200 200 200 200 200 4000 800 200 \
 --inactive 40 --active 60 --N 20000 --N-f 20000 --N-delta 40000 --N-B 40000 \
 --tally-points 0 --k-update balance --balance-reset 39 --loss-estimator forward \
 --field-loss 100000 --f-energy-importance 0.9 --band-field 128x16 \
 --lr-rays 500 --lr-K 4 --lr-sites 16 --amplitudes matched --lr-band-rays 0"
EXACT="--variant band_lr --exact-fission --exact-scatter --exact-general --x2-per-decade 10 --x2 6 3 32 --x2-label --x2-order fsr --lr-control-amp b"
C="--field-production 20000 --collision-production --flight-systematic"
MGS="--mg-field --mg-match --mg-lifts $LAT/relift/lifts_sweep10.h5 --mg-split $LAT/relift/splits.npz sweep10"
E1="--site-alloc 0.25 --lane-adapt 0.9 --site-res 0.05"
P="--x2 6 9 32 --x2-per-decade 40 --hybrid-t34 0.5"
Q="--ray-qoi --bank-path-tally 2 0.5 --bank-tally ev --mg-stride 1"
CC="--resolve-field $LAT/cc --fixed-control $LAT/cc/control.npy"
B0="--const-balance --lr-refresh 5 --mg-stride 4 --hybrid-skip -1 0 0 --adapt-proposal --hybrid-shadow 0.3 $ROOT/res/shadow_fuel.npz --hybrid-rim 0.15 0.03 0.4096 0.0 0.0 -1.0 1.0"
AM="--amplitudes blend --amp-gamma 0"
BEST="--lr-data-term 1_2_8 --d-beta 0.3 --lr-qoi-k 32 --cone 1.0 --lattice-cv 128 --lattice-cv-tau 2"
