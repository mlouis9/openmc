source /home/claude/env.sh; source /home/claude/vwork/bandruns/X.sh
X=${X/--amplitudes kratio/--amplitudes matched}
cd /home/claude/ommc/examples/rmc
R=/home/claude/vwork/r8
C="--field-production 20000 --collision-production --fdiag-snaps 45 70 98 --flight-systematic"
run() { name=$1; shift; mkdir -p $R/$name; python stage8.py $X $EXACT --replicas 1 --seed-base 61000 $C --fdiag $R/$name "$@" --out $R/$name.json > $R/$name.log 2>&1; }
MG="--mg-field --mg-match --mg-lifts /home/claude/vwork/e2e/noinel/pincell_exact_volumes/mg_relift/rmc_lifts.h5"
