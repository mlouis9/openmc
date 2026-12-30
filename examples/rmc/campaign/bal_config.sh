# Round 25 configurations (sourced by run_campaign.sh and hpc/scope_runs.sh).
#   bal_parse NAME LATTICE_ROOT   ->  sets BALX (stage8 arguments) and BZ BB BR BQ (add-back states and bank in
#   thousands, long rays, ray design)
# NAME = <parts>[_r<rho x 100>][_Z<k>][_B<k>][_R<rays>][_q][_s][_d]
#   parts   letters of balance.py's parts: b the comb on the sorted bank, h the children at their expectation, i the
#           injection's nets at their law in six bands (needs $LATTICE_ROOT/bal/law.npz), j the same in thirty
#           bands (bal/law30.npz), n none
#   r<100 rho>  the smaller-residual oracle (--field-scale; biased mean, for variances only)
#   Z, B, R add-back states and bank particles (thousands), long rays (defaults: production's 12, 100, 60)
#   q       the difference term's energies stratified across the rays (--lr-lhs bit 16)
#   s       snapshot lanes in place of the RESOLVE lanes for the responses' low part (snapshot_lanes.py; the file
#           $LATTICE_ROOT/snap/snap.npz is built by the first run that finds it missing, so build it once beforehand)
#   d       the field with four energy sub-bins per lift bin ($LATTICE_ROOT/cc4, data term 4_2_8; round 27): the control's
#           emission is added back flat within each bin, a bias of -2.4e-4 on U-238 capture with one sub-bin, -0.3e-4 with
#           four (gates/inbin_bias.py). Its own constants (const_cc4*.json) and lanes (snap/snap4.npz); no balancing law
bal_parse() {
  [[ $1 =~ ^([nbhij]+)(_r([0-9]+))?(_Z([0-9]+))?(_B([0-9]+))?(_R([0-9]+))?(_q)?(_s)?(_d)?$ ]] || { echo "bad balance CONFIG $1"; return 1; }
  local p=${BASH_REMATCH[1]} rho=${BASH_REMATCH[3]:-100}
  BZ=${BASH_REMATCH[5]:-12}; BB=${BASH_REMATCH[7]:-100}; BR=${BASH_REMATCH[9]:-60}; BQ=12
  [ -n "${BASH_REMATCH[10]}" ] && BQ=28
  local snap=${BASH_REMATCH[11]} sub4=${BASH_REMATCH[12]}
  local parts=""
  [[ $p == *b* ]] && parts="$parts,comb"
  [[ $p == *h* ]] && parts="$parts,child"
  [[ $p == *[ij]* ]] && parts="$parts,inj"
  local law=$2/bal/law.npz
  [[ $p == *j* ]] && law=$2/bal/law30.npz
  BALX=""
  [ -n "$parts" ] && BALX="--balance ${parts#,} --balance-bins 24"
  if [[ $p == *[ij]* ]] || [ "$rho" != 100 ]; then
    [ -f $law ] || { echo "missing $law (gates/balance_law.py)"; return 1; }
    BALX="$BALX --balance-law $law"
  fi
  [ -n "$snap" ] && { mkdir -p $2/snap; BALX="$BALX --qoi-snap $2/snap/snap.npz --field-p1-ff 20000"; }
  if [ -n "$sub4" ]; then
    [[ $p == *[ij]* ]] && { echo "the balancing laws belong to the one-sub-bin field"; return 1; }
    [ -f $2/cc4/q1_sub.npz ] || { echo "missing $2/cc4 (campaign/hpc/sub4_field.sh)"; return 1; }
    BALX="${BALX//snap.npz/snap4.npz} --resolve-field $2/cc4 --fixed-control $2/cc4/control.npy --lr-data-term 4_2_8 \
      --field-p1 $2/cc4/q1_sub.npz --lr-fcur $2/cc4/control_J.npy --const-fixed $2/const_cc4${RMC_RESPONSES:+_resp}.json"
  fi
  [ "$rho" != 100 ] && BALX="$BALX --field-scale $(awk "BEGIN{print $rho / 100}")"
  return 0
}
