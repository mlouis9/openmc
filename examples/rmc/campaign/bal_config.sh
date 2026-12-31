# Round 25 configurations (sourced by run_campaign.sh and hpc/scope_runs.sh).
#   bal_parse NAME LATTICE_ROOT   ->  sets BALX (stage8 arguments) and BZ BM BB BR BQ (add-back states and bank in
#   thousands, long rays, ray design)
# BAL_LAW=FILE overrides the balancing law's file.
# NAME = <parts>[_r<rho x 100>][_Z<k>][_M<n>][_B<k>][_R<rays>][_q][_s][_d|_m]
#   parts   letters of balance.py's parts: b the comb on the sorted bank, h the children at their expectation, i the
#           injection's nets at their law in six bands (needs $LATTICE_ROOT/bal/law.npz), j the same in thirty
#           bands (bal/law30.npz), n none
#   r<100 rho>  the smaller-residual oracle (--field-scale; biased mean, for variances only)
#   Z, B, R add-back states and bank particles (thousands), long rays (defaults: production's 12, 100, 60)
#   M       backward lines per add-back state (default: production's 16)
#   q       the difference term's energies stratified across the rays (--lr-lhs bit 16)
#   s       snapshot lanes in place of the RESOLVE lanes for the responses' low part (snapshot_lanes.py; the file
#           $LATTICE_ROOT/snap/snap.npz is built by the first run that finds it missing, so build it once beforehand)
#   d       the field with four energy sub-bins per lift bin ($LATTICE_ROOT/cc4, data term 4_2_8; round 27): the control's
#           emission is added back flat within each bin, a bias of -2.4e-4 on U-238 capture with one sub-bin, -0.3e-4 with
#           four (gates/inbin_bias.py). Its own constants (const_cc4*.json), lanes (snap/snap4.npz) and law (bal/law30_d.npz, from
#           sweeps: campaign/hpc/sweep_law.sh)
#   m       the field of a converged solution (round 28; campaign/hpc/march_field.sh builds $LATTICE_ROOT/ccm4): the control
#           from snapfield/march.py, exact first and second moments of the emission at every energy, four sub-bins, 1024
#           directions for the lattice control's mean. Its own constants, lanes (snap/snap_m.npz) and law (bal/law30_m.npz)
bal_parse() {
  [[ $1 =~ ^([nbhij]+)(_r([0-9]+))?(_Z([0-9]+))?(_M([0-9]+))?(_B([0-9]+))?(_R([0-9]+))?(_q)?(_s)?(_[dm])?$ ]] || { echo "bad balance CONFIG $1"; return 1; }
  local p=${BASH_REMATCH[1]} rho=${BASH_REMATCH[3]:-100}
  BZ=${BASH_REMATCH[5]:-12}; BM=${BASH_REMATCH[7]:-16}; BB=${BASH_REMATCH[9]:-100}; BR=${BASH_REMATCH[11]:-60}; BQ=12
  [ -n "${BASH_REMATCH[12]}" ] && BQ=28
  local snap=${BASH_REMATCH[13]} fld=${BASH_REMATCH[14]}
  local parts=""
  [[ $p == *b* ]] && parts="$parts,comb"
  [[ $p == *h* ]] && parts="$parts,child"
  [[ $p == *[ij]* ]] && parts="$parts,inj"
  local law=$2/bal/law.npz
  [[ $p == *j* ]] && law=$2/bal/law30.npz
  [ -n "$fld" ] && law=${law%.npz}$fld.npz
  [ -n "$BAL_LAW" ] && law=$BAL_LAW
  BALX=""
  [ -n "$parts" ] && BALX="--balance ${parts#,} --balance-bins 24"
  if [[ $p == *[ij]* ]] || [ "$rho" != 100 ]; then
    [ -f $law ] || { echo "missing $law (gates/balance_law.py)"; return 1; }
    BALX="$BALX --balance-law $law"
  fi
  [ -n "$snap" ] && { mkdir -p $2/snap; BALX="$BALX --qoi-snap $2/snap/snap.npz --field-p1-ff 20000"; }
  if [ "$fld" = _m ]; then
    [ -f $2/ccm4/q1_sub.npz ] || { echo "missing $2/ccm4 (campaign/hpc/march_field.sh)"; return 1; }
    BALX="${BALX//snap.npz/snap_m.npz} --resolve-field $2/ccm4 --fixed-control $2/ccm4/control.npy --lr-data-term 4_2_8 \
      --field-p1 $2/ccm4/q1_sub.npz --field-p2 --field-p1-emax 2.1e7 --field-p1-fuel --lr-fcur $2/ccm4/control_J.npy --lattice-cv 1024 \
      --const-fixed $2/const_ccm4${RMC_RESPONSES:+_resp}.json"
  fi
  if [ "$fld" = _d ]; then
    [ -f $2/cc4/q1_sub.npz ] || { echo "missing $2/cc4 (campaign/hpc/sub4_field.sh)"; return 1; }
    BALX="${BALX//snap.npz/snap4.npz} --resolve-field $2/cc4 --fixed-control $2/cc4/control.npy --lr-data-term 4_2_8 \
      --field-p1 $2/cc4/q1_sub.npz --lr-fcur $2/cc4/control_J.npy --const-fixed $2/const_cc4${RMC_RESPONSES:+_resp}.json"
  fi
  [ "$rho" != 100 ] && BALX="$BALX --field-scale $(awk "BEGIN{print $rho / 100}")"
  return 0
}
