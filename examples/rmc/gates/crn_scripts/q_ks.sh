cd /home/claude/vwork
export RMC_BAND_PARTITION=/home/claude/vwork/crn/bp_node.npz RMC_KEYED=1
for s in 70000 72000; do
  RMC_SHARE_SAVE=/home/claude/vwork/crn/shr$s bash job.sh wksR_$s crn 56 bash w_fp1.sh wksR_$s 40 1.0 --seed-base $s > /dev/null 2>&1
  RMC_SHARE_LOAD=/home/claude/vwork/crn/shr$s RMC_NUC_SCALE=U235:1.02 bash job.sh wksT_$s crn 56 bash w_fp1.sh wksT_$s 40 1.0 --seed-base $s > /dev/null 2>&1
done
echo DONE > crn/q_ks.done
