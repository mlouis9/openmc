#!/bin/bash
# Bitterroot (Slurm). Same usage and behaviour as submit_pbs.sh:
#   bash submit_slurm.sh CONFIG FIRST LAST NPAR [WALLTIME] [PER_JOB]
# HPC_PROJECT is passed as --wckey; set HPC_PARTITION if your account needs a partition other than the default.
set -e
here=$(cd "$(dirname "$0")" && pwd)
cfg=$1; first=$2; last=$3; npar=$4; wall=${5:-04:00:00}; per=${6:-$npar}
: "${HPC_PROJECT:?export HPC_PROJECT=<your project code>}"; : "${HPC_ENV:?export HPC_ENV=<path to your env file>}"
part=""; [ -n "$HPC_PARTITION" ] && part="#SBATCH --partition ${HPC_PARTITION}"
mkdir -p "$here/logs"
for ((a = first; a <= last; a += per)); do
  b=$((a + per - 1)); [ $b -gt $last ] && b=$last
  sbatch <<JOB
#!/bin/bash
#SBATCH --job-name rmc_${cfg}_${a}
#SBATCH --wckey ${HPC_PROJECT}
#SBATCH --nodes 1
#SBATCH --exclusive
#SBATCH --mem 0
#SBATCH --time ${wall}
#SBATCH --output ${here}/logs/rmc_${cfg}_${a}-${b}.out
${part}
source ${HPC_ENV}
export OMP_NUM_THREADS=1
echo "host \$(hostname)  start \$(date)  ${cfg} ${a}-${b} npar ${npar}"
bash ${here}/../run_campaign.sh ${cfg} ${a} ${b} ${npar}
echo "end \$(date)"
JOB
  echo "submitted ${cfg} ${a}-${b}"
done
