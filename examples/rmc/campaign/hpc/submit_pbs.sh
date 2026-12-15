#!/bin/bash
# Sawtooth (PBS Pro). One job per node; each job runs replicas FIRST..LAST of CONFIG, NPAR at a time.
#   bash submit_pbs.sh CONFIG FIRST LAST NPAR [WALLTIME] [PER_JOB]
# PER_JOB replicas go to each job (default NPAR, i.e. one wave per node). Needs HPC_PROJECT (the
# project code for -P) and HPC_ENV (a file that loads your Python/conda environment, see hpc_env.example.sh).
# Resubmitting the same range is safe: finished replicas are skipped, interrupted ones restart.
set -e
here=$(cd "$(dirname "$0")" && pwd)
cfg=$1; first=$2; last=$3; npar=$4; wall=${5:-04:00:00}; per=${6:-$npar}
: "${HPC_PROJECT:?export HPC_PROJECT=<your project code>}"; : "${HPC_ENV:?export HPC_ENV=<path to your env file>}"
mkdir -p "$here/logs"
for ((a = first; a <= last; a += per)); do
  b=$((a + per - 1)); [ $b -gt $last ] && b=$last
  qsub <<JOB
#!/bin/bash
#PBS -N rmc_${cfg}_${a}
#PBS -P ${HPC_PROJECT}
#PBS -l select=1:ncpus=48:mpiprocs=1
#PBS -l walltime=${wall}
#PBS -j oe
#PBS -o ${here}/logs/rmc_${cfg}_${a}-${b}.out
source ${HPC_ENV}
export OMP_NUM_THREADS=1
echo "host \$(hostname)  start \$(date)  ${cfg} ${a}-${b} npar ${npar}"
bash ${here}/../run_campaign.sh ${cfg} ${a} ${b} ${npar}
echo "end \$(date)"
JOB
  echo "submitted ${cfg} ${a}-${b}"
done
