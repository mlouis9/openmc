#!/bin/bash
# Slurm template for the laboratory campaigns (book Ch. 16, Track A).
# Uses the same environment as campaign/hpc: export HPC_ENV and HPC_PROJECT first.
#   sbatch --wckey=$HPC_PROJECT --export=ALL,KIND=sweep,OUT=$RMCDIR/theory_lab/sweep bitterroot_lab.slurm
#   sbatch --wckey=$HPC_PROJECT --export=ALL,KIND=mc,OUT=$RMCDIR/theory_lab/mc       bitterroot_lab.slurm
#SBATCH -J rmc_lab
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=224
#SBATCH -t 08:00:00
#SBATCH -o rmc_lab_%j.out
cd "$SLURM_SUBMIT_DIR"
: "${HPC_ENV:?export HPC_ENV=<path to your env file>}"
source "$HPC_ENV"
NPAR=${NPAR:-96}   # A2 needs ~2 GB per worker; 96 workers fit the 245 GB general nodes
bash run_campaign.sh "${KIND:-sweep}" "${OUT:-$SLURM_SUBMIT_DIR/out_${KIND:-sweep}}" "$NPAR"
