#!/bin/bash
# Slurm template for the laboratory campaigns (book Ch. 16, Track A).
# Uses the same environment as campaign/hpc: export HPC_ENV and HPC_PROJECT first.
#   sbatch --wckey=$HPC_PROJECT --export=ALL,KIND=sweep,OUT=$RMCDIR/theory_lab/sweep bitterroot_lab.slurm
#   sbatch --wckey=$HPC_PROJECT --export=ALL,KIND=mc,OUT=$RMCDIR/theory_lab/mc       bitterroot_lab.slurm
#SBATCH -J rmc_lab
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH -t 08:00:00
#SBATCH -o rmc_lab_%j.out
cd "$SLURM_SUBMIT_DIR"
: "${HPC_ENV:?export HPC_ENV=<path to your env file>}"
source "$HPC_ENV"
# A2 (mc) peaks near 8 GB per worker at the finest grid: 24 workers on a 245 GB node; A1 (sweep) is light
if [ "${KIND:-sweep}" = mc ]; then NPAR=${NPAR:-24}; else NPAR=${NPAR:-96}; fi
bash run_campaign.sh "${KIND:-sweep}" "${OUT:-$SLURM_SUBMIT_DIR/out_${KIND:-sweep}}" "$NPAR"
