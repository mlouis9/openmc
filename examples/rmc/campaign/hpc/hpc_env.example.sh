# Copy to ~/rmc_hpc_env.sh, edit, and export HPC_ENV=~/rmc_hpc_env.sh before submitting.
# It must give the compute node the same Python and libraries the build used.
source ~/miniforge3/etc/profile.d/conda.sh     # or: module load miniforge / your conda module
conda activate rmc
export PYTHON=$(command -v python)
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH   # the conda HDF5 that libopenmc links
