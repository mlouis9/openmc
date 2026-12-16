# Copy to ~/rmc_hpc_env.sh, edit, and export HPC_ENV=~/rmc_hpc_env.sh before submitting.
# It must give the compute node the same Python and libraries the build used. A site python
# module (e.g. spack python-venv) can shadow conda's python even when the prompt shows (rmc):
# unload it here and check with `which python`.
module unload python-venv python 2>/dev/null
source ~/miniforge3/etc/profile.d/conda.sh     # or: module load miniforge / your conda module
conda activate rmc
export PATH=$CONDA_PREFIX/bin:$PATH
export PYTHONNOUSERSITE=1                      # ignore ~/.local site-packages
export PYTHON=$CONDA_PREFIX/bin/python
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH   # the conda HDF5 that libopenmc links
hash -r
