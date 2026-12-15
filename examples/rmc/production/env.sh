# Environment of every RMC run. Edit ROOT (work area), XS (cross-section library without
# inelastic scattering, runs/make_noinel.py) and INSTALL (OpenMC install prefix).
export ROOT=${ROOT:-/home/claude/vwork}
export REPO=${REPO:-/home/claude/ommc}
export INSTALL=${INSTALL:-/home/claude/install}
export XS=${XS:-/home/claude/xs_noinel/cross_sections.xml}
export HDF5_USE_FILE_LOCKING=FALSE OMP_NUM_THREADS=1
export OPENMC_CROSS_SECTIONS=$XS
export PYTHONPATH=$REPO:$REPO/examples/rmc   # the repo first, so its openmc package and libopenmc.so are used
export PATH=$INSTALL/bin:$PATH
export LD_LIBRARY_PATH=$INSTALL/lib:$LD_LIBRARY_PATH
# heap fragmentation otherwise grows the resident memory by ~50 MB per generation
export MALLOC_ARENA_MAX=1 MALLOC_MMAP_THRESHOLD_=131072 MALLOC_TRIM_THRESHOLD_=131072
