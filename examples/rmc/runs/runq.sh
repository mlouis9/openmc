#!/bin/sh
# usage: runq.sh NAME SEED0 COUNT VARIANT_ENV -- stage8 args...
# one replica per file bandruns/r1/NAME_i.json; existing files are skipped
NAME=$1; SEED0=$2; COUNT=$3; VENV=$4; shift 5
export HDF5_USE_FILE_LOCKING=FALSE OPENMC_CROSS_SECTIONS=${XS:-/home/claude/xsrepo/h5_files/cross_sections.xml} PYTHONPATH=/home/claude/ommc/examples/rmc
cd /home/claude/vwork
i=0
while [ $i -lt $COUNT ]; do
  OUT=/home/claude/vwork/bandruns/r1/${NAME}_$i.json
  if [ ! -s $OUT ]; then
    env RMC_BAND_VARIANT=$VENV python /home/claude/ommc/examples/rmc/stage8.py "$@" --replicas 1 --seed-base $((SEED0 + i)) --run-name ${NAME}_q --out $OUT.tmp > bandruns/r1/${NAME}_$i.log 2>&1 && mv $OUT.tmp $OUT
  fi
  i=$((i+1))
done
