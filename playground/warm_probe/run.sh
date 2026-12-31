#!/bin/bash
# TEMPORARY. run.sh CLANGXX INCLUDE_DIRS_AND_FLAGS LIBDIR ; needs python3 -m venv and gcc. See the thread's instructions.
set -e
cd "$(dirname "$0")"
[ -d venv ] || { python3 -m venv venv; venv/bin/pip -q install tblite numpy scipy; }
gcc -shared -fPIC -O2 hook.c -o hook.so -ldl
export REAL_LAPACK=$(ls $PWD/venv/lib/python3*/site-packages/tblite.libs/liblapack*) OMP_NUM_THREADS=4
mkdir -p data
for g in C60 water27 Ala6 polyene_C24 water81 water162; do for d in 0 0.01; do
  GVDUMP=$PWD/data/tmp_${g}_${d}_x LD_PRELOAD=$PWD/hook.so venv/bin/python make_data.py geo/$g.xyz data/${g}_$d.bin $d
done; done
