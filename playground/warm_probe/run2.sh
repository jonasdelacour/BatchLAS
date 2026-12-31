#!/bin/bash
# TEMPORARY. run2.sh build LIBDIR CXX FLAGS... | run2.sh time LIBDIR   (the second one needs the GPU to itself)
set -e
cd "$(dirname "$0")"
what=$1 lib=$2
shift 2
if [ "$what" = build ]; then
  bash run.sh | tail -n 12
  "$@" -O3 -std=c++20 -I../../include -I../.. probe2.cc ../../src/ops/syev_warm/syev_warm.cc ../../src/ops/syev_warm/kernels/syev_warm_kernels.cc \
    -L"$lib" $(ls "$lib"/libbatchlas*.so) -Wl,-rpath,"$lib" -o probe2
else
  for f in polyene_C24 water27 Ala6 C60; do for d in 0.01 0; do ./probe2 data/${f}_$d.bin 512; done; done
  for f in water81 water162; do for d in 0.01 0; do ./probe2 data/${f}_$d.bin 128; done; done
fi
