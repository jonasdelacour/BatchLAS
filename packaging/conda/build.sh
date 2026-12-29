#!/bin/sh
# SPDX-License-Identifier: MIT
set -eu
cmake --preset release -G Ninja \
    -DCMAKE_CXX_COMPILER="$PREFIX/bin/acpp" \
    -DBATCHLAS_SYCL_IMPL=ACPP \
    -DBATCHLAS_ENABLE_CUDA=ON \
    -DBATCHLAS_OPENBLAS_ROOT="$PREFIX" \
    -DBATCHLAS_BUILD_PYTHON=ON \
    -DPython_EXECUTABLE="$PREFIX/bin/python" \
    -DCMAKE_INSTALL_PREFIX="$PREFIX"
cmake --build --preset release --parallel "${CPU_COUNT:-4}"
cmake --install build-release
