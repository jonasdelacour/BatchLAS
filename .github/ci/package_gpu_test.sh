#!/bin/bash
# Install the packed nightly in a fresh environment and run python/tests on an NVIDIA GPU.
#
#   .github/ci/package_gpu_test.sh <batchlas-nightly-linux-64.tar> <empty scratch dir>
#
# Needs `micromamba` on PATH. Everything, kernel cache included, stays in the scratch dir, which
# the caller removes. Holds the box's build lock (docs/ci.md, "Sharing the box").
set -euo pipefail

tar=$(realpath "${1:?usage: package_gpu_test.sh <tar> <scratch dir>}")
work=$(realpath "${2:?usage: package_gpu_test.sh <tar> <scratch dir>}")
tests=$(realpath "$(dirname "$0")/../../python/tests")
export MAMBA_ROOT_PREFIX="$work/mamba" ACPP_APPDB_DIR="$work/kernels" PYTHONNOUSERSITE=1
unset LD_LIBRARY_PATH PYTHONPATH  # the package has to bring its own libraries

cd "$work"
tar -xf "$tar"
micromamba create --no-rc -y -q -n test -c "$work/batchlas-nightly" -c conda-forge batchlas pytest scipy
run() { micromamba run -n test "$@"; }

exec 9< /tmp/batchlas-build.lock
flock -w "${LOCK_WAIT_S:-7200}" 9 || { echo "package_gpu_test: the machine stayed in use"; exit 1; }
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES
CUDA_VISIBLE_DEVICES=$(nvidia-smi --query-gpu=memory.used,index --format=csv,noheader,nounits | sort -n | head -n 1 | sed 's/.*, *//')
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader -i "$CUDA_VISIBLE_DEVICES"

# Without a GPU the tests would pass on the CPU, so this line decides that one is used.
run python -m batchlas | tee check.txt
grep -q '^  gpu:0: .*: works$' check.txt || { echo "package_gpu_test: the package did not use the GPU"; exit 1; }
# rules: some tests compare results bit by bit, which a change of kernel between two calls breaks.
BATCHLAS_SELECT=rules run python -m pytest -q -p no:cacheprovider "$tests"
