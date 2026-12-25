#!/bin/sh
# Run the tests of an AdaptiveCpp build on the host CPU and judge them against a ledger.
#
#   .github/ci/acpp_test.sh <build-dir> <report-dir>
#
# <build-dir> is a tree acpp_compile.sh built (CUDA off, --acpp-targets=generic), so only the
# NETLIB instantiations exist and kernels run on AdaptiveCpp's OpenMP device, JIT-compiled at
# first launch. It covers `ctest -LE slow`; the verdict is compare_failures.py's, against
# tests/known-failures-acpp-cpu.txt. JOBS sets the tests run at once (default: nproc).
set -eu

build=${1:?usage: acpp_test.sh <build-dir> <report-dir>}
report=${2:?usage: acpp_test.sh <build-dir> <report-dir>}
jobs=${JOBS:-$(nproc)}
src=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
rm -rf "$report/gtest-xml" "$report/appdb"
mkdir -p "$report/gtest-xml" "$report/appdb"
report=$(CDPATH= cd -- "$report" && pwd)

# Cases left out because the ledger can only excuse a case that ends.
#   OutOfOrderEighSvdGramOrderTheirLaunches: hangs. AdaptiveCpp's OpenMP backend destroys a
#     temporary queue on that queue's own worker thread, which then waits for itself.
#   StebzMatchesHostRoute, SteinMatchesHostRoute: 100 s and 300 s per scalar type.
# A <name>_heavy or route-pinned entry passes its own --gtest_filter, which wins over this one.
export GTEST_FILTER='-LinalgWrappers.OutOfOrderEighSvdGramOrderTheirLaunches:DeviceApiStebzStein/*.StebzMatchesHostRoute:DeviceApiStebzStein/*.SteinMatchesHostRoute'

# One OpenMP and BLAS thread per test: the tests themselves fill the cores. Level 1 is
# AdaptiveCpp's default (one module per kernel), pinned because level 0 crashes its JIT compiler
# on syev_blocked_tests. A fresh ACPP_APPDB_DIR keeps an earlier build's kernels out.
rc=0
GTEST_OUTPUT="xml:$report/gtest-xml/" ACPP_APPDB_DIR="$report/appdb" ACPP_ADAPTIVITY_LEVEL=1 \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    ctest --test-dir "$build" -LE slow -j "$jobs" --timeout 900 \
    --output-junit "$report/ctest-junit.xml" || rc=$?
echo "acpp_test: ctest exit $rc; the ledger decides"

python3 "$src/.github/ci/compare_failures.py" \
    --junit "$report/ctest-junit.xml" --gtest-dir "$report/gtest-xml" \
    --known "$src/tests/known-failures-acpp-cpu.txt" \
    --expected-tests-from "$build" --label-exclude slow --min-tests 240
