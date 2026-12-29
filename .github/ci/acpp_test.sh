#!/bin/sh
# Run the tests of an AdaptiveCpp build on the host CPU and judge them against a ledger.
#
#   .github/ci/acpp_test.sh <build-dir> <report-dir> [<store>]
#
# <build-dir> is a tree acpp_compile.sh built (CUDA off, --acpp-targets=generic), so only the
# NETLIB instantiations exist and kernels run on AdaptiveCpp's OpenMP device, JIT-compiled at
# first launch. It covers `ctest -LE slow`; the verdict is compare_failures.py's, against
# tests/known-failures-acpp-cpu.txt. JOBS sets the tests run at once (default: nproc).
# With <store>, a file scripts/reachable_tests.py keeps between runs, only the tests whose
# reachable code has not passed before run; ALL_TESTS=1 runs all of them and still records.
set -eu

build=${1:?usage: acpp_test.sh <build-dir> <report-dir>}
report=${2:?usage: acpp_test.sh <build-dir> <report-dir>}
store=${3:-}
jobs=${JOBS:-$(nproc)}
src=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
rm -rf "$report/gtest-xml" "$report/appdb"
mkdir -p "$report/gtest-xml" "$report/appdb"
report=$(CDPATH= cd -- "$report" && pwd)

# Cases left out because they are too slow for this device:
#   StebzMatchesHostRoute, SteinMatchesHostRoute: 100 s and 300 s per scalar type.
# A <name>_heavy or route-pinned entry passes its own --gtest_filter, which wins over this one.
export GTEST_FILTER='-DeviceApiStebzStein/*.StebzMatchesHostRoute:DeviceApiStebzStein/*.SteinMatchesHostRoute'

# One OpenMP and BLAS thread per test: the tests themselves fill the cores. Level 1 is
# AdaptiveCpp's default (one module per kernel), pinned because level 0 crashes its JIT compiler
# on syev_blocked_tests. A fresh ACPP_APPDB_DIR keeps an earlier build's kernels out.
export ACPP_ADAPTIVITY_LEVEL=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

gtest=yes
if [ -n "$store" ]; then
    # shellcheck disable=SC2046
    python3 "$src/scripts/reachable_tests.py" select --build-dir "$build" --store "$store" \
        --plan "$report/plan.json" --label-exclude slow $([ "${ALL_TESTS:-0}" = 0 ] || echo --all)
    # shellcheck disable=SC2046
    set -- $(python3 -c 'import json, sys; p = json.load(open(sys.argv[1])); print(len(p["selected"]), p["ctest_i"], p["gtest"])' "$report/plan.json")
    [ "$1" != 0 ] || exit 0
    # Selected scripts alone write no googletest report, and compare_failures.py refuses an empty one.
    [ "$3" = True ] || gtest=""
    set -- -I "$2" -- --expected-tests "$1"
else
    set -- -LE slow -- --expected-tests-from "$build" --label-exclude slow --min-tests 240
fi

rc=0
GTEST_OUTPUT="xml:$report/gtest-xml/" ACPP_APPDB_DIR="$report/appdb" \
    ctest --test-dir "$build" "$1" "$2" -j "$jobs" --timeout 900 \
    --output-junit "$report/ctest-junit.xml" || rc=$?
echo "acpp_test: ctest exit $rc; the ledger decides"
[ -z "$store" ] || python3 "$src/scripts/reachable_tests.py" record --store "$store" \
    --plan "$report/plan.json" --junit "$report/ctest-junit.xml"

shift 3
[ -z "$gtest" ] || set -- "$@" --gtest-dir "$report/gtest-xml"
python3 "$src/.github/ci/compare_failures.py" \
    --junit "$report/ctest-junit.xml" \
    --known "$src/tests/known-failures-acpp-cpu.txt" "$@"
