#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Time the library on the CUDA workstation and compare with the previous run (docs/ci.md, "The
# performance check"). Builds select_pilot_benchmark in a persistent tree, times it on one idle GPU
# under the box-wide build lock, and writes timings and report.md to the output directory.
#
#   perf_check.sh OUTDIR [shapes=20] [seeds="3 4"] [ops=all]
#
# BATCHLAS_PERF_HISTORY   where finished runs are kept (default ~/.cache/batchlas-ci/perf)
# BATCHLAS_PERF_KEEP=1    keep this run there; the next one is compared with the newest kept run
# BATCHLAS_PERF_DIR       the build tree (default ~/.cache/batchlas-ci/build-perf)
set -euo pipefail

[ "$#" -ge 1 ] || { sed -n '3,12p' "$0" | sed 's/^# \{0,1\}//' >&2; exit 64; }
out=$1 shapes=${2:-20} seeds=${3:-3 4} ops=${4:-all}
history=${BATCHLAS_PERF_HISTORY:-$HOME/.cache/batchlas-ci/perf}
tree=${BATCHLAS_PERF_DIR:-$HOME/.cache/batchlas-ci/build-perf}
root=$(cd "$(dirname "$0")/../.." && pwd)
cd "$root"
mkdir -p "$out" "$history"

# Held from the build to the last timing: a gate beside the timings would spoil them.
lock=${BATCHLAS_BUILD_LOCK:-/tmp/batchlas-build.lock}
[ -e "$lock" ] || { : > "$lock" && chmod 666 "$lock"; }
exec 9<"$lock"
flock -n 9 || { echo "perf: waiting for $lock"; flock 9; }
{ printf 'pid %s user %s since %s running perf_check.sh\n' "$$" "$(id -un)" "$(date '+%F %T')" > "$lock.info"; } 2>/dev/null || true
export BATCHLAS_BUILD_LOCK_HELD=1

cxx=${BATCHLAS_GATE_CXX:-/opt/dpcpp-cuda/bin/clang++}
cmake --preset benchmarks -S . -B "$tree" -DCMAKE_CXX_COMPILER="$cxx" -DBATCHLAS_ENABLE_CUDA=ON \
    -DBATCHLAS_CPU_TARGET=none -DBATCHLAS_MONOLITHIC_LIBRARY=OFF > "$out/configure.log" 2>&1 \
    || { tail -n 40 "$out/configure.log"; exit 1; }
grep 'Using SYCL targets:.*nvidia_gpu_sm_89' "$out/configure.log" \
    || { echo "perf: configure did not select nvidia_gpu_sm_89" >&2; exit 1; }
scripts/b -B "$tree" select_pilot_benchmark
bench=$(find "$tree" -type f -name select_pilot_benchmark -perm -u+x | head -n 1)

# gpu_guard refuses a GPU that any other process has open, so take the one with the fewest.
gpu=$(for g in $(nvidia-smi --query-gpu=index --format=csv,noheader); do
    echo "$(nvidia-smi --id="$g" --query-compute-apps=pid --format=csv,noheader | grep -c '[0-9]') $g"
done | sort -n | head -n 1 | cut -d' ' -f2)
# An idle GPU clocks at 210 MHz: a run of a few seconds read 1.26x slower than a long one.
echo "perf: warming GPU $gpu up"
rc=0
benchmarks/gpu_guard.sh "$gpu" "$bench" 20 1 gemm,syev > /dev/null || rc=$?
if [ "$rc" = 4 ]; then  # other people use this machine too: no timing is not a failure
    echo "::warning title=Nothing was timed::Every GPU was in use. Run the workflow again later."
    echo "Nothing was timed: every GPU was in use." > "$out/report.md"
    exit 0
fi
[ "$rc" = 0 ] || exit "$rc"
# shellcheck disable=SC2086
for seed in $seeds; do
    benchmarks/gpu_guard.sh "$gpu" "$bench" "$shapes" "$seed" "$ops" > "$out/seed$seed.csv.part"
    mv "$out/seed$seed.csv.part" "$out/seed$seed.csv"
done

against=()
previous=$(find "$history" -mindepth 1 -maxdepth 1 -type d ! -name '*.part' | sort | tail -n 1)
if [ -n "$previous" ]; then
    echo "perf: comparing with $previous"
    against=(--against "$previous"/seed*.csv)
fi
python3 scripts/perf_watch.py "$out"/seed*.csv ${against[@]+"${against[@]}"} > "$out/report.md"
[ -z "$previous" ] || printf '\nPrevious run: %s\n' "$(basename "$previous")" >> "$out/report.md"

if [ "${BATCHLAS_PERF_KEEP:-0}" = 1 ]; then
    name=$(date -u +%Y%m%dT%H%M)-$(git rev-parse --short=8 HEAD)
    mkdir "$history/$name.part"
    cp "$out"/seed*.csv "$out/report.md" "$history/$name.part/"
    mv "$history/$name.part" "$history/$name"
fi
