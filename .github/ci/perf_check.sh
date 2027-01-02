#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Time the library on this machine's GPU and CPU and compare with the previous run (docs/ci.md, "The
# performance check"). Linux: CUDA through DPC++. macOS: Metal through AdaptiveCpp. Builds in a persistent
# tree, times under the box-wide build lock, and writes timings and report.md to the output directory.
#
#   perf_check.sh OUTDIR [shapes=20] [seeds="3 4"] [ops=all]
#
# BATCHLAS_PERF_DEVICES   default "gpu cpu"
# BATCHLAS_PERF_HISTORY   where finished runs are kept (default ~/.cache/batchlas-ci/perf)
# BATCHLAS_PERF_KEEP=1    keep this run there; the next one is compared with the newest kept run
# BATCHLAS_PERF_DIR       the build tree (default ~/.cache/batchlas-ci/build-perf)
set -euo pipefail

[ "$#" -ge 1 ] || { sed -n '3,13p' "$0" | sed 's/^# \{0,1\}//' >&2; exit 64; }
out=$1 shapes=${2:-20} seeds=${3:-3 4} ops=${4:-all}
devices=${BATCHLAS_PERF_DEVICES:-gpu cpu}
history=${BATCHLAS_PERF_HISTORY:-$HOME/.cache/batchlas-ci/perf}
tree=${BATCHLAS_PERF_DIR:-$HOME/.cache/batchlas-ci/build-perf}
root=$(cd "$(dirname "$0")/../.." && pwd)
cd "$root"
mkdir -p "$out" "$history"
os=$(uname -s)

# Held from the build to the last timing: a gate beside the timings would spoil them.
lock=${BATCHLAS_BUILD_LOCK:-/tmp/batchlas-build.lock}
[ -e "$lock" ] || { : > "$lock" && chmod 666 "$lock"; }
exec 9<"$lock"
echo "perf: waiting for $lock"
if command -v flock > /dev/null; then flock 9
else perl -MFcntl=:flock -e 'open(my $f, "<&=", 9) or exit 2; exit(flock($f, LOCK_EX) ? 0 : 1)'; fi  # macOS, as in scripts/b
{ printf 'pid %s user %s since %s running perf_check.sh\n' "$$" "$(id -un)" "$(date '+%F %T')" > "$lock.info"; } 2>/dev/null || true
export BATCHLAS_BUILD_LOCK_HELD=1 BATCHLAS_KEEP_TREE=1

if [ "$os" = Darwin ]; then
    configure=(--preset acpp-metal -DCMAKE_BUILD_TYPE=Release -DBATCHLAS_BUILD_BENCHMARKS=ON)
    want='Native SYCL GPU backend (Metal): TRUE'
else
    configure=(--preset benchmarks -DCMAKE_CXX_COMPILER="${BATCHLAS_GATE_CXX:-/opt/dpcpp-cuda/bin/clang++}"
        -DBATCHLAS_ENABLE_CUDA=ON -DBATCHLAS_CPU_TARGET=spir64_x86_64 -DBATCHLAS_MONOLITHIC_LIBRARY=OFF)
    want='Using SYCL targets:.*\(spir64.*nvidia_gpu_sm_89\|nvidia_gpu_sm_89.*spir64\)'
fi
cmake "${configure[@]}" -S . -B "$tree" > "$out/configure.log" 2>&1 || { tail -n 40 "$out/configure.log"; exit 1; }
grep "$want" "$out/configure.log" || { echo "perf: configure did not report '$want'" >&2; exit 1; }
targets=()
for d in $devices; do
    case $d in gpu) targets+=(select_pilot_benchmark)
        [ "$os" = Darwin ] || targets+=(device_api_benchmark) ;; cpu) targets+=(select_pilot_cpu_benchmark) ;;
        *) echo "perf: unknown device $d" >&2; exit 64 ;; esac
done
scripts/b -B "$tree" "${targets[@]}"
binary() { find "$tree" -type f -name "$1" -perm -u+x | head -n 1; }

# gpu_guard refuses a GPU that any other process has open, so take the one with the fewest.
free_gpu() {
    for g in $(nvidia-smi --query-gpu=index --format=csv,noheader); do
        echo "$(nvidia-smi --id="$g" --query-compute-apps=pid --format=csv,noheader | grep -c '[0-9]') $g"
    done | sort -n | head -n 1 | cut -d' ' -f2
}

: > "$out/report.md"
previous=$(find "$history" -mindepth 1 -maxdepth 1 -type d ! -name '*.part' | sort | tail -n 1)
for d in $devices; do
    if [ "$d" = cpu ]; then  # small batches: a CPU works through them for seconds, not milliseconds
        run=("$(binary select_pilot_cpu_benchmark)") args=(cpu 64)
        # One BLAS thread: OpenBLAS's own can stall when anything else runs here. Steadier, but slower than users see (gemm 2.5x).
        [ "$os" = Darwin ] || export ONEAPI_DEVICE_SELECTOR='opencl:cpu' OPENBLAS_NUM_THREADS=1
    elif [ "$os" = Darwin ]; then
        run=("$(binary select_pilot_benchmark)") args=(gpu)
    else
        run=(benchmarks/gpu_guard.sh "$(free_gpu)" "$(binary select_pilot_benchmark)") args=(gpu)
    fi
    # An idle GPU clocks at 210 MHz: a run of a few seconds read 1.26x slower than a long one.
    echo "perf: warming the $d up"
    rc=0
    "${run[@]}" 20 1 gemm,syev "${args[@]}" > /dev/null || rc=$?
    if [ "$rc" = 4 ] && [ "$d" = gpu ]; then  # other people use this machine too: no timing is not a failure
        echo "::warning title=The GPU was not timed::Every GPU was in use. Run the workflow again later."
        printf 'The GPU was not timed: every GPU was in use.\n\n' >> "$out/report.md"
        continue
    fi
    [ "$rc" = 0 ] || exit "$rc"
    for seed in $seeds; do
        "${run[@]}" "$shapes" "$seed" "$ops" "${args[@]}" > "$out/$d-seed$seed.csv.part"
        mv "$out/$d-seed$seed.csv.part" "$out/$d-seed$seed.csv"
    done
    against=()
    if [ -n "$previous" ] && ls "$previous/$d"-seed*.csv > /dev/null 2>&1; then
        echo "perf: comparing with $previous"
        against=(--against "$previous/$d"-seed*.csv)
    fi
    python3 scripts/perf_watch.py "$out/$d"-seed*.csv ${against[@]+"${against[@]}"} >> "$out/report.md"
    if [ "$d" = gpu ] && [ "$os" != Darwin ] && [ "$ops" = all ]; then
        "${run[@]/%*select_pilot_benchmark/$(binary device_api_benchmark)}" > "$out/device-api.csv"
        against_api=()
        [ ! -f "$previous/device-api.csv" ] || against_api=(--against "$previous/device-api.csv")
        python3 scripts/perf_watch.py --device-api "$out/device-api.csv" ${against_api[@]+"${against_api[@]}"} >> "$out/report.md"
    fi
    [ "${#against[@]}" = 0 ] || printf '\nPrevious run: %s\n\n' "$(basename "$previous")" >> "$out/report.md"
done

cat >> "$out/report.md" <<'END'

Not covered, for want of a machine: NVIDIA Blackwell, AMD and Intel GPUs. Not timed: double precision,
`gtsv` and the band solves.
END

if [ "${BATCHLAS_PERF_KEEP:-0}" = 1 ] && ls "$out"/*-seed*.csv > /dev/null 2>&1; then
    name=$(date -u +%Y%m%dT%H%M)-$(git rev-parse --short=8 HEAD)
    mkdir "$history/$name.part"
    cp "$out"/*-seed*.csv "$out/report.md" "$history/$name.part/"
    [ ! -f "$out/device-api.csv" ] || cp "$out/device-api.csv" "$history/$name.part/"
    mv "$history/$name.part" "$history/$name"
fi
