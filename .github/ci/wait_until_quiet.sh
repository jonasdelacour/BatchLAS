#!/usr/bin/env bash
# Hold the nightly full run back until nobody else is using the self-hosted machine.
#
#   .github/ci/wait_until_quiet.sh <marker>
#
# <marker> holds the commit of the last full run that passed. Prints one word: `run`, `unchanged`
# (HEAD is that commit) or `busy` (no quiet moment within QUIET_WAIT_MIN minutes, default 120).
# Quiet, twice a minute apart: the build lock is free, no GPU is above BATCHLAS_GPU_BUSY_UTIL % or
# holds more than BATCHLAS_GPU_BUSY_MEM_MB of compute memory (scripts/ctest_gpus.sh's knobs), and
# at most an eighth of the cores are busy. The wait keeps the runner, so it is bounded.
set -euo pipefail
marker=${1:?usage: wait_until_quiet.sh <marker>}
lock=${BATCHLAS_BUILD_LOCK:-/tmp/batchlas-build.lock}
cores=$(getconf _NPROCESSORS_ONLN)
limit=$(( cores / 8 > 1 ? cores / 8 : 1 ))
step=${QUIET_STEP_S:-60}
end=$(( $(date +%s) + ${QUIET_WAIT_MIN:-120} * 60 ))

if [ "$(cat "$marker" 2>/dev/null)" = "$(git rev-parse HEAD)" ]; then echo unchanged; exit 0; fi

busy_cores() {
    local -a a b
    read -r -a a < /proc/stat; sleep "${QUIET_SAMPLE_S:-5}"; read -r -a b < /proc/stat
    local i total=0 idle=$(( b[4] + b[5] - a[4] - a[5] ))
    for i in 1 2 3 4 5 6 7 8; do total=$(( total + b[i] - a[i] )); done
    echo $(( total > 0 ? (cores * (total - idle) + total / 2) / total : 0 ))
}

in_use() {
    if [ -e "$lock" ] && ! flock -n "$lock" true; then echo "the build lock is held"; return; fi
    local gpu
    gpu=$({ nvidia-smi --query-compute-apps=used_memory --format=csv,noheader,nounits |
                awk -v m="${BATCHLAS_GPU_BUSY_MEM_MB:-4096}" '$1 > m { print "a process holds " $1 " MiB of GPU memory"; exit }'
            nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits |
                awk -v u="${BATCHLAS_GPU_BUSY_UTIL:-30}" '$1 > u { print "a GPU is at " $1 "%"; exit }'; } | head -n 1)
    if [ -n "$gpu" ]; then echo "$gpu"; return; fi
    local n; n=$(busy_cores)
    [ "$n" -le "$limit" ] || echo "$n of $cores cores are busy"
}

quiet=0; last=""
while :; do
    why=$(in_use)
    if [ -z "$why" ]; then
        quiet=$(( quiet + 1 ))
        if [ "$quiet" -ge 2 ]; then echo run; exit 0; fi
    else
        quiet=0
        [ "$why" = "$last" ] || echo "waiting: $why" >&2
        last=$why
    fi
    if [ "$(date +%s)" -ge "$end" ]; then echo busy; exit 0; fi
    sleep "$step"
done
