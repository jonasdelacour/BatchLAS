#!/bin/sh
# Create or reuse the virtual environment that the CUDA job's Python tests run in.
#
#   .github/ci/gpu_python_env.sh <dir>
#
# <dir> outlives the job, so the 7 GB are downloaded once. A change to python-gpu-requirements.txt
# or to the machine's python3 rebuilds it. It must hold nothing else: a rebuild deletes it.
set -eu

dir=${1:?usage: gpu_python_env.sh <dir>}
req=$(dirname "$0")/python-gpu-requirements.txt
want=$(python3 --version; cat "$req")

if [ "$(cat "$dir/installed.txt" 2>/dev/null)" != "$want" ]; then
    if [ -e "$dir" ] && [ ! -f "$dir/pyvenv.cfg" ]; then
        echo "gpu_python_env: $dir is not a virtual environment, so it stays"; exit 1
    fi
    rm -rf "$dir"
    free=$(df -Pk "$(dirname "$dir")" | awk 'NR == 2 { print int($4 / 1048576) }')
    [ "$free" -ge 30 ] || { echo "gpu_python_env: only $free GB free, need 30"; exit 1; }
    python3 -m venv "$dir"
    "$dir/bin/python" -m pip install -q --no-cache-dir -r "$req"
    printf '%s\n' "$want" > "$dir/installed.txt"
fi
"$dir/bin/python" --version
"$dir/bin/python" -m pip list 2>/dev/null | grep -E '^(numpy|torch|jax|cupy-cuda13x) '
du -sh "$dir"
