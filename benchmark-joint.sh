#!/usr/bin/env bash
# Run from Git Bash or WSL. Use --smoke for a small isolated test.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
case "$(uname -s)" in
  MINGW*|MSYS*)
    export MSYS2_ARG_CONV_EXCL='*'
    exec wsl.exe -d "${CATAN_WSL_DISTRO:-Ubuntu-24.04}" -u "${CATAN_WSL_USER:-root}" \
      --cd "$(cygpath -aw .)" -- env "CATAN_WSL_PYTHON=${CATAN_WSL_PYTHON:-/root/catan-gpu/bin/python}" \
      bash ./benchmark-joint.sh "$@"
    ;;
esac
out=runs/benchmarks/joint
if [[ $# == 1 && $1 == --smoke ]]; then
    out+=-smoke
elif [[ $# != 0 ]]; then
    echo "Usage: bash benchmark-joint.sh [--smoke]" >&2
    exit 2
fi
mkdir -p "$out"
exec 9>"$out/run.lock"
flock -n 9 || { echo "Benchmark already running." >&2; exit 1; }
export PYTHONPATH=catanatron
cpu=./venv/Scripts/python.exe
gpu="${CATAN_WSL_PYTHON:-/root/catan-gpu/bin/python}"
[[ -x "$cpu" && -x "$gpu" ]] || { echo "Missing Windows or CUDA Python." >&2; exit 1; }
echo "Results in $out"
"$cpu" -u -m benchmarks.joint robots "$@" > >(tee -a "$out/robots.log") 2>&1 &
robots=$!
status=0
JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false \
    "$gpu" -u -m benchmarks.joint gpu "$@" 2>&1 | tee -a "$out/gpu.log" || status=1
wait "$robots" || status=1
if ((status)); then
    echo "Incomplete. Check logs in $out and rerun to resume." >&2
    exit 1
fi
"$cpu" -m benchmarks.joint report "$@"
