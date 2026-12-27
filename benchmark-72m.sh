#!/usr/bin/env bash
# Run from Git Bash or WSL.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
case "$(uname -s)" in
  MINGW*|MSYS*)
    export MSYS2_ARG_CONV_EXCL='*'
    exec wsl.exe -d "${CATAN_WSL_DISTRO:-Ubuntu-24.04}" -u "${CATAN_WSL_USER:-root}" \
      --cd "$(cygpath -aw .)" -- env "CATAN_WSL_PYTHON=${CATAN_WSL_PYTHON:-/root/catan-gpu/bin/python}" \
      bash ./benchmark-72m.sh "$@"
    ;;
esac
out=runs/benchmarks/psro4_72M
mkdir -p "$out/engine"
exec 9>"$out/run.lock"
flock -n 9 || { echo "Benchmark already running." >&2; exit 1; }
export CATAN_BENCH_72M=1
export WSLENV="CATAN_BENCH_72M${WSLENV:+:$WSLENV}"
./venv/Scripts/python.exe -c 'from benchmarks.v3_engine import JOINT; assert JOINT'
if [[ ${1:-} == --check ]]; then
    bash -n benchmarks/v3_gpu.sh
    ./venv/Scripts/python.exe -c 'from benchmarks.v3_report import *; print(ROOT, fingerprint(AGENT)); print(len(gpu(True, ORIGINAL.parent,V3))+len(gpu(False, ORIGINAL.parent,V3))+len(external(ORIGINAL,V3)[0]), "original matchups verified")'
    exit 0
fi
bash benchmark-v3.sh 2>&1 | tee -a "$out/run.log"
