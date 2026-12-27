#!/usr/bin/env bash
# Run from WSL with Windows interop enabled.
set -euo pipefail
cd "$(dirname "$0")"
python=./venv/Scripts/python.exe
"$python" -m benchmarks.v3_engine &
engine=$!
status=0
bash benchmarks/v3_gpu.sh || status=$?
wait "$engine" || status=$?
if ((status)); then exit "$status"; fi
"$python" -m benchmarks.v3_report
