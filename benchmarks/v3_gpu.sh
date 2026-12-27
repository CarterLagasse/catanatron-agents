#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/catanatron" JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false
out=runs/benchmarks/psro4_v3
candidate=runs/gpu/psro4_v3
if [[ ${CATAN_BENCH_72M:-0} == 1 ]]; then
    out=runs/benchmarks/psro4_72M
    candidate=runs/gpu/psro4_v3_joint/72M
fi
mkdir -p "$out"
for base in v2 v1; do
    args=(--v3 "$candidate" --baseline "$base" --out "$out/$base")
    for mode in finals cross; do
        if [[ $mode == finals ]]; then
            flags=(--finals --games 4096 --seed 25122027)
        else
            flags=(--games 1024 --seed 25122026)
        fi
        "${CATAN_WSL_PYTHON:-/root/catan-gpu/bin/python}" -u -m benchmarks.gpu "${args[@]}" "${flags[@]}" 2>&1 | tee -a "$out/gpu.log"
    done
done
