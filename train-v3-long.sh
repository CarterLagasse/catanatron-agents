#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
case "$(uname -s)" in
  MINGW*|MSYS*)
    # Git Bash rewrites Linux paths unless argument conversion is disabled.
    export MSYS2_ARG_CONV_EXCL='*'
    exec wsl.exe -d "${CATAN_WSL_DISTRO:-Ubuntu-24.04}" -u "${CATAN_WSL_USER:-root}" \
      --cd "$(cygpath -aw .)" -- env "CATAN_WSL_PYTHON=${CATAN_WSL_PYTHON:-/root/catan-gpu/bin/python}" \
      bash ./train-v3-long.sh "$@"
    ;;
esac
export PYTHONPATH="$PWD/catanatron"
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false
python="${CATAN_WSL_PYTHON:-/root/catan-gpu/bin/python}"
mkdir -p runs/gpu
exec 9>runs/gpu/psro4_v3_joint.lock
flock -n 9 || { echo "Joint training is already running." >&2; exit 1; }
"$python" -u -m catanatron.jax_rl.joint "$@" 2>&1 | tee -a runs/gpu/psro4_v3_joint.log
