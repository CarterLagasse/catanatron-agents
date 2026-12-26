#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
python="${CATAN_WSL_PYTHON:-/root/catan-gpu/bin/python}"
export PYTHONPATH="$PWD/catanatron"
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false
case "${1:-}" in
  --check)
    "$python" - <<'PY'
from pathlib import Path
import jax
from catanatron.jax_rl import recipes
name = "psro4-v3"
errors = recipes.check(name)
for stage in recipes.RECIPES[name][1]:
    errors.extend(f"Missing {p}" for p in stage.needs if not Path(p).is_file())
if errors:
    raise SystemExit("\n".join(errors))
print("Ready:", jax.devices("gpu")[0].device_kind)
PY
    ;;
  "") exec "$python" -m catanatron.jax_rl.recipes run psro4-v3 ;;
  *) echo "Usage: bash train-v3.sh [--check]" >&2; exit 2 ;;
esac
