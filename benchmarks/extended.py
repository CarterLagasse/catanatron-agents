"""Extended four-player comparison. Run with python -u -m benchmarks.extended."""
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import joint
from .v3_engine import JOBS

OUT = Path("runs/benchmarks/extended")
MODELS = {"v3": "runs/gpu/psro4_v3", "72M": joint.CANDIDATES["72M"]}


def run(job):
    name, model = job
    if name == "jsettlers":
        joint.robots(OUT / "robots", 1000, MODELS)
        return
    folder = OUT / model / name
    folder.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, "-u", "-m", "benchmarks", "four",
        "--agent", f"JAX:{MODELS[model]}:1", "--vs", JOBS[name][1],
        "--games", "400", "--seed", "27122026", "--out", str(folder / "games"),
    ]
    print("Starting", folder)
    with (folder / "run.log").open("w") as log:
        subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT)
    print("Completed", folder)


if __name__ == "__main__":
    os.environ.update(JAX_PLATFORMS="cpu", OMP_NUM_THREADS="1",
                      OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    jobs = [(name, model) for name in ("alphabeta", "smart", "mixed", "value")
            for model in MODELS]
    jobs.insert(4, ("jsettlers", None))
    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(run, jobs))
    print("All 5200 games complete")
