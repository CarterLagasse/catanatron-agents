"""Run v3 against four-player opponents using Windows Python from the repo root."""

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys

ORIGINAL = Path("runs/benchmarks/psro4_v3/engine")
V3 = "JAX:runs/gpu/psro4_v3:1"
JOINT = os.getenv("CATAN_BENCH_72M") == "1"
OUT = Path("runs/benchmarks/psro4_72M/engine") if JOINT else ORIGINAL
AGENT = "JAX:runs/gpu/psro4_v3_joint/72M:1" if JOINT else V3
JOBS = {
    "jsettlers": (300, None),
    "value": (100, "F"),
    "mixed": (24, "GRIP+F+AB:2"),
    "smart": (8, "SMART:1000+F+W"),
    "alphabeta": (32, "AB:2"),
}


def run(name):
    games, table = JOBS[name]
    folder = OUT / name
    folder.mkdir(exist_ok=True, parents=True)
    if table:
        args = [
            "benchmarks",
            "four",
            "--agent",
            AGENT,
            "--vs",
            table,
            "--out",
            str(folder),
            "--seed",
            "25122026",
            "--games",
            str(games),
        ]
    else:
        if (folder / "complete").exists():
            return 0
        args = [
            "benchmarks.jsettlers",
            "--player",
            AGENT,
            "--num",
            str(games),
            "--parallel",
            "4",
            "--port",
            "8893",
            "--check-tracking",
            "--log-dir",
            str(folder),
        ]
    log = OUT / f"{name}.log"
    print("Starting", name, log, flush=True)
    with log.open("w") as stream:
        code = subprocess.call(
            [sys.executable, "-u", "-m", *args], stdout=stream, stderr=subprocess.STDOUT
        )
    if not table and not code:
        if f"game {games}/{games}" not in log.read_text(errors="replace"):
            return 1
        (folder / "complete").touch()
    print(name, "exit", code, flush=True)
    return code


if __name__ == "__main__":
    os.environ.update(
        JAX_PLATFORMS="cpu",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    with ThreadPoolExecutor(max_workers=3) as pool:
        codes = list(pool.map(run, sys.argv[1:] or JOBS))
    sys.exit(int(any(codes)))
