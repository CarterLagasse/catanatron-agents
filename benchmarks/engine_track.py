"""Companion CPU track. Run from repo root alongside python -m benchmarks.gpu."""

import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE = Path("runs/benchmarks/dec24/engine")
HARD = "JAX:agents/psro-hard:1"
FOUR = "JAX:runs/gpu/psro4_v2:1"
SB3 = "PPO:ppo_agents/ppo_self_ab_50_50.zip:vector:BASE:1"
JOBS = [
    ("grip", "four", 12, FOUR, "GRIP+F+AB:2"),
    ("legacy", "sb3", 40, SB3, HARD),
    ("ab", "duel", 100, HARD, "AB:2"),
    ("value", "duel", 100, HARD, "F"),
    ("hex-gpt", "duel", 16, HARD, "HM:gpt"),
    ("hex-mistral", "duel", 16, HARD, "HM:mistral"),
    ("hex-claude", "duel", 12, HARD, "HM:claude"),
    ("smart", "four", 4, FOUR, "SMART:1000+F+W"),
    ("legacy-bots", "sb3", 32, None, None),
    ("four-value", "four", 80, FOUR, "F"),
]


def match(job):
    name, suite, games, agent, opponent = job
    cmd = [
        sys.executable,
        "-m",
        "benchmarks",
        suite,
        "--out",
        str(BASE / name),
        "--seed",
        "24122026",
        "--games",
        str(games),
    ]
    if agent:
        cmd.extend(["--agent", agent, "--vs", opponent])
    env = dict(
        os.environ,
        JAX_PLATFORMS="cpu",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        PYTHONUNBUFFERED="1",
    )
    with (BASE / (name + ".log")).open("a") as log:
        result = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
    print(name, result.returncode, flush=True)
    return result.returncode


if __name__ == "__main__":
    BASE.mkdir(exist_ok=True, parents=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(match, JOBS))
    sys.exit(int(any(results)))
