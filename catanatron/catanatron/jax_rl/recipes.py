"""Ready-made training plans. A recipe is a list of stages, such as training on the
GPU and then measuring in the engine on the CPU. Stages run in order, each with its
own log, are retried if they crash, and pick up where they stopped when rerun.

    python -m catanatron.jax_rl.recipes list
    python -m catanatron.jax_rl.recipes show psro4-v3      # print the commands
    python -m catanatron.jax_rl.recipes check                 # validate every recipe
    python -m catanatron.jax_rl.recipes run psro4-v3       # train and measure
    python -m catanatron.jax_rl.recipes run psro4-skills --from engine

Nothing trains until `run`. PSRO_AND_SKILLS.md explains what each recipe tests.

GPU stages: on Windows they run in WSL, where JAX can use the GPU. Set
CATAN_WSL_DISTRO (default Ubuntu-24.04), CATAN_WSL_USER (root) and CATAN_WSL_PYTHON
(/root/catan-gpu/bin/python) to match your setup. On Linux they run with this
Python. CPU stages run with this Python and JAX_PLATFORMS=cpu.

Logs go to runs/recipes/<recipe>/. Keep the machine plugged in with the lid open:
Windows can't sleep while a recipe runs, but closing the lid still suspends it.
"""

import argparse
import ctypes
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RETRIES = 3
SKILLS_4P = "balanced,expand,cities,roads,army,devcards,ports"
V3 = "agents/psro-v3"
EVAL_4P = ["--num-players", "4", "--workers", "8", "--vs", "F=1000", "--vs", "AB:2=300"]
PPO = "catanatron.jax_rl.ppo"
PSRO = "catanatron.jax_rl.psro"
SKILLS = "catanatron.jax_rl.skills"
TOURNAMENT = "catanatron.jax_rl.tournament"
JSETTLERS = "catanatron.sota.jsettlers"


@dataclass(frozen=True)
class Stage:
    name: str
    device: str  # "gpu" or "cpu"
    module: str  # run with python -m
    args: list
    # Add --resume once this file exists (PPO can't resume a run that never saved).
    resume_when: str = None
    # Files an earlier recipe must have made, checked before the stage starts.
    needs: list = field(default_factory=list)

    def argv(self):
        args = list(self.args)
        if self.resume_when and (ROOT / self.resume_when).exists():
            args.append("--resume")
        return ["-m", self.module, *args]


def _jsettlers(player, log_dir, games=300):
    return Stage(
        "jsettlers",
        "cpu",
        JSETTLERS,
        [
            f"--player=JAX:{player}",
            f"--num={games}",
            "--parallel=4",
            "--port=8893",
            "--check-tracking",
            f"--log-dir={log_dir}",
        ],
    )


# Flags stay in name/value pairs, which is easier to read than black's layout.
# fmt: off
RECIPES = {
    "psro4-v3": (
        "Four-player v3, warm started from v2 with historical and heuristic opponents.",
        [
            Stage(
                "train", "gpu", PSRO,
                [
                    "--run-dir", "runs/gpu/psro4_v3", "--num-players", "4",
                    "--hidden", "48", "--rounds", "3", "--num-envs", "256",
                    "--rollout-ticks", "128", "--iterations", "12",
                    "--first-response-timesteps", "24000000",
                    "--response-timesteps", "24000000",
                    "--eval-envs", "512", "--meta-batches", "8",
                    "--scripted-population", "heuristic",
                    "--init-from", f"{V3}/init.npz",
                    "--seed-member", f"v1={V3}/v1.npz",
                    "--seed-member", f"v2_09={V3}/v2_09.npz",
                    "--seed", "12", "--resume",
                ],
                needs=[f"{V3}/init.npz", f"{V3}/v1.npz", f"{V3}/v2_09.npz"],
            ),
        ],
    ),
    "skills-4p": (
        "One 4-player network with seven skills (skills.py), warm started from v2 so "
        "every skill starts as v2 and drifts toward its style. Then each skill's "
        "behaviour in the simulator, and its strength against F in the engine.",
        [
            Stage(
                "train",
                "gpu",
                PPO,
                [
                    "--run-dir", "runs/gpu/skills4", "--num-players", "4",
                    "--skills", SKILLS_4P, "--style-scale", "0.25",
                    "--init-from", f"{V3}/init.npz", "--timesteps", "100000000",
                    "--learning-rate", "5e-4", "--eval-every", "100", "--seed", "7",
                ],
                resume_when="runs/gpu/skills4/latest.npz",
                needs=[f"{V3}/init.npz"],
            ),
            Stage(
                "report",
                "cpu",
                SKILLS,
                ["report", "runs/gpu/skills4/latest.npz", "--envs", "512"],
            ),
            Stage(
                "engine",
                "cpu",
                TOURNAMENT,
                [
                    "--run-dir", "runs/gpu/skills4_eval", "--seed", "510000",
                    *[
                        arg
                        for skill in SKILLS_4P.split(",")
                        for arg in (
                            "--agent",
                            f"{skill}=runs/gpu/skills4/latest.npz@{skill}:1",
                        )
                    ],
                    "--num-players", "4", "--workers", "8", "--vs", "F=400",
                ],
            ),
        ],
    ),
    "psro4-skills": (
        "4-player PSRO on top of skills-4p: every skill joins the population, and "
        "responses cycle through the skills' styles so the population stays diverse. "
        "Run skills-4p first.",
        [
            Stage(
                "train",
                "gpu",
                PSRO,
                [
                    "--run-dir", "runs/gpu/psro4_skills", "--num-players", "4",
                    "--iterations", "14", "--first-response-timesteps", "24000000",
                    "--response-timesteps", "24000000", "--eval-envs", "1024",
                    "--scripted-population", "heuristic",
                    "--init-from", "runs/gpu/skills4/latest.npz",
                    "--seed-skills", "runs/gpu/skills4/latest.npz",
                    "--seed-member", f"v2={V3}/init.npz",
                    "--response-skills", "cycle", "--style-scale", "0.1",
                    "--patience", "7", "--max-members", "12", "--seed", "8",
                    "--resume",
                ],
                needs=["runs/gpu/skills4/latest.npz", f"{V3}/init.npz"],
            ),
            Stage(
                "engine",
                "cpu",
                TOURNAMENT,
                [
                    "--run-dir", "runs/gpu/psro4_skills_eval", "--seed", "520000",
                    "--agent", "skills-psro=runs/gpu/psro4_skills:1",
                    "--agent", f"v3={V3}:1", *EVAL_4P,
                ],
            ),
            _jsettlers("runs/gpu/psro4_skills:1", "runs/gpu/psro4_skills_jsettlers"),
        ],
    ),
    "psro-1v1-retrain": (
        "The site's 1v1 agents were trained under the old rules. This retrains the "
        "Hard PSRO agent under the corrected ones, warm started from it, with the "
        "rating-based stop. Compare with the old agent before shipping it to agents/.",
        [
            Stage(
                "train",
                "gpu",
                PSRO,
                [
                    "--run-dir", "runs/gpu/psro_v2", "--iterations", "12",
                    "--first-response-timesteps", "16000000",
                    "--response-timesteps", "16000000", "--eval-envs", "1024",
                    "--init-from", "runs/gpu/psro/br_11.npz", "--patience", "4",
                    "--max-members", "8", "--seed", "10", "--resume",
                ],
                needs=["runs/gpu/psro/br_11.npz"],
            ),
            Stage(
                "engine",
                "cpu",
                TOURNAMENT,
                [
                    "--run-dir", "runs/gpu/psro_v2_eval", "--seed", "540000",
                    "--agent", "psro-v2=runs/gpu/psro_v2:1",
                    "--agent", "psro-v1=runs/gpu/psro:1",
                    "--workers", "8", "--vs", "F=2000", "--vs", "AB:2=500",
                ],
            ),
        ],
    ),
}
# fmt: on


def _wsl_path(path):
    """C:\\Users\\x -> /mnt/c/Users/x"""
    path = Path(path).resolve()
    drive = path.drive.rstrip(":").lower()
    return f"/mnt/{drive}" + path.as_posix()[len(path.drive) :]


def command(stage):
    """(argv, env) to run a stage from the repository root."""
    argv = stage.argv()
    package = ROOT / "catanatron"
    env = {**os.environ, "PYTHONPATH": str(package), "PYTHONUNBUFFERED": "1"}
    if stage.device == "cpu":
        env["JAX_PLATFORMS"] = "cpu"
        return [sys.executable, *argv], env
    if sys.platform != "win32":
        env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
        if stage.module == PSRO:
            env["JAX_PLATFORMS"] = "cuda"
        return [sys.executable, *argv], env
    repo = _wsl_path(ROOT)
    python = os.environ.get("CATAN_WSL_PYTHON", "/root/catan-gpu/bin/python")
    quoted = " ".join(f"'{a}'" for a in argv)
    backend = "JAX_PLATFORMS=cuda " if stage.module == PSRO else ""
    script = (
        f"export {backend}PYTHONPATH={repo}/catanatron XLA_PYTHON_CLIENT_PREALLOCATE=false "
        f"PYTHONUNBUFFERED=1; cd {repo}; exec {python} {quoted}"
    )
    distro = os.environ.get("CATAN_WSL_DISTRO", "Ubuntu-24.04")
    user = os.environ.get("CATAN_WSL_USER", "root")
    return ["wsl.exe", "-d", distro, "-u", user, "-e", "bash", "-c", script], env


def check(name=None):
    """Parses every training stage's arguments with its real parser, so a recipe
    with a typo fails here and not hours into a run. Returns the problems found."""
    from catanatron.jax_rl import ppo, psro

    parsers = {PPO: ppo.build_parser, PSRO: psro.build_parser}
    problems = []
    for recipe, (_, stages) in RECIPES.items():
        if name and recipe != name:
            continue
        for stage in stages:
            if stage.module in parsers:
                try:
                    parsers[stage.module]().parse_args(stage.argv()[2:])
                except SystemExit:
                    problems.append(f"{recipe}/{stage.name}: bad arguments")
    return problems


def run(name, start=None):
    description, stages = RECIPES[name]
    names = [s.name for s in stages]
    if start is not None:
        stages = stages[names.index(start) :]
    log_dir = ROOT / "runs" / "recipes" / name
    log_dir.mkdir(parents=True, exist_ok=True)
    pipeline = log_dir / "pipeline.log"

    def say(message):
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}"
        with pipeline.open("a") as f:
            f.write(line + "\n")
        print(line, flush=True)

    if sys.platform == "win32":
        # ES_CONTINUOUS | ES_SYSTEM_REQUIRED: no idle sleep while this process lives.
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    say(f"{name}: {description}")
    for stage in stages:
        missing = [p for p in stage.needs if not (ROOT / p).exists()]
        if missing:
            raise SystemExit(f"{stage.name} needs {', '.join(missing)}")
        for attempt in range(1, RETRIES + 1):
            argv, env = command(stage)
            say(f"{stage.name}: start (attempt {attempt}): {' '.join(stage.argv())}")
            with (log_dir / f"{stage.name}.log").open("a") as log:
                code = subprocess.call(
                    argv, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env=env
                )
            if code == 0:
                say(f"{stage.name}: done")
                break
            say(f"{stage.name}: exited with {code}")
        else:
            raise SystemExit(
                f"{stage.name} failed {RETRIES} times; see {log_dir / stage.name}.log"
            )
    say("ALL_DONE")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="the recipes and what they test")
    show = sub.add_parser("show", help="print a recipe's commands without running")
    show.add_argument("recipe", choices=sorted(RECIPES))
    sub.add_parser("check", help="validate every recipe's training arguments")
    go = sub.add_parser("run", help="run a recipe's stages")
    go.add_argument("recipe", choices=sorted(RECIPES))
    go.add_argument("--from", dest="start", help="skip the stages before this one")
    args = parser.parse_args(argv)

    if args.command == "list":
        for name, (description, stages) in RECIPES.items():
            print(
                f"{name}  [{' -> '.join(s.name for s in stages)}]\n    {description}\n"
            )
    elif args.command == "show":
        for stage in RECIPES[args.recipe][1]:
            where = "GPU, in WSL on Windows" if stage.device == "gpu" else "CPU"
            print(f"# {stage.name} ({where})")
            print("python " + " ".join(stage.argv()))
            print()
    elif args.command == "check":
        problems = check()
        print("\n".join(problems) or "all recipes parse")
        if problems:
            raise SystemExit(1)
    else:
        run(args.recipe, args.start)


if __name__ == "__main__":
    main()
