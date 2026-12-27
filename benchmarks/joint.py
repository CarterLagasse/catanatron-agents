"""Compare the two joint-training checkpoints to the original v3 and each other."""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys

from .runner import fingerprint, prepare

CANDIDATES = {m: f"runs/gpu/psro4_v3_joint/{m}" for m in ("48M", "72M")}
PATHS = {**CANDIDATES, "v3": "agents/psro-v3"}
MATCHES = [("48M", "v3", False), ("72M", "v3", False), ("48M", "72M", True)]


def robots(out, games, candidates=CANDIDATES):
    from catanatron.jax_rl.jax_player import wilson_interval

    for name, path in candidates.items():
        folder = out / name
        agent = f"JAX:{path}:1"
        prepare(
            folder, dict(agent=agent, sha256=fingerprint(agent), games=games, robots=3)
        )
        result = folder / "result.json"
        if result.exists():
            print(f"{name} JSettlers already complete")
            continue
        log = folder / "games.log"
        print(f"{name} vs JSettlers Smart, {games} games. Follow {log}")
        cmd = [
            sys.executable,
            "-u",
            "-m",
            "benchmarks.jsettlers",
            "--player",
            agent,
            "--num",
            str(games),
            "--parallel",
            "4",
            "--robots",
            "3",
            "--port",
            "8893",
            "--check-tracking",
            "--log-dir",
            str(folder),
        ]
        with log.open("w") as stream:
            subprocess.run(
                cmd,
                stdout=stream,
                stderr=subprocess.STDOUT,
                check=True,
                env=dict(os.environ, JAX_PLATFORMS="cpu", OMP_NUM_THREADS="1"),
            )
        text = log.read_text(errors="replace")
        rows = re.findall(
            rf"^game\s+(\d+)/{games}\s+seat\s+\d+\s+VP\s+\d+\s+scores\s+\[.*?\]\s+(WON|lost)",
            text,
            re.M,
        )
        if [int(i) for i, _ in rows] != list(range(1, games + 1)):
            raise RuntimeError(f"Incomplete game records in {log}")
        wins = sum(r == "WON" for _, r in rows)
        low, high = wilson_interval(wins, games)
        info = dict(
            games=games,
            wins=wins,
            draws=0,
            ci_low=low,
            ci_high=high,
            notes=[
                s
                for s in text.splitlines()
                if "Hand tracking" in s or "games stalled" in s
            ],
        )
        tmp = result.with_suffix(".tmp")
        tmp.write_text(json.dumps(info, indent=2))
        tmp.replace(result)
        print(name, info)


def report(out, games, external):
    gpu = json.loads((out / "4p/summary.json").read_text())
    lines = [
        "# Four-player joint checkpoint benchmark",
        "",
        "Each seat plays independently. In the 2 vs 2 row, either 48M seat counts as a win.",
        "Intervals are individual 95% Wilson intervals.",
        "",
        "| Match | Seats | Wins | Draws | Win rate | 95% interval | Baseline |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    notes = []

    def row(name, r, split, expected):
        n, w = r["games"], r["wins"]
        if n != expected:
            raise ValueError(f"Incomplete series: {name}")
        seats, baseline = ("2 vs 2", "50%") if split else ("1 vs 3", "25%")
        lines.append(
            f"| {name} | {seats} | {w}/{n} | {r['draws']} | {w/n:.2%} | "
            f"{r['ci_low']:.2%} to {r['ci_high']:.2%} | {baseline} |"
        )

    for a, b, split in MATCHES:
        name = f"{a} vs {b}"
        row(name, gpu[name], split, games)
    for a in CANDIDATES:
        result = json.loads((out / a / "result.json").read_text())
        row(f"{a} vs JSettlers Smart", result, False, external)
        notes.extend(f"- {a} {note}" for note in result["notes"])
    content = "\n".join(lines + ["", *notes, ""])
    (out / "report.md").write_text(content)
    print(content)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["gpu", "robots", "report"])
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    args.out = Path(
        "runs/benchmarks/joint-smoke" if args.smoke else "runs/benchmarks/joint"
    )
    args.games, args.batch, external = (16, 16, 4) if args.smoke else (10000, 400, 1000)
    if args.stage == "gpu":
        from .gpu import run

        args.seed = 26122026
        run(args, PATHS, 4, MATCHES)
    elif args.stage == "robots":
        robots(args.out, external)
    else:
        report(args.out, args.games, external)
