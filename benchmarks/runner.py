"""Seeded, resumable BASE benchmarks. Run from the root with python -m benchmarks."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

import numpy as np

from .setup import SOURCES

HM = ["HM:gpt", "HM:mistral", "HM:claude"]
SB3 = [
    "PPO:ppo_agents/" + name + ".zip:vector:BASE:1"
    for name in ("ppo_catan_custom", "ppo_catan_selfplay", "ppo_self_ab_50_50")
]
BOTS = ["F", "AB:2"]
SUITES = {
    "sb3": (2, SB3, BOTS),
    "sb3-hex": (2, SB3, HM),
    "duel": (2, ["JAX:agents/psro-hard:1", "JAX:agents/ppo-hard.npz:1"], BOTS + HM),
    "hex": (2, HM, BOTS),
    "four": (4, ["JAX:runs/gpu/psro4_v2:1", "GRIP"], BOTS + ["F+AB:2+W"]),
    "grip": (
        4,
        [f"GRIP:{v}:{d}" for v in ("imitation", "ppo") for d in (0, 1, 3)],
        BOTS,
    ),
    "smart": (4, ["SMART:1000", "SMART:10000"], BOTS),
}


def register():
    from catanatron.cli.cli_players import CLI_PLAYERS, register_cli_player
    from .grip import Grip
    from .smart import Smart

    for code, cls in (("GRIP", Grip), ("SMART", Smart)):
        if not any(item.code == code for item in CLI_PLAYERS):
            register_cli_player(code, cls)


def lineup(agent, opponent, count):
    others = opponent.split("+")
    if len(others) == 1:
        others *= count - 1
    if len(others) != count - 1:
        raise ValueError(f"Need {count-1} opponents or a single repeated bot")
    specs = [agent, *others]
    for spec in specs:
        code = spec.split(":")[0]
        if code in ("GRIP", "SMART") and count != 4:
            raise ValueError(f"{spec} requires four players")
        if code in ("PPO", "HM") and count != 2:
            raise ValueError(f"{spec} is a two-player benchmark")
        if not code or code == "H" or "," in spec:
            raise ValueError(f"Invalid automated player {spec}")
    return specs


def factory(spec, color):
    from catanatron.cli.cli_players import CLI_PLAYERS

    code, *args = spec.split(":")
    for entry in CLI_PLAYERS:
        if entry.code == code:
            player = entry.import_fn(color, *args)
            if code == "PPO":
                if (
                    player.model.observation_space.shape != (614,)
                    or player.model.action_space.n != 332
                ):
                    raise ValueError(
                        "Expected a 614-feature, 332-action BASE vector checkpoint"
                    )
            return player
    raise ValueError(f"Unknown or unavailable player {code}")


def play(players, seed):
    from catanatron.game import Game
    from catanatron.models.map import build_map
    from catanatron.jax_rl.jax_player import JaxPlayer
    from .smart import reset_engines

    reset_engines(seed)
    random.seed(seed)
    np.random.seed(seed)
    for index, player in enumerate(players):
        if isinstance(player, JaxPlayer):
            player._rng = np.random.default_rng([seed, index])
            player._game_id = None
        if hasattr(player, "searches"):
            player.fallbacks = player.searches = 0
    game = Game(players, seed=seed, catan_map=build_map("BASE"))
    start = time.perf_counter()
    winner = game.play()
    seat = game.state.color_to_index[players[0].color]
    return dict(
        seed=seed,
        seat=seat,
        seconds=time.perf_counter() - start,
        result=(
            "draw"
            if winner is None
            else "win" if winner == players[0].color else "loss"
        ),
        vps=game.state.player_state[f"P{seat}_ACTUAL_VICTORY_POINTS"],
        plies=len(game.state.action_records),
        smart_searches=sum(getattr(p, "searches", 0) for p in players),
        smart_fallbacks=sum(getattr(p, "fallbacks", 0) for p in players),
    )


def fingerprint(spec):
    parts = spec.split(":")
    if parts[0] not in ("JAX", "PPO", "JAXSEARCH"):
        return None
    if len(parts) < 2 or not parts[1]:
        raise ValueError(f"Explicit checkpoint path required for {spec}")
    path = Path(parts[1].split("@")[0])
    files = [path]
    if path.is_dir():
        pop = path / "population.json"
        meta = json.loads(pop.read_text())
        greedy = parts[0] == "JAXSEARCH" or (
            len(parts) > 2 and parts[2].lower() not in ("0", "false", "no", "")
        )
        weights = (
            meta.get("greedy_strategy", meta["strategy"])
            if greedy
            else meta["strategy"]
        )
        files = [pop] + [
            path / f"{name}.npz"
            for name, kind, weight in zip(meta["names"], meta["kinds"], weights)
            if kind < 0 and weight > 0
        ]
    h = hashlib.sha256()
    for file in files:
        h.update(file.read_bytes())
    return h.hexdigest()


def prepare(directory, config):
    directory.mkdir(exist_ok=True, parents=True)
    path = directory / "manifest.json"
    if path.exists():
        if json.loads(path.read_text()) != config:
            raise ValueError(
                "Different settings or checkpoints. Choose a fresh --out directory."
            )
    elif any(directory.iterdir()):
        raise ValueError("Choose an empty --out directory for a new benchmark")
    else:
        path.write_text(json.dumps(config, indent=2))


def run(args):

    n, candidates, tables = SUITES[args.suite]
    n = args.players or n
    candidates = args.agent or candidates
    if args.all_sb3:
        candidates = [
            f"PPO:{p.as_posix()}:vector:BASE:1"
            for p in sorted(Path("ppo_agents").rglob("*.zip"))
        ]
        if not candidates:
            raise ValueError("No local checkpoints in ppo_agents/")
    tables = args.vs or tables
    if len(set(candidates)) != len(candidates) or len(set(tables)) != len(tables):
        raise ValueError("Duplicate candidates or opponent tables")
    jobs = {(a, o): lineup(a, o, n) for a in candidates for o in tables}
    if args.list:
        for specs in jobs.values():
            print(" vs ".join(specs))
        return
    from catanatron.jax_rl.tournament import write_report
    from catanatron.models.player import Color

    register()
    out = args.out or Path("runs/benchmarks") / args.suite
    specs = sorted({s for group in jobs.values() for s in group})
    config = dict(
        players=n,
        candidates=candidates,
        tables=tables,
        seed=args.seed,
        games=args.games,
        sources={k: v[1] for k, v in SOURCES.items()},
        checkpoints={s: fingerprint(s) for s in specs},
        python=sys.version,
        benchmark_version=1,
    )
    prepare(out, config)
    colors = (Color.BLUE, Color.RED, Color.ORANGE, Color.WHITE)
    results = {}
    for index, (cell, group) in enumerate(jobs.items()):
        path = out / f"games-{index:03}.jsonl"
        rows = (
            [json.loads(line) for line in path.read_text().splitlines()]
            if path.exists()
            else []
        )
        expected = range(args.seed, args.seed + args.games)
        done = {r["seed"] for r in rows}
        if len(done) != len(rows) or not done.issubset(expected):
            raise ValueError(f"Invalid or duplicate seeds in {path}")
        print(path, *cell, flush=True)
        if len(done) < args.games:
            players = [factory(s, c) for s, c in zip(group, colors)]
            with path.open("a") as log:
                for seed in expected:
                    if seed not in done:
                        row = play(players, seed)
                        print(json.dumps(row), file=log, flush=True)
                        rows.append(row)
        results[cell] = rows
        write_report(out, candidates, [(o, args.games) for o in tables], results, n)
        with (out / "report.md").open("a", encoding="utf-8") as report:
            print("\n## Run details\n", file=report)
            if args.games < 100:
                print(
                    "Short run. Use these games to check compatibility before estimating strength.\n",
                    file=report,
                )
            print(
                "| Records | Candidate | Opponents | Mean seconds/game | SmartSettlers substitutions / searches |",
                file=report,
            )
            print("|---|---|---|---:|---:|", file=report)
            for j, ((a, o), data) in enumerate(results.items()):
                seconds = sum(r["seconds"] for r in data) / len(data)
                subs = sum(r["smart_fallbacks"] for r in data)
                searches = sum(r["smart_searches"] for r in data)
                print(
                    f"| [games-{j:03}](games-{j:03}.jsonl) | {a} | {o} | {seconds:.3f} | {subs} / {searches} |",
                    file=report,
                )
        print(
            f"{sum(r['result']=='win' for r in rows)}/{len(rows)} wins; "
            f"SmartSettlers substitutions: {sum(r['smart_fallbacks'] for r in rows)}",
            flush=True,
        )


def main():
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=SUITES)
    parser.add_argument("--players", type=int, choices=(2, 4))
    agents = parser.add_mutually_exclusive_group()
    agents.add_argument(
        "--agent", action="append", help="Replace candidates. Repeat for each player."
    )
    agents.add_argument(
        "--all-sb3", action="store_true", help="Load every trusted local SB3 zip"
    )
    parser.add_argument(
        "--vs", action="append", help="One bot or a + separated lineup. Repeatable."
    )
    parser.add_argument(
        "--games", type=int, default=1, help="Games per cell (default smoke test)"
    )
    parser.add_argument("--seed", type=int, default=900000)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()
    if args.games < 1 or args.seed < 0 or args.seed + args.games > 2**32:
        parser.error("Use positive games and unsigned 32-bit seeds")
    run(args)
