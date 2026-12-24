"""Measures how a PSRO run converged and where its time went, from the files the run
leaves behind: population.json and psro_config.json in the run directory, the
training log, and any engine tournament records of the run's mixture.

    python -m catanatron.jax_rl.analyze_psro runs/gpu/psro4_v2 \
        --log runs/gpu/psro4_v2_train.log \
        --engine F=runs/gpu/psro4_v2_eval/PSRO4-v2__F.jsonl

It prints a Markdown report:
    - each round's gain against the mixture it trained against, next to the
      evaluation noise, so a real gain can be told from luck;
    - how much of the meta-game is transitive (a ladder: one rating per member
      explains it) and how much is cyclic (rock-paper-scissors). PSRO's mixtures
      only help in the cyclic part; in a transitive game it reduces to training the
      latest member longer;
    - where each round's time went: training versus filling in the payoff matrix;
    - the engine win rate of each member the mixture plays.
"""

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from catanatron.jax_rl.jax_player import wilson_interval
from catanatron.jax_rl.psro import payoff_sd, rating_progress, ratings

ITERATIONS_PER_LOG_LINE = 25
BR_LINE = re.compile(
    r"BR (\d+)(?: \(\w+\))? it (\d+)/(\d+) (\d+)/s win vs mixture ([\d.]+) over (\d+) games"
)


def load_run(run_dir):
    run_dir = Path(run_dir)
    population = json.loads((run_dir / "population.json").read_text())
    config_path = run_dir / "psro_config.json"
    config = json.loads(config_path.read_text()) if config_path.exists() else {}
    config.setdefault("num_players", population.get("num_players", 2))
    return population, config


def decompose(meta):
    """Splits an antisymmetric meta-game into ratings (r_i - r_j) and a cyclic rest.

    The least-squares ratings of a complete antisymmetric matrix are its row means.
    Returns (ratings, transitive share of the squared norm, RMS of the cyclic part).
    """
    meta = np.asarray(meta, np.float64)
    rating = ratings(meta, list(range(len(meta))))
    transitive = rating[:, None] - rating[None, :]
    cyclic = meta - transitive
    total = float((meta**2).sum())
    share = float((transitive**2).sum()) / total if total > 0 else 1.0
    n = len(meta)
    off_diagonal = max(n * (n - 1), 1)
    return rating, share, math.sqrt(float((cyclic**2).sum()) / off_diagonal)


def replay_stopping(population, num_players, games, patience, min_gain_se=2.0):
    """The response after which psro.py --patience would have stopped this run, or
    None. Members join in order and entries never change, so the matrix at any
    earlier round is a top-left block of the final one."""
    names, kinds = population["names"], population["kinds"]
    payoffs = np.asarray(population["payoffs"], np.float64)
    done = []
    for h in population["history"]:
        done.append(h["iteration"])
        name = f"br_{h['iteration']:02d}"
        if name not in names:
            continue
        keep = list(range(names.index(name) + 1))
        progress = rating_progress(
            payoffs[np.ix_(keep, keep)],
            [kinds[i] for i in keep],
            [names[i] for i in keep],
            done,
            patience,
            num_players,
            games,
        )
        if progress is not None and progress[0] <= min_gain_se * progress[1]:
            return h["iteration"]
    return None


def parse_log(path):
    """{response: (final steps/s, [(games, wins) per log line])} from a PSRO log."""
    responses = defaultdict(lambda: [0.0, []])
    if path is None or not Path(path).exists():
        return {}
    for line in Path(path).read_text(errors="replace").splitlines():
        m = BR_LINE.search(line)
        if not m:
            continue
        index, it, total, rate, win, games = m.groups()
        entry = responses[int(index)]
        entry[0] = float(rate)
        # The last line of a response covers fewer iterations; skip it for rates.
        if int(it) % ITERATIONS_PER_LOG_LINE == 0:
            entry[1].append((int(games), float(win)))
    return dict(responses)


def plies_per_game(config, responses):
    """Mean game length, from how many pool games each log window finished."""
    num_envs = config.get("num_envs", 256)
    segments = config.get("pool_segments", 4)
    pool_fraction = 1.0 - config.get("self_fraction", 0.2)
    num_pool = max(1, round(num_envs * pool_fraction / segments)) * segments
    ticks = ITERATIONS_PER_LOG_LINE * config.get("rollout_ticks", 128) * num_pool
    games = [g for _, windows in responses.values() for g, _ in windows]
    return ticks / float(np.mean(games)) if games else None


def eval_games(config, plies):
    """Finished games in one payoff match: each env finishes about ticks / plies
    games, minus the one still running when the ticks run out."""
    if plies is None:
        return None
    ticks = config.get("eval_ticks", 800)
    return config.get("eval_envs", 128) * max(ticks / plies - 0.5, 0.0)


def engine_by_member(path, population):
    """Win counts per mixture member. Records index the members with weight > 0."""
    names = [n for n, w in zip(population["names"], population["strategy"]) if w > 0]
    weights = [w for w in population["strategy"] if w > 0]
    counts = defaultdict(lambda: [0, 0])
    for line in Path(path).read_text().splitlines():
        record = json.loads(line)
        member = record.get("member", 0)
        counts[member][1] += 1
        counts[member][0] += record["result"] == "win"
    rows = []
    for member in sorted(counts):
        wins, games = counts[member]
        low, high = wilson_interval(wins, games)
        name = names[member] if member < len(names) else f"member {member}"
        weight = weights[member] if member < len(weights) else float("nan")
        rows.append((name, weight, wins, games, low, high))
    return rows


def report(run_dir, log=None, engine=()):
    population, config = load_run(run_dir)
    players = config["num_players"]
    names = population["names"]
    kinds = population["kinds"]
    payoffs = np.asarray(population["payoffs"], np.float64)
    meta = (payoffs - payoffs.T) / 2.0
    history = population["history"]
    networks = [i for i, k in enumerate(kinds) if k < 0]
    scripted = [i for i, k in enumerate(kinds) if k >= 0]

    responses = parse_log(log)
    plies = plies_per_game(config, responses)
    games = eval_games(config, plies)
    se_single = payoff_sd(players) / math.sqrt(games) if games else None

    out = [f"# PSRO run `{run_dir}`", ""]
    out.append(
        f"{players} players, {len(history)} responses, "
        f"{config.get('response_timesteps', 0) / 1e6:.0f}M steps each, "
        f"hidden {population['hidden']}, eval {config.get('eval_envs')} envs x "
        f"{config.get('eval_ticks')} plies."
    )
    if plies:
        out.append(
            f"Games last about {plies:.0f} plies, so each payoff entry comes from "
            f"about {games:.0f} games: one entry's standard error is "
            f"{se_single:.3f}."
        )
    out.append("")

    # Rounds
    out += [
        "## Rounds",
        "",
        "| Round | Gain vs mixture | 2 x SE | vs scripted | Rating | Train min | Eval min |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    member_ratings, share, cyclic_rms = decompose(meta[np.ix_(networks, networks)])
    rating_of = dict(zip(networks, member_ratings))
    first = config.get("first_response_timesteps", 0)
    later = config.get("response_timesteps", 0)
    gains = []
    above = 0
    for h in history:
        it = h["iteration"]
        name = f"br_{it:02d}"
        if name not in names:
            continue
        i = names.index(name)
        gain = h["response_vs_previous_mixture"]
        gains.append(gain)
        # Runs since the PSRO changes save the measured SE. For older ones, one
        # entry's SE bounds a mixture's, which averages independent matches.
        se = h.get("response_se", se_single)
        spread = 2 * se if se else float("nan")
        above += bool(it > 0 and se and gain > 2 * se)
        vs_scripted = (
            ", ".join(f"{payoffs[i, j]:+.2f}" for j in scripted) if scripted else "-"
        )
        rate = responses.get(it, [0.0])[0]
        steps = first if it == 0 else later
        train_min = steps / rate / 60 if rate else float("nan")
        eval_min = h["seconds"] / 60 - train_min if rate else float("nan")
        out.append(
            f"| {it} | {gain:+.3f} | {spread:.3f} | {vs_scripted} | "
            f"{rating_of[i]:+.3f} | {train_min:.1f} | {eval_min:.1f} |"
        )
    out.append("")
    later_gains = np.asarray(gains[1:])
    if len(later_gains) > 1:
        out.append(
            f"Gains after round 0: mean {later_gains.mean():+.3f}, spread (SD) "
            f"{later_gains.std(ddof=1):.3f}, largest {later_gains.max():+.3f}."
        )
        out.append(
            f"{above} of {len(later_gains)} beat their mixture by more than 2 x SE."
        )
        out.append("")

    # Meta-game structure
    network_names = [names[i] for i in networks]
    count = len(member_ratings)
    slope = np.polyfit(np.arange(count), member_ratings, 1)[0] if count > 2 else 0.0
    meta_se = None
    if se_single:
        meta_se = se_single if players == 2 else se_single / math.sqrt(2)
    out += [
        "## Meta-game",
        "",
        f"- Network members: {len(networks)}. Transitive share: **{share:.0%}**; the "
        f"cyclic part's RMS is {cyclic_rms:.3f}"
        + (f", against {meta_se:.3f} of noise per entry." if meta_se else "."),
        f"- Ratings rise by {slope:+.4f} per member in the order they joined "
        f"(from {member_ratings[0]:+.3f} for {network_names[0]} to "
        f"{member_ratings[-1]:+.3f} for {network_names[-1]}).",
    ]
    final = {n: w for n, w in zip(names, population["strategy"]) if w > 0}
    entropy = -sum(w * math.log(w) for w in final.values() if w > 0)
    out.append(
        "- Final mixture: "
        + ", ".join(f"{n} {w:.0%}" for n, w in final.items())
        + f" (effective size {math.exp(entropy):.1f})."
    )
    out.append("")

    # Stopping rule
    if games:
        out += ["## Stopping rule (psro.py --patience)", ""]
        seconds = {h["iteration"]: h["seconds"] for h in history}
        for patience in (2, 3, 4):
            stop = replay_stopping(population, players, games, patience)
            if stop is None:
                out.append(f"- --patience {patience}: would not have stopped.")
            else:
                saved = sum(s for it, s in seconds.items() if it > stop)
                out.append(
                    f"- --patience {patience}: would have stopped after response "
                    f"{stop}, skipping {len(history) - 1 - stop} of {len(history)} "
                    f"and {saved / 3600:.1f} h."
                )
        out.append("")

    # Time
    if responses:
        train = sum(
            (first if it == 0 else later) / responses[it][0]
            for it in responses
            if responses[it][0]
        )
        total = sum(h["seconds"] for h in history)
        out += [
            "## Time",
            "",
            f"- {total / 3600:.2f} h in all; training {train / 3600:.2f} h "
            f"({train / total:.0%}), payoff evaluation and overhead "
            f"{(total - train) / 3600:.2f} h.",
            "",
        ]

    # Engine
    for label, path in engine:
        out += [
            f"## Engine: against {label}",
            "",
            "| Member | Mixture weight | Wins | Games | Win rate (95% CI) |",
            "| --- | --- | --- | --- | --- |",
        ]
        total_wins = total_games = 0
        for name, weight, wins, games_, low, high in engine_by_member(path, population):
            total_wins += wins
            total_games += games_
            out.append(
                f"| {name} | {weight:.0%} | {wins} | {games_} | "
                f"{wins / games_:.1%} ({low:.1%}-{high:.1%}) |"
            )
        low, high = wilson_interval(total_wins, total_games)
        out.append(
            f"| **mixture** | | {total_wins} | {total_games} | "
            f"{total_wins / total_games:.1%} ({low:.1%}-{high:.1%}) |"
        )
        out.append("")
    return "\n".join(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("run_dir")
    parser.add_argument("--log", default=None, help="the run's training log")
    parser.add_argument(
        "--engine",
        action="append",
        default=[],
        help="LABEL=PATH of a tournament .jsonl played by this run's mixture",
    )
    args = parser.parse_args()
    engine = [tuple(spec.split("=", 1)) for spec in args.engine]
    print(report(args.run_dir, args.log, engine))


if __name__ == "__main__":
    main()
