"""Validate saved games and rebuild the December tournament tables."""

from collections import Counter
from itertools import combinations, permutations
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from catanatron.jax_rl.jax_player import summarize
from .engine_track import BASE, JOBS

ROOT = BASE.parent


def read(path):
    return json.loads(path.read_text())


def check_rows(rows, games, seed, seats):
    assert len(rows) == games and {r["seed"] for r in rows} == set(
        range(seed, seed + games)
    )
    assert all(
        0 <= r["seat"] < seats
        and r["result"] in ("win", "loss", "draw")
        and r["plies"] > 0
        for r in rows
    )
    return summarize(rows)


def gpu(seats, finals=False):
    path = ROOT / "gpu" / ("finals" if finals else "") / f"{seats}p"
    meta = read(path / "manifest.json")
    names = list(meta["paths"])
    jobs = combinations(names, 2) if seats == 2 or finals else permutations(names, 2)
    recorded = read(path / "summary.json")
    results = {}
    for a, b in jobs:
        rows = []
        for i in range(meta["games"] // meta["batch"]):
            rows.extend(read(path / f"{a}_vs_{b}_{i}.json"))
        result = check_rows(rows, meta["games"], 0, seats)
        assert result == recorded[a + " vs " + b]
        assert all(
            n == len(rows) // seats for n in Counter(r["seat"] for r in rows).values()
        )
        if finals and seats == 4:
            assert all(
                0 <= r["second"] < seats and r["second"] != r["seat"] for r in rows
            )
            assert Counter(r["second"] for r in rows) == Counter(
                r["seat"] for r in rows
            )
            # In these finals v2 has three population members, v1 has one.
            for r in rows:
                assert {i for i, m in enumerate(r["members"]) if m < 3} == {
                    r["seat"],
                    r["second"],
                }
        for r in rows:
            assert r["result"] == (
                "draw"
                if r["winner"] < 0
                else "win" if r["winner"] in (r["seat"], r.get("second")) else "loss"
            )
        results[a, b] = result
    return meta, results


def engine():
    results = {}
    substitutions = searches = 0
    for name, _, games, _, _ in JOBS:
        path = BASE / name
        cfg = read(path / "manifest.json")
        recorded = read(path / "summary.json")
        for i, (a, b) in enumerate(
            (a, b) for a in cfg["candidates"] for b in cfg["tables"]
        ):
            rows = [
                json.loads(s)
                for s in (path / f"games-{i:03}.jsonl").read_text().splitlines()
            ]
            result = check_rows(rows, games, cfg["seed"], cfg["players"])
            assert result == recorded[a + " vs " + b]
            substitutions += sum(r["smart_fallbacks"] for r in rows)
            searches += sum(r["smart_searches"] for r in rows)
            results[a, b] = result
    return results, substitutions, searches


def table(data):
    lines = [
        "| Candidate | Opponent table | W / L / D | Win rate | 95% Wilson interval |",
        "|---|---|---:|---:|---:|",
    ]
    for (a, b), r in data.items():
        lines.append(
            f"| {a} | {b} | {r['wins']} / {r['losses']} / {r['draws']} | "
            f"{r['win_rate']:.1%} | {r['ci_low']:.1%} to {r['ci_high']:.1%} |"
        )
    return lines


def main():
    meta, duels = gpu(2)
    four_meta, four = gpu(4)
    final_meta, final_two = gpu(2, True)
    _, final_four = gpu(4, True)
    assert final_meta["seed"] != meta["seed"]
    python, subs, searches = engine()
    names = list(meta["paths"])
    wins = Counter()
    played = Counter()
    cells = {}
    for (a, b), r in duels.items():
        for x, y, w in [(a, b, r["wins"]), (b, a, r["losses"])]:
            wins[x] += w
            played[x] += r["games"]
            cells[x, y] = w / r["games"]
    ranking = sorted(names, key=lambda x: wins[x] / played[x], reverse=True)
    count = sum(r["games"] for r in python.values())
    gpu_count = sum(
        r["games"]
        for r in [
            *duels.values(),
            *four.values(),
            *final_two.values(),
            *final_four.values(),
        ]
    )
    lines = [
        "# December 24, 2026 tournament",
        "",
        f"{gpu_count:,} GPU games and {count:,} Python engine games. BASE board, ten points to win.",
        "",
        "## Fresh-seed finals",
        "",
        f"The two-player finalists were selected from the standings below. Both finals used fresh seed {final_meta['seed']}. "
        "In the four-player final each version occupied two seats. Each player acted independently. "
        "The win is credited to the version in the winning seat. The equal-strength baseline is 50% in both finals.",
        "",
        *table({**final_two, **final_four}),
        "",
        "## Two-player GPU standings",
        "",
        f"Each row shows the agent's win rate against the column opponent. Each pairing used {meta['games']:,} games.",
        "",
        "| Agent | Wins | Overall | " + " | ".join(ranking) + " |",
        "|---|" + "---:|" * (2 + len(names)),
    ]
    for x in ranking:
        values = ["-" if x == y else f"{cells[x,y]:.1%}" for y in ranking]
        lines.append(
            f"| {x} | {wins[x]:,} / {played[x]:,} | {wins[x]/played[x]:.1%} | "
            + " | ".join(values)
            + " |"
        )
    lines += [
        "",
        "## Four-player GPU cross-play",
        "",
        "Each candidate plays three independently drawn opponents from the other population. Equal strength is 25%.",
        f"v1 and v2 refer to {four_meta['paths']['v1']} and {four_meta['paths']['v2']}.",
        "",
        *table(four),
        "",
        "## Python engine comparisons",
        "",
        "F is ValueFunction, AB:2 is AlphaBeta, W is weighted random. HM denotes HexMachina. "
        "Four-player games use three copies of a single listed opponent or the explicit mixed lineup. "
        "A mixed-table win means beating the whole table. Short series are exploratory.",
        "",
        *table(python),
        "",
        f"SmartSettlers used {subs} substitutions across {searches} searches. "
        "Its adapter receives full hands and deck order. CatanGRIP searches copies with the real deck.",
        "",
        "As a diagnostic, we replayed the first ValueFunction seed three times for each of the three "
        "historical SB3 policies. All 192 observed policy predictions were legal, but some replays "
        "differed in game length or score. Shared starting seeds do not guarantee identical trajectories. "
        "The replay checks are excluded from the tournament totals.",
        "",
        "## Two-player GPU pairings",
        "",
        *table(duels),
        "",
        "## Protocol",
        "",
        f"JAX {meta['jax']} on {meta['device']} in WSL. Greedy actions with one PSRO member sampled "
        f"per seat per game. Seed {meta['seed']}, batch size {meta['batch']}. Each GPU pairing shares "
        "board seeds and a balanced seat schedule. Finished games stay frozen until the whole batch ends. "
        "The JAX simulator caps games at 1,000 turns or 6,000 plies.",
        "",
        "Python matches use the repository's separate engine and shared integer seeds. "
        "Intervals are per matchup, without multiple-comparison correction. Overall standings weight opponents equally. "
        "The two engines have different random streams and their results are reported separately.",
        "",
        "Raw records and manifests are local under `runs/benchmarks/dec24/`.",
    ]
    output = Path(__file__).with_name("RESULTS_2026-12-24.md")
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    archive = ROOT.parent / "dec24-results.zip"
    with ZipFile(archive, "w", ZIP_DEFLATED) as bundle:
        bundle.write(output, output.name)
        for path in sorted(ROOT.rglob("*")):
            if path.is_file() and path.suffix in {".json", ".jsonl", ".md"}:
                bundle.write(path, path.relative_to(ROOT))
    with ZipFile(archive) as bundle:
        assert bundle.testzip() is None
    print(output, gpu_count, count, archive)


if __name__ == "__main__":
    main()
