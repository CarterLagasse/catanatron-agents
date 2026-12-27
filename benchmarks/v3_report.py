"""Validate the four-player v3 tournament and write a compact Markdown report."""

from collections import Counter
import json
from pathlib import Path
import re
from zipfile import ZIP_DEFLATED, ZipFile

from catanatron.jax_rl.jax_player import wilson_interval
from .report import read, check_rows, table
from .runner import fingerprint
from .v3_engine import AGENT, JOBS, OUT, ORIGINAL, V3, JOINT

ROOT = OUT.parent


def gpu(finals, root=ROOT, agent=AGENT):
    results = {}
    for base in ("v2", "v1"):
        path = root / base / ("v3-finals" if finals else "v3") / "4p"
        meta = read(path / "manifest.json")
        assert f"JAX:{meta['paths']['v3']}:1" == agent
        counts = {}
        for name, folder in meta["paths"].items():
            assert meta["sha256"][name] == fingerprint(f"JAX:{folder}:1")
            pop = read(Path(folder) / "population.json")
            counts[name] = sum(
                w > 0 for w in pop.get("greedy_strategy", pop["strategy"])
            )
        assert list(counts) == ["v3", base]
        assert meta["games"] == (4096 if finals else 1024)
        assert meta["seed"] == (25122027 if finals else 25122026)
        for a, b in ([("v3", base)] if finals else [("v3", base), (base, "v3")]):
            rows = []
            for i in range(meta["games"] // meta["batch"]):
                rows.extend(read(path / f"{a}_vs_{b}_{i}.json"))
            result = check_rows(rows, meta["games"], 0, 4)
            assert result == read(path / "summary.json")[f"{a} vs {b}"]
            for field in (["seat", "second"] if finals else ["seat"]):
                assert Counter(r[field] for r in rows) == {
                    i: len(rows) // 4 for i in range(4)
                }
            for row in rows:
                seats = {row["seat"]}
                if finals:
                    seats.add(row["second"])
                    assert len(seats) == 2
                assert len(row["members"]) == 4
                for seat, member in enumerate(row["members"]):
                    assert 0 <= member < sum(counts.values())
                    assert (member < counts["v3"]) == ((seat in seats) == (a == "v3"))
                w = row["winner"]
                assert -1 <= w < 4
                assert row["result"] == (
                    "draw" if w < 0 else "win" if w in seats else "loss"
                )
            results[a, b] = result
    return results


def external(out=OUT, agent=AGENT):
    results = {}
    notes = []
    for job, (games, opponents) in JOBS.items():
        folder = out / job
        if opponents is None:
            log = (out / "jsettlers.log").read_text(errors="replace")
            lines = re.findall(
                r"^game\s+(\d+)/300\s+seat\s+\d+\s+VP\s+\d+\s+scores\s+\[.*?\]\s+(WON|lost)",
                log,
                re.M,
            )
            assert [int(i) for i, _ in lines] == list(range(1, games + 1))
            wins = sum(outcome == "WON" for _, outcome in lines)
            lo, hi = wilson_interval(wins, games)
            results["v3", "JSettlers"] = dict(
                wins=wins,
                losses=games - wins,
                draws=0,
                win_rate=wins / games,
                ci_low=lo,
                ci_high=hi,
            )
            notes.extend(
                line
                for line in log.splitlines()
                if "Hand tracking" in line or "games stalled" in line
            )
            continue
        cfg = read(folder / "manifest.json")
        assert cfg["checkpoints"][agent] == fingerprint(agent)
        rows = [
            json.loads(s) for s in (folder / "games-000.jsonl").read_text().splitlines()
        ]
        result = check_rows(rows, games, 25122026, 4)
        assert result == read(folder / "summary.json")[f"{agent} vs {opponents}"]
        results["v3", opponents] = result
        if job == "smart":
            notes.append(
                f"SmartSettlers substitutions: {sum(r['smart_fallbacks'] for r in rows)} over {sum(r['smart_searches'] for r in rows)} searches."
            )
    return results, notes


def comparison(current, original):
    if not JOINT:
        return table(current)
    lines = [
        "| Matchup | Original v3 | 72M | Change (pp) | Games each |",
        "|---|---:|---:|---:|---:|",
    ]
    for pair, result in current.items():
        previous = original[pair]
        old, new = previous["win_rate"], result["win_rate"]
        games = sum(result[k] for k in ("wins", "losses", "draws"))
        label = " vs ".join("candidate" if x == "v3" else x for x in pair)
        lines.append(
            f"| {label} | {old:.2%} | {new:.2%} | {(new-old)*100:+.2f} | {games} |"
        )
    return lines


def main():
    lines = [
        (
            "# 72M compared with original v3"
            if JOINT
            else "# PSRO v3 four-player benchmark"
        ),
        "",
        "Each seat independently selects a greedy population member for the game. "
        + (
            "Rates refer to the first side listed. Positive changes in reverse matchups favor the opponent."
            if JOINT
            else "Intervals are individual 95% Wilson intervals."
        ),
        "",
        "## Two seats per version, 50% baseline",
        "",
        *comparison(gpu(True), gpu(True, ORIGINAL.parent, V3) if JOINT else None),
        "",
        "## One seat against three, 25% baseline",
        "",
        *comparison(gpu(False), gpu(False, ORIGINAL.parent, V3) if JOINT else None),
        "",
    ]
    results, notes = external()
    lines += [
        "## External opponents, 25% baseline",
        "",
        "JSettlers uses its own server with hidden hands. Other games use the Python engine. A single opponent fills all three seats. Mixed lineups measure wins against the entire table.",
        "",
        *comparison(results, external(ORIGINAL, V3)[0] if JOINT else None),
        "",
        *notes,
        "",
        "F is ValueFunction, AB:2 is AlphaBeta at depth two, W is weighted random. Short mixed series are exploratory.",
    ]
    report = ROOT / "report.md"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(report)
    # Include per-game records, excluding server traffic and connection details.
    archive = ROOT / "results.zip"
    with ZipFile(archive, "w", compression=ZIP_DEFLATED) as bundle:
        for path in sorted(ROOT.rglob("*")):
            if path.suffix in {".json", ".jsonl", ".md"}:
                bundle.write(path, path.relative_to(ROOT))
        log = (
            (OUT / "jsettlers.log")
            .read_text(errors="replace")
            .replace("\nwon)", "won)")
        )
        bundle.writestr(
            "engine/jsettlers-games.txt",
            "\n".join(line for line in log.splitlines() if line.startswith("game ")),
        )
    print(archive)


if __name__ == "__main__":
    main()
