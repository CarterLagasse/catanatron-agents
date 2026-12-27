"""Run with python -m pytest benchmarks/test_benchmarks.py from repository root."""

import json
from argparse import Namespace
from pathlib import Path

import pytest

from benchmarks.runner import SUITES, fingerprint, lineup, run


def test_presets_have_compatible_seats():
    for count, agents, tables in SUITES.values():
        for a in agents:
            for o in tables:
                assert len(lineup(a, o, count)) == count
    assert lineup("GRIP", "F+AB:2+W", 4) == ["GRIP", "F", "AB:2", "W"]
    for args in [
        ("GRIP", "F", 2),
        ("F", "PPO:file.zip", 4),
        ("F", "SMART:1000", 2),
        ("F", "AB:2+W", 4),
    ]:
        with pytest.raises(ValueError):
            lineup(*args)


def test_population_identity_includes_active_weights(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    pop = Path("mix")
    pop.mkdir()
    (pop / "population.json").write_text(
        json.dumps(dict(names=["a", "b"], kinds=[-1, -1], strategy=[1, 0]))
    )
    (pop / "a.npz").write_bytes(b"model")
    before = fingerprint("JAX:mix:1")
    (pop / "a.npz").write_bytes(b"updated")
    assert fingerprint("JAX:mix:1") != before


def test_real_games_paired_resume_and_mismatch(tmp_path):
    pytest.importorskip("jax")
    args = Namespace(
        suite="sb3",
        agent=["R", "W"],
        vs=["F"],
        games=2,
        players=2,
        all_sb3=False,
        out=tmp_path,
        seed=23,
        list=False,
    )
    run(args)
    a, b = sorted(tmp_path.glob("games*.jsonl"))
    read = lambda p: [json.loads(line) for line in p.read_text().splitlines()]
    assert [r["seat"] for r in read(a)] == [r["seat"] for r in read(b)]
    assert "Paired differences" in (tmp_path / "report.md").read_text()
    old = a.read_bytes()
    b.write_text(b.read_text().splitlines()[0] + "\n")
    run(args)
    assert a.read_bytes() == old
    assert [r["seed"] for r in read(b)] == [23, 24]
    args.seed += 1
    with pytest.raises(ValueError, match="Different settings"):
        run(args)


@pytest.mark.skipif(
    not Path("runs/benchmark_sources/classes/Bridge.class").exists(),
    reason="Run python -m benchmarks.setup stac",
)
def test_smartsettlers_geometry_and_move():
    from benchmarks.smart import Smart, engine, reset_engines
    from catanatron.game import Game
    from catanatron.models.player import Color, RandomPlayer

    p = Smart(Color.BLUE, 2)
    game = Game([p] + [RandomPlayer(c) for c in Color if c != p.color], seed=51)
    try:
        _, _, mapping = engine(2)
        for values, size in zip(mapping, [54, 72, 19, 9]):
            assert sorted(values) == list(range(size))
        for _ in range(10):
            game.play_tick()
            if p.searches:
                break
        assert p.searches and not p.fallbacks
    finally:
        reset_engines()


@pytest.mark.skipif(
    not Path("runs/benchmark_sources/catangrip/models").exists(),
    reason="Run python -m benchmarks.setup catangrip",
)
def test_grip_legal_opening():
    from benchmarks.grip import Grip
    from catanatron.game import Game
    from catanatron.models.player import Color, RandomPlayer

    g = Game([RandomPlayer(c) for c in Color], seed=12)
    p = Grip(g.state.current_color())
    assert p.decide(g, g.playable_actions) in g.playable_actions
