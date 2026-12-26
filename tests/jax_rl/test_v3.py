import json
from dataclasses import replace

import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp
from catanatron.game import Game
from catanatron.models.map import build_map
from catanatron.models.player import Color, RandomPlayer
from catanatron.jax_rl import checkpoint, psro, v3
from catanatron.jax_rl.env import CatanEnv
from catanatron.jax_rl.network import GraphPolicy
from catanatron.jax_rl.obs import encode_current
from catanatron.jax_rl.jax_player import JaxPlayer, _load_members
from catanatron.jax_rl.profiles import regret_step


def test_seats_and_strata():
    pop = psro.Population()
    for kind, skill in [(-1, -1), (-1, 0), (1, -1)]:
        pop.add(str(len(pop)), kind, None, [0] * len(pop), skill=skill)
    probs = v3.distribution(pop, [1, 0, 0], psro.PSROConfig())
    np.testing.assert_allclose(probs, [0.7, 0.2, 0.1])
    key = jax.random.PRNGKey(4)
    p = jnp.asarray([0.0, 0.5, 0.5, 0.0])
    ids = v3.draw(key, p, (128, 4))
    np.testing.assert_array_equal(ids, v3.draw(key, jnp.pad(p, (0, 23)), ids.shape))
    assert set(np.asarray(ids).ravel()) == {1, 2}
    assert jnp.any(ids[:, 0] != ids[:, 1])
    new = v3.advance_members(
        ids, jnp.arange(128) > 63, key, jnp.array([1.0, 0.0, 0.0, 0.0])
    )
    np.testing.assert_array_equal(new[:64], ids[:64])
    assert jnp.all(new[64:] == 0)
    _, mix = regret_step(np.zeros(2), np.ones(2) / 2, np.array([0.2, -0.2]))
    np.testing.assert_allclose(mix, [1.0, 0.0])


def test_wider_search(tmp_path):
    env = CatanEnv("MINI")
    a, b = GraphPolicy(env, 8, 1), GraphPolicy(env, 16, 1)
    key = jax.random.PRNGKey(2)
    old = a.init(key)
    new = v3.widen(old, b.init(key))
    obs = encode_current(env, env.reset(key))
    for x, y in zip(a.apply(old, obs), b.apply(new, obs)):
        np.testing.assert_allclose(x, y, atol=1e-5)
    path = tmp_path / "net.npz"
    checkpoint.save_params(path, new, 16, 1, "MINI")
    player = JaxPlayer(Color.RED, path, greedy=True, build_width=3)
    game = Game([player, RandomPlayer(Color.BLUE)], catan_map=build_map("MINI"))
    game.play()
    assert game.state.num_turns > 0


def test_v3_resume(tmp_path):
    config = psro.PSROConfig(
        map_type="MINI",
        iterations=1,
        first_response_timesteps=128,
        response_timesteps=128,
        num_envs=16,
        rollout_ticks=8,
        hidden=8,
        rounds=1,
        eval_envs=4,
        scripted_population=("random",),
        meta_batches=1,
    )
    psro.train(config, tmp_path)
    path = tmp_path / "population.json"
    saved = json.loads(path.read_text())
    assert saved["payoff_games"] == [[0, 4], [4, 0]]
    assert saved["history"][0]["mixed_response_games"] == 4
    with pytest.raises(ValueError, match="Incompatible"):
        psro.train(replace(config, seed=1), tmp_path, resume=True)
    assert json.loads(path.read_text()) == saved
    pop = psro.train(replace(config, iterations=2), tmp_path, resume=True)
    assert pop.names == ["random", "br_00", "br_01"]
    saved = json.loads(path.read_text())
    saved.update(strategy=[1, 0, 0], greedy_strategy=[0, 1, 0])
    path.write_text(json.dumps(saved))
    assert _load_members(tmp_path, checkpoint, True)[0][0][0] == -1
    assert _load_members(tmp_path, checkpoint, False)[0][0][0] >= 0


def test_multiplayer_profiles():
    from types import SimpleNamespace
    from catanatron.jax_rl.profiles import Profiles

    trainer = SimpleNamespace(env=SimpleNamespace(num_players=4), policy=None)
    runner = Profiles(trainer, psro.PSROConfig(meta_batches=2, eval_envs=64), None, 4)
    runner.rng = np.random.default_rng(7)
    pop = psro.Population()
    for name in ("a", "b"):
        pop.add(name, -1, None, [0.0] * len(pop))
    calls = []

    def evaluate(candidates, opponents, greedy):
        calls.append(opponents)
        return np.where(candidates == int(greedy), 1.0, -1 / 3)

    runner.play = evaluate
    for greedy in (False, True):
        weights, info = runner.solve(pop, greedy)
        assert weights[int(greedy)] == 1
        assert info["games_per_deviation"] == 32
    assert len(calls) == 6
    assert np.any(calls[0][:, 0] != calls[0][:, 1])
