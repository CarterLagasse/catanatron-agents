"""Skill-conditioned networks (skills.py) and the PSRO options built on them."""

import json

import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402

from catanatron.game import Game  # noqa: E402
from catanatron.jax_rl import checkpoint  # noqa: E402
from catanatron.jax_rl.env import CatanEnv  # noqa: E402
from catanatron.jax_rl.evaluate import Arena  # noqa: E402
from catanatron.jax_rl.jax_player import JaxPlayer  # noqa: E402
from catanatron.jax_rl.network import (  # noqa: E402
    GraphPolicy,
    adapt_params,
    players_of,
    skills_of,
)
from catanatron.jax_rl.obs import encode, feature_sizes  # noqa: E402
from catanatron.jax_rl.ppo import (  # noqa: E402
    PPOConfig,
    Trainer,
    _restarting_schedule,
    load_init_params,
    train,
)
from catanatron.jax_rl.psro import (  # noqa: E402
    Population,
    PSROConfig,
    rating_progress,
    response_skill,
    seed_from_skills,
)
from catanatron.jax_rl.psro import train as train_psro  # noqa: E402
from catanatron.jax_rl.skills import (  # noqa: E402
    FEATURES,
    SKILL_NONE,
    SKILL_RANDOM,
    SkillSet,
    assign,
    behaviour_totals,
    parse_skills,
    seat_features,
    skill_index,
)
from catanatron.models.map import build_map  # noqa: E402
from catanatron.models.player import Color, RandomPlayer  # noqa: E402

NAMES = ("balanced", "cities", "roads")
TINY = dict(
    map_type="MINI",
    num_envs=16,
    rollout_ticks=8,
    pool_segments=2,
    hidden=8,
    rounds=1,
    num_minibatches=2,
)


def skill_env(**kwargs):
    return CatanEnv("BASE", skills=SkillSet(NAMES), **kwargs)


def test_without_skills_nothing_changes():
    env = CatanEnv("BASE")
    state = env.reset(jax.random.PRNGKey(0))
    assert env.num_skills == 0 and state.skill is None
    skilled = skill_env().reset(jax.random.PRNGKey(0))
    assert skilled.skill.shape == (2,)
    assert feature_sizes(2, 0) == feature_sizes(2)
    assert feature_sizes(4, 3)[3] == feature_sizes(4)[3] + 3


def test_skill_is_a_one_hot_at_the_end_of_the_globals():
    env = skill_env()
    state = env.reset(jax.random.PRNGKey(1))._replace(skill=jnp.array([2, SKILL_NONE]))
    base = encode(CatanEnv("BASE"), state._replace(skill=None), 0).globals
    ours = encode(env, state, 0).globals
    assert ours.shape[0] == base.shape[0] + len(NAMES)
    assert np.array_equal(ours[: base.shape[0]], base)
    assert ours[base.shape[0] :].tolist() == [0.0, 0.0, 1.0]
    assert encode(env, state, 1).globals[base.shape[0] :].tolist() == [0.0] * 3


def test_style_bonus_follows_the_seat_skill():
    env = skill_env()
    state = env.reset(jax.random.PRNGKey(2))
    cities = NAMES.index("cities")
    # Seat 0 owns two cities and plays "cities"; seat 1 owns one and plays nothing.
    owner = state.node_owner.at[0].set(0).at[10].set(0).at[20].set(1)
    level = state.node_level.at[0].set(2).at[10].set(2).at[20].set(2)
    state = state._replace(
        node_owner=owner, node_level=level, skill=jnp.array([cities, SKILL_NONE])
    )
    features = seat_features(env, state)
    assert features[0, FEATURES.index("cities")] == 2
    potentials = env.skills.potentials(env, state)
    assert np.isclose(potentials[0], env.skills.style_scale * 2 / 4)
    assert potentials[1] == 0


def test_assign_keeps_random_skills_when_asked():
    env = skill_env()
    states = env.batch_reset(jax.random.PRNGKey(3), 4)
    wanted = jnp.array([[1, SKILL_RANDOM]] * 4)
    out = assign(states, wanted)
    assert out.skill[:, 0].tolist() == [1] * 4
    assert out.skill[:, 1].tolist() == states.skill[:, 1].tolist()


def test_adding_skills_to_a_network_keeps_its_play():
    plain_env, env = CatanEnv("BASE", num_players=4), CatanEnv(
        "BASE", num_players=4, skills=SkillSet(NAMES)
    )
    plain = GraphPolicy(plain_env, 8, 1).init(jax.random.PRNGKey(0))
    params = adapt_params(plain, 4, len(NAMES))
    assert players_of(params) == 4 and skills_of(params) == len(NAMES)
    state = env.reset(jax.random.PRNGKey(4))
    want, _ = GraphPolicy(plain_env, 8, 1).apply(
        plain, encode(plain_env, state._replace(skill=None), 0)
    )
    for skill in (SKILL_NONE, 0, 2):
        got, _ = GraphPolicy(env, 8, 1).apply(
            params, encode(env, state._replace(skill=jnp.full(4, skill)), 0)
        )
        assert np.allclose(got, want, atol=1e-5)

    # A 1v1 network can be widened and given skills at once.
    duel = GraphPolicy(CatanEnv("BASE"), 8, 1).init(jax.random.PRNGKey(1))
    wide = adapt_params(duel, 4, len(NAMES))
    assert jax.tree_util.tree_map(np.shape, wide) == jax.tree_util.tree_map(
        np.shape, params
    )
    with pytest.raises(ValueError, match="skills"):
        adapt_params(params, 4, 2)


def test_skill_names_are_checked():
    assert parse_skills("roads, cities") == ("roads", "cities")
    assert parse_skills("") == ()
    with pytest.raises(ValueError, match="unknown"):
        parse_skills("roads,flying")
    assert skill_index(NAMES, "roads") == 2
    assert skill_index(NAMES, "1") == 1
    assert skill_index(NAMES, None) == SKILL_NONE


def test_restarting_schedule():
    schedule = _restarting_schedule(1.0, 0.0, 100, cycles=4)
    assert np.isclose(schedule(0), 1.0) and np.isclose(schedule(25), 1.0)
    assert schedule(24) < 0.1
    assert np.isclose(_restarting_schedule(1.0, 0.0, 100)(50), 0.5)


def test_skill_ppo_trains_and_plays_each_skill(tmp_path):
    config = PPOConfig(
        total_timesteps=16 * 8 * 2,
        eval_every=2,
        eval_envs=4,
        eval_ticks=8,
        skills=NAMES,
        **TINY,
    )
    train(config, tmp_path, log=lambda _: None)
    params, meta = checkpoint.load_params(tmp_path / "latest.npz")
    assert meta["skills"] == list(NAMES)
    assert skills_of(params) == len(NAMES)

    plan = np.asarray(Trainer(config).skill_plan(1, [0, 2]))
    assert plan.shape == (2, config.num_envs)
    assert (plan[0] == 1).all()
    first, per = config.num_self, config.num_pool // config.pool_segments
    assert plan[1, first : first + per].tolist() == [0] * per
    assert plan[1, first + per : first + 2 * per].tolist() == [2] * per
    assert (plan[1, : config.num_self] == SKILL_RANDOM).all()

    for skill in ("roads", "cities"):
        player = JaxPlayer(Color.BLUE, f"{tmp_path / 'latest.npz'}@{skill}")
        game = Game(
            [player, RandomPlayer(Color.RED)], seed=1, catan_map=build_map("MINI")
        )
        game.play()
        assert game.state.num_turns > 0
    with pytest.raises(ValueError, match="not one of"):
        JaxPlayer(Color.BLUE, f"{tmp_path / 'latest.npz'}@army")

    # Warm starts check the skills match.
    assert skills_of(load_init_params(tmp_path / "latest.npz", 2, NAMES)) == 3
    with pytest.raises(ValueError, match="trained with skills"):
        load_init_params(tmp_path / "latest.npz", 2, ("roads",))


def test_four_player_skill_network_warm_starts_and_plays_the_engine(tmp_path):
    plain = GraphPolicy(CatanEnv("BASE", num_players=4), 8, 1)
    checkpoint.save_params(
        tmp_path / "plain.npz", plain.init(jax.random.PRNGKey(0)), 8, 1, "BASE", 4
    )
    config = PPOConfig(
        map_type="BASE",
        num_players=4,
        num_envs=16,
        rollout_ticks=8,
        pool_segments=2,
        hidden=8,
        rounds=1,
        num_minibatches=2,
        total_timesteps=16 * 8 * 2,
        eval_every=2,
        eval_envs=4,
        eval_ticks=8,
        skills=NAMES,
    )
    init = load_init_params(tmp_path / "plain.npz", 4, NAMES)
    train(config, tmp_path / "run", init_params=init, log=lambda _: None)
    player = JaxPlayer(Color.BLUE, f"{tmp_path / 'run' / 'latest.npz'}@roads")
    others = [RandomPlayer(c) for c in (Color.RED, Color.ORANGE, Color.WHITE)]
    game = Game([player] + others, seed=3)
    game.play()
    assert game.state.num_turns > 0


def test_behaviour_totals_count_finished_games():
    env = CatanEnv("MINI", vps_to_win=3, skills=SkillSet(NAMES))
    policy = GraphPolicy(env, 8, 1)
    params = policy.init(jax.random.PRNGKey(0))
    features, wins, games = jax.jit(
        lambda p, k: behaviour_totals(env, policy, p, 1, k, num_envs=8, ticks=400)
    )(params, jax.random.PRNGKey(0))
    assert float(games) > 0 and 0 <= float(wins) <= float(games)
    assert features.shape == (len(FEATURES),)


def test_arena_gives_each_side_its_skill():
    env = skill_env()
    policy = GraphPolicy(env, 8, 1)
    params = policy.init(jax.random.PRNGKey(0))
    arena = Arena(env, policy, num_envs=4, ticks=8)
    result = arena.against_network(jax.random.PRNGKey(0), params, params, 0, 2)
    assert set(result) >= {"wins", "games", "payoff"}


def test_psro_with_skill_seeds_and_skill_responses(tmp_path):
    skill_run = tmp_path / "skills"
    train(
        PPOConfig(
            total_timesteps=16 * 8,
            eval_every=1,
            eval_envs=4,
            eval_ticks=8,
            skills=NAMES,
            **TINY,
        ),
        skill_run,
        log=lambda _: None,
    )
    seeds = seed_from_skills(skill_run / "latest.npz", 2)
    assert [(n, s) for n, _, s in seeds] == [
        ("skill_balanced", 0),
        ("skill_cities", 1),
        ("skill_roads", 2),
    ]
    config = PSROConfig(
        map_type="MINI",
        iterations=2,
        first_response_timesteps=16 * 8,
        response_timesteps=16 * 8,
        num_envs=16,
        rollout_ticks=8,
        pool_segments=2,
        hidden=8,
        rounds=1,
        eval_envs=8,
        eval_ticks=16,
        scripted_population=("random",),
        skills=NAMES,
        response_skills="cycle",
        response_init="init",
        max_members=3,
    )
    run = tmp_path / "psro"
    population = train_psro(config, run, log=lambda _: None, seed_members=seeds)
    data = json.loads((run / "population.json").read_text())
    assert data["skill_names"] == list(NAMES)
    # Responses cycle through the skills.
    assert response_skill(config, 0) == 0 and response_skill(config, 1) == 1
    assert "br_01" in population.names
    assert population.skills[population.names.index("br_01")] == 1
    assert "response_se" in data["history"][-1]

    game = Game(
        [JaxPlayer(Color.BLUE, str(run)), RandomPlayer(Color.RED)],
        seed=2,
        catan_map=build_map("MINI"),
    )
    game.play()
    assert game.state.num_turns > 0


def test_rating_progress_sees_a_ladder_and_a_plateau():
    names = ["heuristic"] + [f"br_{i:02d}" for i in range(6)]
    kinds = [2] + [-1] * 6

    def matrix(strength):
        payoffs = np.zeros((7, 7))
        for i in range(1, 7):
            for j in range(1, 7):
                payoffs[i, j] = strength[i - 1] - strength[j - 1]
        return payoffs

    climbing = matrix([0.0, 0.02, 0.04, 0.06, 0.08, 0.10])
    gain, se = rating_progress(climbing, kinds, names, list(range(6)), 3, 4, 2000)
    assert gain > 2 * se
    flat = matrix([0.0, 0.02, 0.04, 0.04, 0.04, 0.04])
    gain, se = rating_progress(flat, kinds, names, list(range(6)), 3, 4, 2000)
    assert gain <= 2 * se
    assert rating_progress(flat, kinds, names, list(range(3)), 3, 4, 2000) is None


def test_prune_drops_the_oldest_unused_networks():
    population = Population()
    population.add("heuristic", 2, None, [])
    for i in range(4):
        population.add(f"br_{i:02d}", -1, {}, [0.0] * len(population))
    strategy = population.prune([0, 0, 0, 0.5, 0.5], 2, keep=("br_03",))
    assert population.names == ["heuristic", "br_02", "br_03"]
    assert strategy.tolist() == [0, 0.5, 0.5]
    assert population.payoffs.shape == (3, 3)
