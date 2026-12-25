"""Policy-Space Response Oracles for 2- to 4-player Catan, in pure JAX.

Each iteration:
    1. Solve the empirical game: find the Nash mixture over the current population.
    2. Train a best response against that mixture, warm started from the previous one.
    3. Add the response to the population and fill in its row of the payoff matrix.

payoffs[i, j] is member i's mean reward in one seat with member j in every other
seat (+1 a win, -1/(P-1) a loss). In 1v1 the game is symmetric and zero-sum once
seats are randomized, so the matrix is antisymmetric and one mixture describes both
players. With more players payoffs[i, j] and payoffs[j, i] are separate matches, and
the meta-game is the antisymmetric part (payoffs - payoffs.T) / 2: i ranks above j
when i does better against a table of j than j does against a table of i. In 1v1
that is the payoff matrix itself. Responses train against tables drawn from the
mixture, one member per table. The BR's score against the mixture estimates how
exploitable the mixture still is.

With --v3, each opposing seat samples a member for an entire episode.
For 3-4 players, pairwise results only initialize the sampled regret solver.
See PSRO_V3.md for the training mix and evaluation protocol.

Train:
    python -m catanatron.jax_rl.psro --run-dir runs/psro --iterations 12
    python -m catanatron.jax_rl.psro --run-dir runs/psro4 --num-players 4 \
        --init-from runs/gpu/ppo/selected.npz

Options added after the first runs (PSRO_AND_SKILLS.md explains why):
    --patience N           stop once the newest response rates no higher than the
                           best one from N rounds before, beyond the noise
    --max-members N        drop the oldest unused networks past N, so evaluation
                           time stops growing
    --seed-member N=PATH   start the population with other agents, e.g. older runs
    --seed-skills PATH     start it with every skill of a skill network (skills.py)
    --response-skills cycle  train each response with the next skill's style
    --response-init init   start every response from the warm start, not the last one
"""

import argparse
import json
import math
import re
import time
from dataclasses import asdict, dataclass, replace
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from catanatron.jax_rl import checkpoint
from catanatron.jax_rl.bots import SCRIPTED_NAMES
from catanatron.jax_rl.evaluate import Arena
from catanatron.jax_rl.ppo import PPOConfig, Trainer, load_init_params, reset_pool_games
from catanatron.jax_rl.skills import (
    DEFAULT_STYLE_SCALE,
    SKILL_NONE,
    parse_skills,
    skill_index,
)

RESPONSE_INITS = ("previous", "init")


@partial(jax.jit, static_argnames=("iterations",))
def _regret_matching(payoffs, iterations):
    """Regret matching+ in self-play. The average strategy converges to Nash."""
    size = payoffs.shape[0]

    def update(carry, _):
        regrets, average = carry
        positive = jnp.maximum(regrets, 0.0)
        total = positive.sum()
        strategy = jnp.where(
            total > 0, positive / jnp.maximum(total, 1e-12), 1.0 / size
        )
        values = payoffs @ strategy
        regrets = jnp.maximum(regrets + values - strategy @ values, 0.0)
        return (regrets, average + strategy), None

    init = (jnp.zeros(size), jnp.zeros(size))
    (_, average), _ = jax.lax.scan(update, init, None, length=iterations)
    return average / average.sum()


def solve_meta(payoffs, iterations=50_000, floor=1e-3):
    """Approximate Nash of a symmetric zero-sum game, with dust weights removed."""
    payoffs = jnp.asarray(payoffs, jnp.float32)
    strategy = np.asarray(_regret_matching(payoffs, iterations), np.float64)
    strategy[strategy < floor] = 0.0
    strategy /= strategy.sum()
    return strategy


def exploitability(payoffs, strategy):
    """Payoff of the best pure response in the population against the strategy."""
    return float(np.max(np.asarray(payoffs) @ np.asarray(strategy)))


def payoff_sd(num_players):
    """Standard deviation of one game's payoff between equal players: +1 for a win
    (probability 1/P) and -1/(P-1) for a loss."""
    p = 1.0 / num_players
    loss = 1.0 / (num_players - 1)
    return math.sqrt(p + (1 - p) * loss * loss)


def ratings(meta, members):
    """Least-squares ratings r (meta[i, j] ~ r_i - r_j) of some members of an
    antisymmetric meta-game. For a complete matrix they are its row means."""
    return np.asarray(meta)[np.ix_(members, members)].mean(axis=1)


def rating_progress(payoffs, kinds, names, iterations, patience, num_players, games):
    """(gain, se) for the stopping rule: how far the newest response's rating is
    above the best rating among responses from `patience` or more rounds earlier,
    and that difference's standard error. None until enough responses exist.

    iterations are the response numbers so far; games is how many games a payoff
    entry is based on. Responses dropped by --max-members are skipped.
    """
    if patience <= 0 or len(iterations) <= patience:
        return None
    index = {name: i for i, name in enumerate(names)}
    newest = index.get(f"br_{iterations[-1]:02d}")
    earlier = [
        index[f"br_{it:02d}"]
        for it in iterations[:-patience]
        if f"br_{it:02d}" in index
    ]
    if newest is None or not earlier:
        return None
    payoffs = np.asarray(payoffs)
    networks = [i for i, k in enumerate(kinds) if k < 0]
    rating = dict(zip(networks, ratings((payoffs - payoffs.T) / 2.0, networks)))
    gain = rating[newest] - max(rating[i] for i in earlier)
    # A meta entry averages one match (1v1) or two independent ones; a rating
    # averages a row of entries, and two ratings share little.
    entry = payoff_sd(num_players) / math.sqrt(max(games, 1.0))
    if num_players > 2:
        entry /= math.sqrt(2.0)
    return gain, entry * math.sqrt(2.0 / len(networks))


@dataclass(frozen=True)
class PSROConfig:
    map_type: str = "BASE"
    num_players: int = 2
    iterations: int = 12
    # Timesteps of each best response. The first starts from nothing, so it gets more.
    first_response_timesteps: int = 8_000_000
    response_timesteps: int = 4_000_000
    num_envs: int = 256
    rollout_ticks: int = 128
    hidden: int = 48
    rounds: int = 3
    phase_iterations: int = 5
    learning_rate: float = 5e-4
    # Share of each response's games played against itself. Pure PSRO uses 0; a
    # little self-play keeps the response from forgetting general skill while it
    # specializes against a narrow mixture.
    self_fraction: float = 0.2
    pool_segments: int = 4
    scripted_population: tuple = ("random", "weighted", "heuristic")
    eval_envs: int = 128
    eval_ticks: int = 800
    seed: int = 0
    # Early stop: once the newest response rates no more than min_gain_se standard
    # errors above the best response from `patience` rounds before it. Ratings
    # pool every payoff entry, so they see progress no single round's gain can
    # (see rating_progress). 0 runs every iteration.
    patience: int = 0
    min_gain_se: float = 2.0
    # Keep at most this many networks: past it, the oldest network with no weight
    # in the mixture leaves (its file stays). Bounds evaluation time, which grows
    # with the population. 0 keeps everyone.
    max_members: int = 0
    # Where each response starts: "previous" continues the last response, "init"
    # restarts from the run's starting network (the warm start, if any).
    response_init: str = "previous"
    # Skills (skills.py). Network members then take these skill inputs.
    skills: tuple = ()
    style_scale: float = DEFAULT_STYLE_SCALE
    # The skill each response plays and earns a style bonus for: "none" (a plain
    # best response), "cycle" (response i plays skill i mod K) or a skill name.
    response_skills: str = "none"
    v3: bool = False
    meta_batches: int = 8
    history_share: float = 0.15
    skill_share: float = 0.20
    bot_share: float = 0.10


def response_skill(config, iteration):
    """Skill index the response of `iteration` plays, or SKILL_NONE."""
    if not config.skills or config.response_skills == "none":
        return SKILL_NONE
    if config.response_skills == "cycle":
        return iteration % len(config.skills)
    return skill_index(config.skills, config.response_skills)


class Population:
    """Members are scripted bots (params None) or networks. Holds the payoff matrix.

    A network member also has a skill: the skill input it plays with, or SKILL_NONE.
    Several members can share one network with different skills."""

    def __init__(self):
        self.names = []
        self.kinds = []  # -1 for a network, otherwise bots.SCRIPTED_NAMES value
        self.params = []
        self.skills = []
        self.payoffs = np.zeros((0, 0), np.float64)

    def __len__(self):
        return len(self.names)

    def meta_payoffs(self):
        """The antisymmetric game the meta-solver works on (see the module docs)."""
        return (self.payoffs - self.payoffs.T) / 2.0

    def add(self, name, kind, params, row, column=None, skill=SKILL_NONE):
        """row[i] is the new member's payoff against a table of member i, and
        column[i] member i's payoff against a table of the new member. In 1v1 the
        column is -row and can be left out."""
        size = len(self)
        column = -np.asarray(row) if column is None else np.asarray(column)
        payoffs = np.zeros((size + 1, size + 1), np.float64)
        payoffs[:size, :size] = self.payoffs
        payoffs[size, :size] = row
        payoffs[:size, size] = column
        self.payoffs = payoffs
        self.names.append(name)
        self.kinds.append(kind)
        self.params.append(params)
        self.skills.append(int(skill))

    def remove(self, index):
        keep = [i for i in range(len(self)) if i != index]
        self.payoffs = self.payoffs[np.ix_(keep, keep)]
        for attribute in ("names", "kinds", "params", "skills"):
            values = getattr(self, attribute)
            setattr(self, attribute, [values[i] for i in keep])

    def prune(self, strategy, max_members, keep=("init",)):
        """Drops the oldest networks with no weight in `strategy` until at most
        max_members networks remain. Returns the strategy over who is left."""
        strategy = list(strategy)
        while max_members > 0:
            networks = [i for i, k in enumerate(self.kinds) if k < 0]
            if len(networks) <= max_members:
                break
            idle = [
                i for i in networks if strategy[i] <= 0 and self.names[i] not in keep
            ]
            if not idle:
                break
            self.remove(idle[0])
            del strategy[idle[0]]
        return np.asarray(strategy)

    def save(self, run_dir, config, strategy, history, **extra):
        run_dir = Path(run_dir)
        data = {
            **extra,
            "config": asdict(config),
            "names": self.names,
            "kinds": self.kinds,
            "skills": self.skills,
            "payoffs": self.payoffs.tolist(),
            "strategy": list(map(float, strategy)),
            "history": history,
            "hidden": config.hidden,
            "rounds": config.rounds,
            "map_type": config.map_type,
            "num_players": config.num_players,
            "skill_names": list(config.skills),
        }
        temporary = run_dir / "population.tmp.json"
        temporary.write_text(json.dumps(data, indent=1))
        checkpoint.replace_file(temporary, run_dir / "population.json")


def _bot_name(kind):
    return next(n for n, v in SCRIPTED_NAMES.items() if v == kind)


def _match(arena, a, b, key):
    """Summary of A in one seat against B in every other seat. A and B are
    (kind, params, skill) members."""
    (kind_a, params_a, skill_a), (kind_b, params_b, skill_b) = a, b
    if kind_a < 0 and kind_b < 0:
        return arena.against_network(key, params_a, params_b, skill_a, skill_b)
    if kind_a < 0:
        return arena.against_scripted(key, params_a, _bot_name(kind_b), skill=skill_a)
    if kind_b < 0:
        if arena.env.num_players == 2:  # zero-sum: reuse the network's match
            result = arena.against_scripted(
                key, params_b, _bot_name(kind_a), skill=skill_b
            )
            return dict(result, payoff=-result["payoff"])
        return arena.scripted_against(key, _bot_name(kind_a), params_b, skill=skill_b)
    return _scripted_vs_scripted(arena, kind_a, kind_b, key)


def evaluate_member(arena, population, kind, params, key, skill=SKILL_NONE):
    """Payoff of a new member against a table of each member already in the
    population. With more than 2 players, also returns each member's payoff
    against a table of the new member; in 1v1 that column is None. The third
    value is how many games each row entry is based on."""
    multiplayer = arena.env.num_players > 2
    new = (kind, params, skill)
    row, column, games = [], [], []
    for member in zip(population.kinds, population.params, population.skills):
        if multiplayer:
            key, k_row, k_column = jax.random.split(key, 3)
            column.append(_match(arena, member, new, k_column)["payoff"])
        else:  # the 1v1 key sequence, so old runs reproduce
            key, k_row = jax.random.split(key)
        result = _match(arena, new, member, k_row)
        row.append(result["payoff"])
        games.append(result["games"])
    return row, (column if multiplayer else None), games


def _scripted_vs_scripted(arena, kind_a, kind_b, key):
    from catanatron.jax_rl.evaluate import scripted_policy

    counts = jax.jit(
        lambda k: arena._play(k, scripted_policy(kind_a), scripted_policy(kind_b))
    )(key)
    return arena._summary(counts)


def _response_config(config, timesteps, seed):
    pool_fraction = 1.0 - config.self_fraction
    return PPOConfig(
        map_type=config.map_type,
        num_players=config.num_players,
        num_envs=config.num_envs,
        rollout_ticks=config.rollout_ticks,
        pool_fraction=pool_fraction,
        scripted_fraction=0.0,
        pool_segments=1 if config.v3 else config.pool_segments,
        hidden=config.hidden,
        rounds=config.rounds,
        total_timesteps=timesteps,
        learning_rate=config.learning_rate,
        final_learning_rate=config.learning_rate / 4,
        phase_iterations=config.phase_iterations,
        skills=config.skills,
        style_scale=config.style_scale,
        seed=seed,
    )


def train_response(
    trainer,
    population,
    strategy,
    params,
    key,
    rng,
    log,
    label,
    learner_skill=SKILL_NONE,
):
    """PPO against opponents sampled from the meta-strategy. Trainer's compiled step
    is reused across PSRO iterations, so only the first one pays for compilation.

    With skills the response plays `learner_skill`, and each sampled opponent plays
    with its own member skill."""
    config = trainer.config
    key, k_carry = jax.random.split(key)
    opt_state = trainer.optimizer.init(params)
    carry = trainer.init_carry(k_carry)
    # Every non-self game plays a sampled member through the pool segments.
    codes = trainer.scripted_codes(key)

    def sample_segments():
        picks = rng.choice(len(population), config.pool_segments, p=strategy)
        members = [(population.kinds[i], population.params[i]) for i in picks]
        pool_params, pool_kinds = trainer.stack_segments(members, params)
        plan = trainer.skill_plan(learner_skill, [population.skills[i] for i in picks])
        return pool_params, pool_kinds, plan

    pool_params, pool_kinds, plan = sample_segments()
    start = time.time()
    window = {"wins": 0.0, "losses": 0.0, "games": 0.0}
    iterations = trainer.iterations
    for iteration in range(1, iterations + 1):
        progress = (iteration - 1) / max(iterations - 1, 1)
        key, k_iter, k_reset = jax.random.split(key, 3)
        params, opt_state, carry, metrics = trainer.run_iteration(
            params,
            opt_state,
            carry,
            codes,
            pool_params,
            pool_kinds,
            progress,
            k_iter,
            plan,
        )
        window["wins"] += float(metrics["pool_wins"])
        window["losses"] += float(metrics["pool_losses"])
        window["games"] += float(metrics["pool_games"])
        if iteration % config.phase_iterations == 0:
            pool_params, pool_kinds, plan = sample_segments()
            carry = reset_pool_games(trainer, carry, k_reset)
        if iteration % 25 == 0 or iteration == iterations:
            games = max(window["games"], 1.0)
            rate = (
                iteration
                * config.num_envs
                * config.rollout_ticks
                / (time.time() - start)
            )
            log(
                f"  {label} it {iteration}/{iterations} {rate:.0f}/s "
                f"win vs mixture {window['wins'] / games:.3f} over {games:.0f} games "
                f"| ent {float(metrics['entropy']):.2f} ev {float(metrics['explained_variance']):+.2f}"
            )
            window = {"wins": 0.0, "losses": 0.0, "games": 0.0}
    return params, key


def _restore(population, run_dir):
    """Reloads a saved run. A response interrupted midway is simply trained again."""
    data = json.loads((run_dir / "population.json").read_text())
    population.names = data["names"]
    population.kinds = data["kinds"]
    population.skills = data.get("skills", [SKILL_NONE] * len(data["names"]))
    population.payoffs = np.array(data["payoffs"], np.float64)
    population.params = [
        checkpoint.load_params(run_dir / f"{name}.npz")[0] if kind < 0 else None
        for name, kind in zip(population.names, population.kinds)
    ]
    return data["history"]


def _save_member(run_dir, name, params, config):
    checkpoint.save_params(
        run_dir / f"{name}.npz",
        params,
        config.hidden,
        config.rounds,
        config.map_type,
        config.num_players,
        config.skills,
    )


def _plateaued(config, population, history):
    """True once the newest response rates no more than min_gain_se standard
    errors above the best response from `patience` rounds before it."""
    if not history or "response_games" not in history[-1]:
        return False
    progress = rating_progress(
        population.payoffs,
        population.kinds,
        population.names,
        [h["iteration"] for h in history],
        config.patience,
        config.num_players,
        history[-1]["response_games"],
    )
    return progress is not None and progress[0] <= config.min_gain_se * progress[1]


def train(
    config,
    run_dir,
    log=print,
    init_params=None,
    resume=False,
    max_hours=None,
    seed_members=(),
):
    """Args:
    init_params: a trained network, e.g. from PPO. It joins the population as
        "init" and warm starts the first response, so PSRO builds on it.
    resume: continue from population.json in run_dir, if there is one.
    max_hours: don't start a response unless it should finish within this time.
    seed_members: (name, params, skill) networks that join the population before
        the first response, e.g. older agents or the skills of a skill network
        (see seed_from_skills). Their params must fit this run's network.
    """
    from . import v3
    from .profiles import Profiles

    run_dir = Path(run_dir)
    launched = time.monotonic()
    manifest = run_dir / "population.json"
    config_path = run_dir / "psro_config.json"
    restoring = resume and manifest.exists()
    if manifest.exists() and not resume:
        raise ValueError("Run already exists; use --resume or a new run directory")
    if config.response_init not in RESPONSE_INITS:
        raise ValueError(f"response_init must be one of {RESPONSE_INITS}")
    response_skill(config, 0)
    if config.max_members < 0 or config.patience < 0:
        raise ValueError("Member limit and patience must be nonnegative")
    if (
        min(
            config.num_envs,
            config.rollout_ticks,
            config.phase_iterations,
            config.eval_envs,
            config.iterations,
        )
        < 1
    ):
        raise ValueError("Run dimensions must be positive")
    if not 0 <= config.self_fraction <= 1:
        raise ValueError("Invalid self_fraction")
    if config.v3:
        shares = [config.history_share, config.skill_share, config.bot_share]
        if not all(0 <= x <= 1 for x in shares) or sum(shares) > 1:
            raise ValueError(
                "Opponent shares must be nonnegative and sum to at most one"
            )
        if config.meta_batches < 1 or config.eval_envs < 2:
            raise ValueError(
                "v3 needs positive meta_batches and at least two eval_envs"
            )
    if (
        min(config.first_response_timesteps, config.response_timesteps)
        < config.num_envs * config.rollout_ticks
    ):
        raise ValueError("Each response needs at least one rollout")
    seed_members = list(seed_members)
    names = set(config.scripted_population)
    if len(names) != len(config.scripted_population) or not names.issubset(
        SCRIPTED_NAMES
    ):
        raise ValueError("Invalid or duplicate scripted population")
    for name, _, skill in seed_members:
        if not SKILL_NONE <= skill < len(config.skills):
            raise ValueError("Invalid seed skill")
        if (
            not re.fullmatch(r"[A-Za-z0-9_-]+", name)
            or name in names
            or name == "init"
            or re.fullmatch(r"br_\d+", name)
        ):
            raise ValueError(f"Invalid, duplicate or reserved seed member {name!r}")
        names.add(name)
    if not restoring and not names and init_params is None:
        raise ValueError("PSRO needs an initial population")
    saved = None
    if restoring:
        saved = json.loads(manifest.read_text())
        old = saved.get("config")
        if old is None:
            if not config_path.exists():
                raise ValueError("Legacy run missing psro_config.json")
            old = json.loads(config_path.read_text())
        expected = json.loads(json.dumps(asdict(config)))
        previous = json.loads(json.dumps(asdict(PSROConfig(**old))))
        changes = [
            k
            for k in expected
            if k not in ("iterations", "patience", "min_gain_se", "max_members")
            and expected[k] != previous[k]
        ]
        if changes or config.iterations < len(saved["history"]):
            raise ValueError(
                f"Incompatible resume configuration: {changes or ['iterations']}"
            )
        if len(set(saved["names"])) != len(saved["names"]):
            raise ValueError("Duplicate population names in saved run")
    rng = np.random.default_rng(config.seed)
    key, k_params = jax.random.split(jax.random.PRNGKey(config.seed))
    first = _response_config(config, config.first_response_timesteps, config.seed)
    later = _response_config(config, config.response_timesteps, config.seed)
    trainer_type = v3.PersistentTrainer if config.v3 else Trainer
    first_trainer = trainer_type(first)
    later_trainer = first_trainer if first == later else trainer_type(later)
    template = first_trainer.init_params(k_params)

    def validate_params(tree):
        if jax.tree_util.tree_structure(tree) != jax.tree_util.tree_structure(
            template
        ) or any(
            a.shape != b.shape
            for a, b in zip(
                jax.tree_util.tree_leaves(tree), jax.tree_util.tree_leaves(template)
            )
        ):
            raise ValueError(
                "Network shape mismatch; check hidden, rounds, skills and player count"
            )
        return jax.device_put(tree) if config.v3 else tree

    if config.v3 and init_params is not None and not restoring:
        width = init_params["embed_node"]["b"].shape[0]
        if width < config.hidden:
            from .network import GraphPolicy

            old_template = GraphPolicy(first_trainer.env, width, config.rounds).init(
                k_params
            )
            if jax.tree_util.tree_structure(
                old_template
            ) != jax.tree_util.tree_structure(init_params) or any(
                a.shape != b.shape
                for a, b in zip(
                    jax.tree_util.tree_leaves(old_template),
                    jax.tree_util.tree_leaves(init_params),
                )
            ):
                raise ValueError("Warm start must match all dimensions except width")
            init_params = v3.widen(init_params, template)
    if restoring:
        init_params = None
    params = template if init_params is None else validate_params(init_params)
    for _, tree, _ in seed_members:
        validate_params(tree)
    start_params = template if restoring else params
    population = Population()
    history = []
    if restoring:
        history = _restore(population, run_dir)
        population.params = [
            None if p is None else validate_params(p) for p in population.params
        ]
        if "init" in population.names:
            start_params = population.params[population.names.index("init")]
        # Before response zero there may only be scripted bots or seed policies.
        params = (
            population.params[population.names.index(f"br_{len(history)-1:02d}")]
            if history
            else start_params
        )
        if "jax_key" in saved:
            key = jnp.array(saved["jax_key"], jnp.uint32)
            rng.bit_generator.state = saved["numpy_rng"]
        else:
            key = jax.random.fold_in(key, len(history))
            rng = np.random.default_rng(config.seed + len(history))
            log("Legacy run has no saved RNG state; continuation is approximate")
        log(f"Resuming with {len(population)} members, {len(history)} responses done")
    run_dir.mkdir(parents=True, exist_ok=True)
    config_path.write_text(json.dumps(asdict(config), indent=2))
    # Fixed capacity during this invocation, including scripted policies.
    capacity = max(len(population), len(names) + 1) + config.iterations
    profiles = (
        Profiles(first_trainer, config, template, capacity) if config.v3 else None
    )
    if profiles and restoring:
        profiles.restore(population, saved)
    arena = (
        None
        if profiles
        else Arena(
            first_trainer.env, first_trainer.policy, config.eval_envs, config.eval_ticks
        )
    )

    def add(name, kind, tree, skill, eval_key, prior):
        if profiles:
            return profiles.add(population, name, kind, tree, skill, eval_key, prior)
        row, column, games = evaluate_member(
            arena, population, kind, tree, eval_key, skill
        )
        population.add(name, kind, tree, row, column, skill)
        if len(prior):
            se = payoff_sd(config.num_players) * math.sqrt(
                sum(w * w / g for w, g in zip(prior, games))
            )
            return float(np.dot(row, prior)), se, games

    def save(strategy, greedy, measurements):
        extras = dict(
            jax_key=np.asarray(key).tolist(), numpy_rng=rng.bit_generator.state
        )
        if profiles:
            extras.update(
                profiles.snapshot(population),
                greedy_strategy=greedy.tolist(),
                measurements=measurements,
            )
        population.save(run_dir, config, strategy, history, **extras)

    if restoring:
        strategy = np.asarray(saved["strategy"], float)
    else:
        initial = [
            (n, SCRIPTED_NAMES[n], None, SKILL_NONE) for n in config.scripted_population
        ]
        if init_params is not None:
            initial.append(("init", -1, params, SKILL_NONE))
        initial.extend((n, -1, p, s) for n, p, s in seed_members)
        for name, kind, tree, skill in initial:
            key, k_eval = jax.random.split(key)
            if tree is not None:
                tree = validate_params(tree)
                _save_member(run_dir, name, tree, config)
            size = len(population)
            add(name, kind, tree, skill, k_eval, np.full(size, 1 / max(size, 1)))
        if profiles:
            strategy, train_info = profiles.solve(population, False)
            greedy, greedy_info = profiles.solve(population, True)
            save(strategy, greedy, dict(training=train_info, deployment=greedy_info))
        else:
            strategy = solve_meta(population.meta_payoffs())
            save(strategy, None, None)

    for iteration in range(len(history), config.iterations):
        if max_hours is not None and history:
            needed = max(h["seconds"] for h in history)
            if time.monotonic() - launched + needed > max_hours * 3600:
                log(f"PSRO: stopping before response {iteration}, time budget reached")
                break
        if _plateaued(config, population, history):
            log(f"PSRO: stopping before response {iteration}, rating plateau")
            break
        started = time.monotonic()
        mixture = {
            n: round(float(w), 3) for n, w in zip(population.names, strategy) if w > 0
        }
        log(f"PSRO {iteration}: meta-strategy {mixture}")
        skill = response_skill(config, iteration)
        label = f"BR {iteration}"
        if skill != SKILL_NONE:
            label += f" ({config.skills[skill]})"
        trainer = first_trainer if iteration == 0 else later_trainer
        if config.response_init == "init":
            params = start_params
        key, k_train, k_eval = jax.random.split(key, 3)
        if profiles:
            params = v3.train_response(
                trainer,
                population,
                strategy,
                params,
                k_train,
                log,
                label,
                skill,
                config,
                profiles.frozen,
            )
            frozen = params
        else:
            params, _ = train_response(
                trainer, population, strategy, params, k_train, rng, log, label, skill
            )
            frozen = jax.tree_util.tree_map(np.asarray, params)
        train_seconds = time.monotonic() - started
        name = f"br_{iteration:02d}"
        value, se, games = add(name, -1, frozen, skill, k_eval, strategy)
        _save_member(run_dir, name, frozen, config)
        row = population.payoffs[-1, :-1].copy()
        if profiles:
            strategy, train_info = profiles.solve(population, False)
        else:
            strategy = solve_meta(population.meta_payoffs())
        if config.max_members:
            before = len(population)
            strategy = population.prune(
                strategy, config.max_members, keep=("init", name)
            )
            if profiles and len(population) != before:
                profiles.frozen = v3.bank(population, template, capacity)
                strategy, train_info = profiles.solve(population, False)
        greedy, measurements = None, None
        if profiles:
            greedy, greedy_info = profiles.solve(population, True)
            measurements = dict(training=train_info, deployment=greedy_info)
        history.append(
            dict(
                iteration=iteration,
                response_vs_previous_mixture=value,
                response_se=se,
                response_games=float(np.mean(games)),
                exploitability_within_population=exploitability(
                    population.meta_payoffs(), strategy
                ),
                train_seconds=train_seconds,
                seconds=time.monotonic() - started,
            )
        )
        if profiles:
            if config.num_players > 2:
                history[-1]["pairwise_exploitability"] = history[-1].pop(
                    "exploitability_within_population"
                )
                history[-1]["sampled_max_gain"] = train_info["max_gain"]
            history[-1].update(
                mixed_response_games=config.eval_envs, measurements=measurements
            )
        save(strategy, greedy, measurements)
        log(
            f"PSRO {iteration}: {name} payoff vs previous mixture {value:+.3f} "
            f"(SE {se:.3f}), row {np.round(row,2).tolist()}, "
            f"took {history[-1]['seconds']/60:.1f} min"
        )
    return population


def seed_from_skills(path, num_players, skills=None):
    """One seed member per skill of a skill network: [(name, params, skill)]."""
    params, meta = checkpoint.load_params(path)
    names = tuple(meta.get("skills", ()))
    if not names:
        raise ValueError(f"{path} was not trained with skills")
    if skills and tuple(skills) != names:
        raise ValueError(f"{path} has skills {names}, not {tuple(skills)}")
    params = load_init_params(path, num_players, names)
    return [(f"skill_{name}", params, index) for index, name in enumerate(names)]


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--run-dir")
    parser.add_argument(
        "--v3",
        action="store_true",
        help="Persistent independently sampled opponents and completed-game evaluation",
    )
    parser.add_argument("--meta-batches", type=int, default=PSROConfig.meta_batches)
    parser.add_argument("--history-share", type=float, default=PSROConfig.history_share)
    parser.add_argument("--skill-share", type=float, default=PSROConfig.skill_share)
    parser.add_argument("--bot-share", type=float, default=PSROConfig.bot_share)
    parser.add_argument("--rollout-ticks", type=int, default=PSROConfig.rollout_ticks)
    parser.add_argument(
        "--map-type", default="BASE", choices=["BASE", "MINI", "TOURNAMENT"]
    )
    parser.add_argument(
        "--num-players",
        type=int,
        default=PSROConfig.num_players,
        choices=[2, 3, 4],
        help="players per game; 4 matches the JSettlers benchmark",
    )
    parser.add_argument("--iterations", type=int, default=PSROConfig.iterations)
    parser.add_argument(
        "--first-response-timesteps",
        type=int,
        default=PSROConfig.first_response_timesteps,
    )
    parser.add_argument(
        "--response-timesteps", type=int, default=PSROConfig.response_timesteps
    )
    parser.add_argument("--num-envs", type=int, default=PSROConfig.num_envs)
    parser.add_argument("--hidden", type=int, default=PSROConfig.hidden)
    parser.add_argument("--rounds", type=int, default=PSROConfig.rounds)
    parser.add_argument("--self-fraction", type=float, default=PSROConfig.self_fraction)
    parser.add_argument(
        "--eval-envs",
        type=int,
        default=PSROConfig.eval_envs,
        help="more means less noisy payoffs",
    )
    parser.add_argument(
        "--eval-ticks",
        type=int,
        default=PSROConfig.eval_ticks,
        help="v2 only, plies per payoff match; games still running at the end are not counted, "
        "so raise it for longer games such as 4-player ones",
    )
    parser.add_argument(
        "--scripted-population",
        default=",".join(PSROConfig.scripted_population),
        help="scripted bots in the population. Leave out any that weak networks cannot beat, "
        "or the mixture ends up playing the bot and not a network",
    )
    parser.add_argument(
        "--init-from",
        default=None,
        help="checkpoint to warm start from; a 1v1 one is widened for more players",
    )
    parser.add_argument(
        "--seed-member",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="a checkpoint that joins the population before the first response; "
        "repeat for several",
    )
    parser.add_argument(
        "--seed-skills",
        default=None,
        help="a skill network (ppo --skills); each of its skills joins the population",
    )
    parser.add_argument(
        "--skills",
        default="",
        help="skill inputs for every network member; taken from --seed-skills if unset",
    )
    parser.add_argument("--style-scale", type=float, default=PSROConfig.style_scale)
    parser.add_argument(
        "--response-skills",
        default=PSROConfig.response_skills,
        help="'none', 'cycle' or a skill name: the style each response is trained in",
    )
    parser.add_argument(
        "--response-init",
        default=PSROConfig.response_init,
        choices=RESPONSE_INITS,
        help="start each response from the previous one, or from the warm start",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=PSROConfig.patience,
        help="stop once the newest response rates no higher than the best one from "
        "this many rounds before (0: never stop early)",
    )
    parser.add_argument(
        "--min-gain-se",
        type=float,
        default=PSROConfig.min_gain_se,
        help="a rating gain counts as real above this many standard errors",
    )
    parser.add_argument(
        "--max-members",
        type=int,
        default=PSROConfig.max_members,
        help="cap on network members; the oldest unused ones leave (0: no cap)",
    )
    parser.add_argument(
        "--resume", action="store_true", help="continue the run in --run-dir"
    )
    parser.add_argument("--max-hours", type=float, default=None)
    parser.add_argument("--seed", type=int, default=0)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    skills = parse_skills(args.skills)
    if args.seed_skills and not skills:
        skills = tuple(checkpoint.load_params(args.seed_skills)[1].get("skills", ()))
    config = replace(
        PSROConfig(),
        v3=args.v3,
        meta_batches=args.meta_batches,
        history_share=args.history_share,
        skill_share=args.skill_share,
        bot_share=args.bot_share,
        rollout_ticks=args.rollout_ticks,
        map_type=args.map_type,
        num_players=args.num_players,
        iterations=args.iterations,
        first_response_timesteps=args.first_response_timesteps,
        response_timesteps=args.response_timesteps,
        num_envs=args.num_envs,
        hidden=args.hidden,
        rounds=args.rounds,
        self_fraction=args.self_fraction,
        eval_envs=args.eval_envs,
        eval_ticks=args.eval_ticks,
        scripted_population=tuple(n for n in args.scripted_population.split(",") if n),
        patience=args.patience,
        min_gain_se=args.min_gain_se,
        max_members=args.max_members,
        response_init=args.response_init,
        skills=skills,
        style_scale=args.style_scale,
        response_skills=args.response_skills,
        seed=args.seed,
    )
    init_params = (
        load_init_params(args.init_from, config.num_players, config.skills)
        if args.init_from
        else None
    )
    seed_members = []
    for spec in args.seed_member:
        name, _, path = spec.partition("=")
        params = load_init_params(path, config.num_players, config.skills)
        seed_members.append((name, params, SKILL_NONE))
    if args.seed_skills:
        seed_members += seed_from_skills(
            args.seed_skills, config.num_players, config.skills
        )
    train(
        config,
        args.run_dir or ("runs/psro_v3" if args.v3 else "runs/psro"),
        init_params=init_params,
        resume=args.resume,
        max_hours=args.max_hours,
        seed_members=seed_members,
    )


if __name__ == "__main__":
    main()
