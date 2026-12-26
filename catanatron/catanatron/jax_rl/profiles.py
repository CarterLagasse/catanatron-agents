"""Fixed-size batches of completed matches and sampled multiplayer deviations."""

import jax
import jax.numpy as jnp
import numpy as np

from .skills import assign
from .v3 import active_policy, bank


def regret_step(regret, strategy, values):
    """External regret for unilateral deviations from a symmetric population."""
    regret = np.maximum(0, regret + values - strategy @ values)
    total = regret.sum()
    return regret, (regret / total if total else strategy.copy())


class Profiles:
    """Cache pairwise measurements, then sample actual multi-opponent tables."""

    def __init__(self, trainer, config, template, capacity):
        self.env, self.policy = trainer.env, trainer.policy
        self.config, self.template, self.capacity = config, template, capacity
        self.batch = config.eval_envs
        self._compiled = jax.jit(self._games)
        self.pairs = {}

    def _games(self, key, frozen, lineup, focal, greedy):
        env, n = self.env, self.batch
        key, reset = jax.random.split(key)
        states = env.batch_reset(reset, n)
        if env.num_skills:
            states = assign(states, frozen.skills[lineup])
        rows = jnp.arange(n)

        def tick(carry):
            states, key = carry
            key, act, step = jax.random.split(key, 3)
            active = lineup[rows, states.current]
            logits, _ = active_policy(
                env, self.policy, frozen.params, frozen.kinds, states, active
            )
            masks = jax.vmap(env.legal_mask)(states)
            logits = jnp.where(masks, logits, -jnp.inf)
            actions = jnp.where(
                greedy, jnp.argmax(logits, axis=1), jax.random.categorical(act, logits)
            )
            events = jax.vmap(env.sample_chance)(
                jax.random.split(step, n), states, actions
            )
            played = env.apply_chance(states, actions, events)

            def keep(old, new):
                shape = (n,) + (1,) * (old.ndim - 1)
                return jnp.where(states.done.reshape(shape), old, new)

            return jax.tree_util.tree_map(keep, states, played), key

        final, _ = jax.lax.while_loop(
            lambda c: ~jnp.all(c[0].done), tick, (states, key)
        )
        return jnp.where(
            final.winner < 0,
            0.0,
            jnp.where(final.winner == focal, 1.0, -1.0 / (env.num_players - 1)),
        )

    def play(self, candidates, opponents, greedy):
        """Rows specify P-1 opponents. Ignore padding on the final batch."""
        count = len(candidates)
        seats = self.env.num_players
        if not count or opponents.shape != (count, seats - 1):
            raise ValueError("Expected at least one complete matchup")
        focal = self.rng.integers(seats, size=count, dtype=np.int32)
        lineup = np.column_stack((candidates, opponents)).astype(np.int32)
        # Put challenger in a random seat without favoring an opponent position.
        rows = np.arange(count)
        lineup[rows, 0], lineup[rows, focal] = (
            lineup[rows, focal].copy(),
            lineup[rows, 0].copy(),
        )
        result = []
        for i in range(0, count, self.batch):
            self.key, key = jax.random.split(self.key)
            indices = np.minimum(np.arange(i, i + self.batch), count - 1)
            result.append(
                self._compiled(
                    key, self.frozen, lineup[indices], focal[indices], greedy
                )
            )
        return np.asarray(jnp.concatenate(result)[:count], np.float64)

    def mixed(self, candidates, strategy, games, greedy=False):
        opponents = self.rng.choice(
            len(strategy),
            size=(len(candidates) * games, self.env.num_players - 1),
            p=strategy,
        )
        return self.play(np.repeat(candidates, games), opponents, greedy).reshape(
            len(candidates), games
        )

    def measure_pairs(self, population, prior, greedy):
        """Small pilot for every new pair, then top up close or high-mass cells."""
        n = len(population)
        directions = [(n - 1, i) for i in range(n - 1)]
        if self.env.num_players > 2:
            directions += [(i, n - 1) for i in range(n - 1)]
        if not directions:
            return
        target = self.batch
        pilot = min(target, max(8, target // 4))

        def sample(pairs, games):
            a, b = np.array(pairs).T
            opponents = np.repeat(b, games)[:, None].repeat(
                self.env.num_players - 1, axis=1
            )
            return self.play(np.repeat(a, games), opponents, greedy).reshape(
                len(pairs), games
            )

        data = list(sample(directions, pilot))
        refine = [
            i
            for i, ((a, b), values) in enumerate(zip(directions, data))
            if prior[min(a, b)] >= 1 / (n - 1)
            or abs(values.mean()) <= 2 / np.sqrt(pilot * (self.env.num_players - 1))
        ]
        if refine and pilot < target:
            extra = sample([directions[i] for i in refine], target - pilot)
            for i, values in zip(refine, extra):
                data[i] = np.concatenate((data[i], values))
        for (a, b), values in zip(directions, data):
            self.pairs[greedy, population.names[a], population.names[b]] = (
                float(values.mean()),
                len(values),
            )
            if self.env.num_players == 2:
                self.pairs[greedy, population.names[b], population.names[a]] = (
                    -float(values.mean()),
                    len(values),
                )

    def matrix(self, names, greedy):
        n = len(names)
        payoff, counts = np.zeros((n, n)), np.zeros((n, n), int)
        for i, a in enumerate(names):
            for j, b in enumerate(names):
                if i != j:
                    payoff[i, j], counts[i, j] = self.pairs[greedy, a, b]
        return payoff, counts

    def solve(self, population, greedy):
        from .psro import solve_meta

        n = len(population)
        if n == 1:
            return np.ones(1), {}
        if self.env.num_players == 2:
            matrix, _ = self.matrix(population.names, greedy)
            return solve_meta(matrix), {}
        # Pairwise ratings initialize sampling only. Each subsequent update uses
        # all unilateral deviations against independently drawn opponent seats.
        strategy = solve_meta(population.meta_payoffs())
        regret = np.zeros(n)
        average = np.zeros(n)
        games = max(1, self.batch // n)
        for _ in range(self.config.meta_batches):
            values = self.mixed(np.arange(n), strategy, games, greedy).mean(axis=1)
            regret, strategy = regret_step(regret, strategy, values)
            average += strategy
        average /= average.sum()
        # Independent holdout, never fed back to the solver.
        scores = self.mixed(np.arange(n), average, games, greedy)
        values = scores.mean(axis=1)
        return average, dict(
            games_per_deviation=games,
            values=values.tolist(),
            max_gain=float(values.max() - average @ values),
        )

    def add(self, population, name, kind, params, skill, key, prior):
        self.key, seed = jax.random.split(key)
        self.rng = np.random.default_rng(np.asarray(seed))
        population.add(name, kind, params, [0.0] * len(population), skill=skill)
        self.frozen = bank(population, self.template, self.capacity)
        self.measure_pairs(population, prior, False)
        population.payoffs, counts = self.matrix(population.names, False)
        if self.env.num_players == 2:
            self.measure_pairs(population, prior, True)
        # Measure the actual training target separately from pairwise rows.
        if len(population) > 1 and name.startswith("br_"):
            scores = self.mixed([len(population) - 1], prior, self.batch)[0]
            return (
                float(scores.mean()),
                float(scores.std(ddof=1) / np.sqrt(len(scores))),
                counts[-1, :-1],
            )
        return None

    def snapshot(self, population):
        _, counts = self.matrix(population.names, False)
        data = {"payoff_games": counts.tolist()}
        if self.env.num_players == 2:
            scores, games = self.matrix(population.names, True)
            data.update(greedy_payoffs=scores.tolist(), greedy_games=games.tolist())
        return data

    def restore(self, population, data):
        self.frozen = bank(population, self.template, self.capacity)
        for greedy in ([False, True] if self.env.num_players == 2 else [False]):
            matrix = data["greedy_payoffs" if greedy else "payoffs"]
            games = data["greedy_games" if greedy else "payoff_games"]
            for i, a in enumerate(population.names):
                for j, b in enumerate(population.names):
                    if i != j:
                        self.pairs[greedy, a, b] = (matrix[i][j], games[i][j])
