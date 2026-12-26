"""PSRO v3. Device-resident policies and per-seat assignments for complete games."""

from typing import NamedTuple
import time

import jax
import jax.numpy as jnp
import numpy as np

from .bots import scripted_logits
from .env import pack_states
from .network import masked_log_probs
from .obs import encode, encode_current
from .ppo import OPPONENT_SELF, Trainer, Transition
from .skills import SKILL_NONE, assign


class Bank(NamedTuple):
    params: object
    kinds: object
    skills: object


class Games(NamedTuple):
    states: object
    learner_seat: object
    members: object


def bank(population, template, capacity):
    """Pad once per response to avoid compiling for each new population size."""
    n = len(population)
    if not 0 < n <= capacity:
        raise ValueError("Invalid population size")
    zero = jax.tree_util.tree_map(jnp.zeros_like, template)
    trees = [zero if p is None else p for p in population.params]
    trees += [zero] * (capacity - n)
    params = jax.tree_util.tree_map(lambda *xs: jnp.stack(xs), *trees)
    return Bank(
        params,
        jnp.array(population.kinds + [-1] * (capacity - n), jnp.int32),
        jnp.array(population.skills + [SKILL_NONE] * (capacity - n), jnp.int32),
    )


def distribution(population, strategy, config):
    """Redistribute the mass of absent strata to the meta-strategy."""
    kinds = np.asarray(population.kinds)
    specialized = np.asarray(population.skills) >= 0
    weights = np.array(strategy, dtype=float)
    mixed = np.zeros_like(weights)
    used = 0.0
    for mask, share in (
        ((kinds < 0) & ~specialized, config.history_share),
        (specialized, config.skill_share),
        (kinds >= 0, config.bot_share),
    ):
        if mask.any():
            mixed[mask] += share / mask.sum()
            used += share
    return mixed + (1.0 - used) * weights


def draw(key, probs, shape):
    # Categorical over independent seats. Zero-weight padding is never selected.
    cdf = jnp.cumsum(probs)
    u = jax.random.uniform(key, shape) * cdf[-1]
    return jnp.searchsorted(cdf, u, side="right").astype(jnp.int32)


def active_policy(env, policy, params, kinds, states, active):
    """Gather only the acting seat's network. Scripted rows have dummy weights."""
    selected = jax.tree_util.tree_map(lambda x: x[active], params)
    obs = jax.vmap(lambda s: encode_current(env, s))(states)
    logits, values = jax.vmap(policy.apply)(selected, obs)
    kind = kinds[active]

    def with_bots(logits):
        bots = jax.vmap(lambda s, k: scripted_logits(env, s, jnp.maximum(0, k)))(
            states, kind
        )
        return jnp.where(kind[:, None] < 0, logits, bots)

    logits = jax.lax.cond(jnp.any(kind >= 0), with_bots, lambda x: x, logits)
    return logits, values


def advance_members(members, done, key, probs):
    return jax.lax.cond(
        jnp.any(done),
        lambda old: jnp.where(done[:, None], draw(key, probs, old.shape), old),
        lambda old: old,
        members,
    )


class PersistentTrainer(Trainer):
    """Same PPO losses/GAE as Trainer. No midgame pool resets or shared opponents."""

    def _rollout(self, params, carry, opponent_codes, frozen, probs, key, skill_plan):
        env, policy, c = self.env, self.policy, self.config
        rows = jnp.arange(c.num_envs)
        self_play = opponent_codes == OPPONENT_SELF
        learner_id = frozen.kinds.shape[0]
        weights = jax.tree_util.tree_map(
            lambda pool, p: jnp.concatenate((pool, p[None])), frozen.params, params
        )
        kinds = jnp.append(frozen.kinds, jnp.int32(-1))

        def positions(games):
            mine = self_play[:, None] | (
                jnp.arange(c.num_players) == games.learner_seat[:, None]
            )
            ids = jnp.where(mine, learner_id, games.members)
            states = games.states
            if env.num_skills:
                wanted = jnp.where(
                    mine, skill_plan[0, :, None], frozen.skills[games.members]
                )
                states = assign(states, wanted)
            return states, ids

        def tick(games, key):
            act, step, seats, replacements = jax.random.split(key, 4)
            states, ids = positions(games)
            current = states.current
            active = ids[rows, current]
            masks = jax.vmap(env.legal_mask)(states)
            logits, values = active_policy(env, policy, weights, kinds, states, active)
            logs = masked_log_probs(logits, masks)
            actions = jax.random.categorical(act, logs)
            next_states, info = env.batch_step(step, states, actions)
            transition = Transition(
                pack_states(states),
                current.astype(jnp.int8),
                active == learner_id,
                actions.astype(jnp.int16),
                logs[rows, actions],
                values,
                info.rewards,
                info.done,
            )
            metrics = (info.done, info.winner, games.learner_seat, info.plies)
            updated = Games(
                next_states,
                jnp.where(
                    info.done, self.random_seats(seats, rows.shape), games.learner_seat
                ),
                advance_members(games.members, info.done, replacements, probs),
            )
            return updated, (transition, metrics)

        carry, (transitions, metrics) = jax.lax.scan(
            tick, carry, jax.random.split(key, c.rollout_ticks)
        )
        states, _ = positions(carry)

        def bootstrap(s):
            return jax.vmap(lambda seat: policy.apply(params, encode(env, s, seat))[1])(
                jnp.arange(c.num_players)
            )

        return carry, transitions, jax.vmap(bootstrap)(states), metrics


def train_response(
    trainer, population, strategy, params, key, log, label, skill, config, frozen
):
    c = trainer.config
    key, init, opponents, scripts = jax.random.split(key, 4)
    capacity = frozen.kinds.shape[0]
    mix = distribution(population, strategy, config)
    probs = jnp.asarray(np.pad(mix, (0, capacity - len(mix))), jnp.float32)
    carry = Games(
        *trainer.init_carry(init), draw(opponents, probs, (c.num_envs, c.num_players))
    )
    codes = trainer.scripted_codes(scripts)
    plan = trainer.skill_plan(skill)
    opt = trainer.optimizer.init(params)
    started = time.perf_counter()
    wins = games = 0
    for i in range(trainer.iterations):
        key, step = jax.random.split(key)
        params, opt, carry, metrics = trainer.run_iteration(
            params,
            opt,
            carry,
            codes,
            frozen,
            probs,
            i / max(trainer.iterations - 1, 1),
            step,
            plan,
        )
        wins += metrics["pool_wins"]
        games += metrics["pool_games"]
        if (i + 1) % 25 == 0 or i + 1 == trainer.iterations:
            won, total, ent, ev = jax.device_get(
                (wins, games, metrics["entropy"], metrics["explained_variance"])
            )
            rate = (
                (i + 1) * c.num_envs * c.rollout_ticks / (time.perf_counter() - started)
            )
            log(
                f"  {label} it {i+1}/{trainer.iterations} {rate:.0f}/s "
                f"win vs mixture {won/max(total,1):.3f} over {total} games "
                f"| ent {ent:.2f} ev {ev:+.2f}"
            )
            wins = games = 0
    return params


def widen(params, template):
    """Keep the original channels exact, with fresh features for new channels."""

    def expand(old, new):
        if old.ndim != new.ndim or any(a > b for a, b in zip(old.shape, new.shape)):
            raise ValueError("Cannot shrink a network")
        if old.ndim == 1:
            return new.at[: old.shape[0]].set(old)
        rows, cols = old.shape
        # Prevent new features from modifying any existing activation.
        return new.at[rows:, :cols].set(0).at[:rows, :cols].set(old)

    return jax.tree_util.tree_map(expand, params, template)
