"""Skill-conditioned agents: one network that can play several styles.

A skill is a style the network is told to play: expand with settlements, upgrade to
cities, chase Longest Road or Largest Army, buy development cards, or settle on
ports. Every seat of every game is given a skill id. The network sees it as a
one-hot input appended to its global features, and in training the seat's reward
also includes a style bonus for that skill. The bonus is potential-based, like the
VP shaping: it pays for each change in the style's features, so over a game it adds
up to `style_scale` times the style's features at the end. Winning is still worth
+1, so with the default scale every skill still plays to win, in its own way.

The "balanced" skill has no style bonus. Skill -1 means no skill: no input bit and
no bonus, which is how a network without skills is warm-started into one with them.

Why skills: PSRO's population so far has been one line of near-identical networks,
each a continuation of the last (see PSRO_AND_SKILLS.md). Skills give it
deliberately different opponents to beat and different ways to win to mix.

Train a skill network (PPO, every seat gets a random skill each game):
    python -m catanatron.jax_rl.ppo --run-dir runs/skills4 --num-players 4 \
        --skills balanced,expand,cities,roads,army,devcards,ports \
        --init-from runs/gpu/psro4_v2/br_11.npz --timesteps 100000000

Check that the skills really play differently, in the simulator:
    python -m catanatron.jax_rl.skills report runs/skills4/latest.npz

Use them in PSRO (see psro.py): --seed-skills runs/skills4/latest.npz adds one
population member per skill, and --response-skills cycle trains each new response
with the next skill's style.
"""

import argparse
import math

import jax
import jax.numpy as jnp
import numpy as np

from catanatron.jax_rl.topology import KNIGHT

# Seat features a skill can reward, each scaled to about 0..1 over a game.
FEATURES = (
    "settlements",
    "cities",
    "roads",
    "road_length",
    "longest_road",
    "knights",
    "largest_army",
    "dev_cards",
    "ports",
)
FEATURE_SCALE = {
    "settlements": 5.0,
    "cities": 4.0,
    "roads": 15.0,
    "road_length": 10.0,
    "longest_road": 1.0,
    "knights": 5.0,
    "largest_army": 1.0,
    "dev_cards": 8.0,
    "ports": 3.0,
}

# Weights per skill over FEATURES. A city replaces a settlement, so "cities" pays
# for cities only and "expand" for settlements and the roads that reach them.
SKILLS = {
    "balanced": {},
    "expand": {"settlements": 1.0, "roads": 0.5},
    "cities": {"cities": 1.0},
    "roads": {"road_length": 1.0, "longest_road": 1.0},
    "army": {"knights": 1.0, "largest_army": 1.0},
    "devcards": {"dev_cards": 1.0},
    "ports": {"ports": 1.0},
}
DEFAULT_SKILLS = tuple(SKILLS)
DEFAULT_STYLE_SCALE = 0.25

# Values for a game's skill plan (see ppo.Trainer.skill_plan)
SKILL_NONE = -1  # no skill input and no style bonus
SKILL_RANDOM = -2  # keep the skill the environment drew when the game started


def parse_skills(text):
    """'balanced,roads' -> ('balanced', 'roads'); '' or None -> ()."""
    if not text:
        return ()
    names = tuple(n.strip() for n in text.split(",") if n.strip())
    unknown = [n for n in names if n not in SKILLS]
    if unknown:
        raise ValueError(f"unknown skills {unknown}; known: {', '.join(SKILLS)}")
    if len(set(names)) != len(names):
        raise ValueError(f"skills listed twice in {text!r}")
    return names


def skill_index(names, skill):
    """A skill given by name or index -> its index in names, or SKILL_NONE."""
    if skill is None or skill == "" or skill == "none":
        return SKILL_NONE
    if isinstance(skill, (int, np.integer)) or str(skill).lstrip("-").isdigit():
        index = int(skill)
        if not -1 <= index < len(names):
            raise ValueError(f"skill {index} out of range for {names}")
        return index
    if skill not in names:
        raise ValueError(f"skill {skill!r} is not one of {names}")
    return names.index(skill)


class SkillSet:
    """The skills an environment knows, and the style bonus for each."""

    def __init__(self, names, style_scale=DEFAULT_STYLE_SCALE):
        self.names = tuple(names)
        if not self.names:
            raise ValueError("a SkillSet needs at least one skill")
        parse_skills(",".join(self.names))  # validates
        self.style_scale = float(style_scale)
        weights = np.array(
            [
                [SKILLS[name].get(f, 0.0) / FEATURE_SCALE[f] for f in FEATURES]
                for name in self.names
            ],
            np.float32,
        )
        self.weights = jnp.asarray(weights)  # [K, F], per raw feature unit

    def __len__(self):
        return len(self.names)

    def potentials(self, env, s):
        """[P] style potentials: each seat's bonus for its own skill's features."""
        features = seat_features(env, s)  # [P, F]
        weights = self.weights[jnp.clip(s.skill, 0, len(self.names) - 1)]
        styled = (weights * features).sum(axis=1)
        return self.style_scale * jnp.where(s.skill >= 0, styled, 0.0)


def seat_features(env, s):
    """[P, F] raw values of FEATURES for every seat."""
    seats = jnp.arange(env.num_players)

    def one(seat):
        mine = s.node_owner == seat
        ports = (mine[env.port_nodes]).any(axis=1).sum()
        return jnp.stack(
            [
                (mine & (s.node_level == 1)).sum(),
                (mine & (s.node_level == 2)).sum(),
                (s.edge_owner == seat).sum(),
                s.road_length[seat],
                (s.road_holder == seat).astype(jnp.int32),
                s.dev_played[seat, KNIGHT],
                (s.army_holder == seat).astype(jnp.int32),
                s.dev_hand[seat].sum() + s.dev_played[seat].sum(),
                ports,
            ]
        ).astype(jnp.float32)

    return jax.vmap(one)(seats)


def assign(states, skills_by_seat):
    """Sets each game's skills ([B, P]); SKILL_RANDOM keeps what is there."""
    keep = skills_by_seat == SKILL_RANDOM
    skill = jnp.where(keep, states.skill, skills_by_seat).astype(states.skill.dtype)
    return states._replace(skill=skill)


# ===== Behaviour report
def behaviour_totals(env, policy, params, skill, key, num_envs=256, ticks=2000):
    """Plays the network in every seat; seat 0 has `skill`, the others no skill.

    Jittable. Returns (seat 0's end-of-game features summed over games [F], its
    wins, games finished).
    """
    from catanatron.jax_rl.evaluate import network_policy

    act = network_policy(policy, params)
    players = env.num_players
    plan = jnp.full((num_envs, players), SKILL_NONE, jnp.int32).at[:, 0].set(skill)

    def tick(carry, key):
        states, totals = carry
        k_act, k_chance, k_reset = jax.random.split(key, 3)
        states = assign(states, plan)
        masks = jax.vmap(env.legal_mask)(states)
        actions = act(k_act, states, masks, env)
        chances = jax.vmap(env.sample_chance)(
            jax.random.split(k_chance, num_envs), states, actions
        )
        # As batch_step, but the finished positions are needed before the reset.
        played = env.apply_chance(states, actions, chances)
        done = played.done
        features = jax.vmap(lambda s: seat_features(env, s)[0])(played)
        won = done & (played.winner == 0)
        totals = (
            totals[0] + (features * done[:, None]).sum(axis=0),
            totals[1] + won.sum(),
            totals[2] + done.sum(),
        )
        fresh = env.batch_reset(k_reset, num_envs)

        def pick(new, old):
            shape = (num_envs,) + (1,) * (old.ndim - 1)
            return jnp.where(done.reshape(shape), new, old)

        return (jax.tree_util.tree_map(pick, fresh, played), totals), None

    k_reset, k_loop = jax.random.split(key)
    states = env.batch_reset(k_reset, num_envs)
    totals = (jnp.zeros(len(FEATURES)), jnp.zeros(()), jnp.zeros(()))
    (_, totals), _ = jax.lax.scan(
        tick, (states, totals), jax.random.split(k_loop, ticks)
    )
    return totals


def report(path, num_envs=256, ticks=2000, seed=0):
    """Markdown table of each skill's behaviour, for a skill checkpoint."""
    from catanatron.jax_rl import checkpoint
    from catanatron.jax_rl.env import CatanEnv
    from catanatron.jax_rl.network import GraphPolicy

    params, meta = checkpoint.load_params(path)
    names = tuple(meta.get("skills", ()))
    if not names:
        raise ValueError(f"{path} was not trained with skills")
    env = CatanEnv(
        meta["map_type"], num_players=meta["num_players"], skills=SkillSet(names)
    )
    policy = GraphPolicy(env, meta["hidden"], meta["rounds"])
    totals = jax.jit(
        lambda params, skill, key: behaviour_totals(
            env, policy, params, skill, key, num_envs, ticks
        )
    )

    def run(params, skill, key):
        features, wins, games = totals(params, skill, key)
        games = float(games)
        mean = np.asarray(features) / max(games, 1.0)
        return dict(zip(FEATURES, mean.tolist())), float(wins) / max(games, 1.0), games

    even = 1.0 / env.num_players
    lines = [
        f"# Skills of `{path}`",
        "",
        f"{env.num_players} players. Seat 0 plays the skill, the other seats the same "
        f"network with no skill. An equal player wins {even:.0%}.",
        "",
        "| Skill | Win rate | Games | " + " | ".join(FEATURES) + " |",
        "| --- | --- | --- | " + " | ".join("---" for _ in FEATURES) + " |",
    ]
    key = jax.random.PRNGKey(seed)
    for index, name in [(SKILL_NONE, "(none)")] + list(enumerate(names)):
        features, win_rate, games = run(params, jnp.asarray(index), key)
        se = math.sqrt(max(win_rate * (1 - win_rate), 1e-9) / max(games, 1.0))
        cells = " | ".join(f"{features[f]:.2f}" for f in FEATURES)
        lines.append(
            f"| {name} | {win_rate:.1%} +/-{2 * se:.1%} | {games:.0f} | {cells} |"
        )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    rep = sub.add_parser("report", help="compare each skill's play in the simulator")
    rep.add_argument("checkpoint")
    rep.add_argument("--envs", type=int, default=256)
    rep.add_argument("--ticks", type=int, default=2000)
    rep.add_argument("--seed", type=int, default=0)
    sub.add_parser("list", help="show the built-in skills")
    args = parser.parse_args()
    if args.command == "list":
        for name, weights in SKILLS.items():
            described = ", ".join(f"{f} x{w:g}" for f, w in weights.items()) or "none"
            print(f"{name:10s} style bonus: {described}")
    else:
        print(report(args.checkpoint, args.envs, args.ticks, args.seed))


if __name__ == "__main__":
    main()
